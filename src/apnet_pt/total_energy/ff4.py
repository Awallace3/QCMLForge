"""FF4-full: monomer-agnostic, topology-free continuous SAPT + total-energy model.

Plug-in implementation of the :mod:`apnet_pt.total_energy.models` contract:
``forward(batch)`` returns ``{"energy": (n,) float64 eV, ...}`` on continuous
structure-wide batches (no bond graph, no monomer labels, total charge only).

Architecture (settled design tree Q1-Q15 + Stage 0 physics audit):

1. **Unfrozen ``SO3LR-T-M`` trunk** (structure-wide 4.5 A graph, keeping
   ``ChargeSpinEmbed(Q)`` by default) returning invariant ``x_i`` (F=128),
   spherical harmonics ``ev_i`` (l=1..4), and ``q_so3lr``.
2. **Bounded-logit edge topology head** ``p_topo_ij in Delta^4`` over
   ``(1-2, 1-3, 1-4, 1-5+/inter)``, strictly O(3)-invariant and bit-exact
   symmetric under ``i <-> j``, smoothly switched to ``(0, 0, 0, 1)`` across
   ``[r_on, r_cut] = [3.8, 4.5]`` A.
3. **Topology-gated ``FF1Layer`` physics adapter** where edge message weights
   are ``f_c(r_ij) * w_msg(p_topo_ij)`` with zero intermolecular message weight
   for class ``1-5+/inter``.
4. **Closed-form global QEq** solving ``min sum_i (chi_i q_i + 1/2 eta_i q_i^2)``
   subject to ``sum_{i in s} q_i = Q_s`` in float64 to machine precision,
   optionally anchored to ``q_so3lr`` at initialization so step-0 dissociation
   matches SO3LR's ionic partitioning.
5. **All-pairs float64 FF-3 physics** (Slater ``elst``, ``exch``, ``CT``,
   BJ ``disp``, variational Gordon1 ``pol`` with explicit SPD guard and optional
   exact IFT dipole gradients) with smooth topology screening ``s^X_ij`` for
   ``exch``, ``CT``, direct-stage ``pol`` field ``g_ij``, and optionally
   ``elst`` paired with parameter-free ZBL/NLH short-range repulsion.
6. **Per-atom short-range residual MLP** ``phi^(t)(x_i, h_i, q_i)`` (one column
   per ``source|theory`` reference group, zero-initialized) plus
   :class:`ElementShift`.
7. **Single-pass Q9(A) SAPT(DFT) readout** (:meth:`FF4FullEnergy.sapt_readout_q9a`)
   evaluating cross-monomer ``elst/exch/ct/disp``, split-solve polarization
   ``U_ind(AB) - U_ind(A; p_AB) - U_ind(B; p_AB)``, and predicted monomer charge
   ``Q_A(AB)`` from one continuous ``AB`` pass without passing monomer boundaries
   into the model.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..ff1 import elements
from ..ff1.model import (BETA_DEF_BOUND, EPS_ALPHA, EPS_EL, GUESS_NAMES,
                         H2KCAL, SCALAR_HEADS, SR_SHELL_CAP, TENSOR_HEADS,
                         VECTOR_HEADS, _softplus_inv, default_element_init,
                         phi_tau, psi)
from ..ff1.trunk import (ANG2BOHR, EPS_R, GaussianRBF, f_cut, mlp)
from ..ff2 import batching as ff2_batching
from ..ff2 import kernels as K
from ..ff2 import physics
from ..ff2 import total_batching as tb
from ..ff2.double_helix_trunk import DoubleHelixTrunk
from ..ff2.ff7_trunk import FF7Trunk
from ..ff2.hybrid_trunk import HybridTrunk
from ..ff2.spin_trunk import SpinTrunk
from ..ff2.model import (A_POL_FIELD_INIT, A_POL_FIELD_MAX, A_POL_FIELD_MIN,
                         norm_cap as vec_norm_cap)
from ..ff2.so3lr_backbone import (SO3LRFeatureTrunk, degree_blocks,
                                  ev_cartesian)
from ..ff2.so3lr_trunk import SO3LRTrunk
from .dispersion import AtomicATM, SiteATM, _atm_response
from .models import (EV_PER_KCAL, ElementShift, check_model_inputs,
                     group_index, per_structure)
from .pair_residual import PairResidual

BOHR2ANG = 1.0 / ANG2BOHR
TOPO_CLASSES = ("1-2", "1-3", "1-4", "1-5+/inter")
ELST_SCREEN_MODES = ("none", "topo")
MSG_GATE_MODES = ("learned_123", "learned_23", "p12_only")
SCREEN_MODES = ("free", "monotonic")
TOPO_MODES = ("trunk_head", "bond_graph")
QEQ_PRIORS = ("so3lr_q", "so3lr_q_local", "topo_bond_flow", "none")

# Default initial screening factors for classes (1-2, 1-3, 1-4); class 3 (inter) is fixed at 1.0.
DEFAULT_SCREEN_EXCH = (0.005, 0.02, 0.30)
DEFAULT_SCREEN_CT = (0.005, 0.02, 0.30)
DEFAULT_SCREEN_POL = (0.005, 0.02, 0.25)
DEFAULT_SCREEN_ELST = (0.005, 0.02, 0.50)
DEFAULT_MSG_WEIGHTS = (0.95, 0.15, 0.02)

_R_COV_NP = np.asarray(elements.table("r_cov"), dtype=np.float64)
_NONBONDING_NP = np.zeros(len(_R_COV_NP), dtype=bool)
for _z_nb in tb.NONBONDING:
    if _z_nb < len(_NONBONDING_NP):
        _NONBONDING_NP[_z_nb] = True
_TOPO_TABLES_CACHE: dict[torch.device, tuple[Tensor, Tensor]] = {}


def _topo_tables(device: torch.device) -> tuple[Tensor, Tensor]:
    cached = _TOPO_TABLES_CACHE.get(device)
    if cached is None:
        cached = (
            torch.as_tensor(_R_COV_NP, dtype=torch.float64, device=device),
            torch.as_tensor(_NONBONDING_NP, dtype=torch.bool, device=device),
        )
        _TOPO_TABLES_CACHE[device] = cached
    return cached


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def smooth_switch(r: Tensor, r_on: float = 3.8, r_cut: float = 4.5) -> Tensor:
    """C^2 quintic Hermite switch: 1 for ``r <= r_on``, 0 for ``r >= r_cut``."""
    span = float(r_cut - r_on)
    if span <= 0.0:
        raise ValueError(f"r_cut ({r_cut}) must exceed r_on ({r_on})")
    u = ((r - r_on) / span).clamp(0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    return 1.0 - 10.0 * u3 + 15.0 * u2 * u2 - 6.0 * u3 * u2


def zbl_switched_pairs(
    r_ang: Tensor,
    zi: Tensor,
    zj: Tensor,
    r_cut: float = 1.5,
) -> Tensor:
    """Universal ZBL nuclear repulsion (kcal/mol) with SO3LR's C^inf switch off
    by ``r_cut`` Angstrom. Parameter-free and smooth through 2nd-order autograd."""
    pd = r_ang.dtype
    z1 = zi.to(pd)
    z2 = zj.to(pd)
    inside = (r_ang > 0.0) & (r_ang < r_cut)
    # Safe distances inside (0, r_cut) so unused branch never generates NaN grads
    r_safe = torch.where(inside, r_ang, torch.full_like(r_ang, 0.5 * r_cut))
    a_u = 0.8854 * BOHR2ANG / (z1.pow(0.23) + z2.pow(0.23))
    x = r_safe / a_u
    phi = (
        0.18175 * torch.exp(-3.19980 * x)
        + 0.50986 * torch.exp(-0.94229 * x)
        + 0.28022 * torch.exp(-0.40290 * x)
        + 0.02817 * torch.exp(-0.20162 * x)
    )
    e_kcal = (z1 * z2 / (r_safe * ANG2BOHR)) * phi * H2KCAL
    u = (r_safe / r_cut).clamp(1e-6, 1.0 - 1e-6)
    # Compute w = 1 / (1 + exp(1/(1-u) - 1/u)) stably without exp(-inf) NaN grads
    arg = (1.0 / (1.0 - u) - 1.0 / u).clamp(-80.0, 80.0)
    w = torch.sigmoid(-arg)
    return torch.where(inside, e_kcal * w, torch.zeros_like(r_ang))


def _bond_graph_scaled(z: np.ndarray, pos: np.ndarray, scale: float) -> np.ndarray:
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    cut = scale * (_R_COV_NP[z][:, None] + _R_COV_NP[z][None, :])
    metal = np.isin(z, list(tb.NONBONDING))
    adj = (d < cut) & ~metal[:, None] & ~metal[None, :]
    np.fill_diagonal(adj, False)
    return adj


def _hop_classes_from_adj(adj: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Map pairs ``(i, j)`` to 4 classes: 0=1-2, 1=1-3, 2=1-4, 3=1-5+/inter."""
    frag = tb.components(adj)
    hops = tb.hop_matrix(adj, max_hops=4)
    same = frag[i] == frag[j]
    h = hops[i, j]
    cls = np.full(len(i), 3, dtype=np.int64)
    cls[same & (h == 3)] = 2
    cls[same & (h == 2)] = 1
    cls[same & (h == 1)] = 0
    return cls


def _topology_targets_numpy(
    batch: dict,
    pair_idx: Tensor | None,
    atom_is_b: Tensor | None,
    band: tuple[float, float],
) -> tuple[Tensor, Tensor]:
    """Reference CPU NumPy hop-matrix implementation (fallback when ``slots``
    is absent from ``batch``)."""
    dev = batch["ai"].device
    z_all = batch["z"].detach().cpu().numpy().astype(np.int64)
    R_all = batch["R"].detach().cpu().numpy().astype(np.float64)
    adim = batch["atom_dimer"].detach().cpu().numpy().astype(np.int64)
    ai_all = batch["ai"].detach().cpu().numpy().astype(np.int64)
    aj_all = batch["aj"].detach().cpu().numpy().astype(np.int64)
    pdim_all = batch["pair_dimer"].detach().cpu().numpy().astype(np.int64)
    is_b_np = (atom_is_b.detach().cpu().numpy().astype(bool)
               if atom_is_b is not None else None)

    if pair_idx is not None:
        sel = pair_idx.detach().cpu().numpy().astype(np.int64)
        ai = ai_all[sel]
        aj = aj_all[sel]
        pdim = pdim_all[sel]
    else:
        ai, aj, pdim = ai_all, aj_all, pdim_all

    n_pairs = len(ai)
    if n_pairs == 0:
        return (torch.empty((0,), dtype=torch.long, device=dev),
                torch.empty((0,), dtype=torch.bool, device=dev))

    n_struct = int(batch["n"])
    counts = np.bincount(adim, minlength=n_struct)
    offsets = np.cumsum(counts) - counts

    cls_out = np.full(n_pairs, 3, dtype=np.int64)
    valid_out = np.zeros(n_pairs, dtype=bool)
    lo_scale = tb.BOND_SCALE * float(band[0])
    hi_scale = tb.BOND_SCALE * float(band[1])

    for s in range(n_struct):
        pmask = pdim == s
        if not np.any(pmask):
            continue
        o, ns = int(offsets[s]), int(counts[s])
        zs = z_all[o : o + ns]
        Rs = R_all[o : o + ns]
        li = ai[pmask] - o
        lj = aj[pmask] - o

        adj_nom = _bond_graph_scaled(zs, Rs, tb.BOND_SCALE)
        adj_lo = _bond_graph_scaled(zs, Rs, lo_scale)
        adj_hi = _bond_graph_scaled(zs, Rs, hi_scale)

        if is_b_np is not None:
            bs = is_b_np[o : o + ns]
            same_mon = bs[:, None] == bs[None, :]
            c_nom = _hop_classes_from_adj(adj_nom & same_mon, li, lj)
            c_lo = _hop_classes_from_adj(adj_lo & same_mon, li, lj)
            c_hi = _hop_classes_from_adj(adj_hi & same_mon, li, lj)
            cross = bs[li] != bs[lj]
            c_nom = np.where(cross, 3, c_nom)
            valid_s = np.where(cross, ~adj_hi[li, lj], c_lo == c_hi)
        else:
            c_nom = _hop_classes_from_adj(adj_nom, li, lj)
            c_lo = _hop_classes_from_adj(adj_lo, li, lj)
            c_hi = _hop_classes_from_adj(adj_hi, li, lj)
            valid_s = c_lo == c_hi

        cls_out[pmask] = c_nom
        valid_out[pmask] = valid_s

    return (torch.as_tensor(cls_out, dtype=torch.long, device=dev),
            torch.as_tensor(valid_out, dtype=torch.bool, device=dev))


@torch.no_grad()
def topology_targets_from_batch(
    batch: dict,
    pair_idx: Tensor | None = None,
    *,
    atom_is_b: Tensor | None = None,
    band: tuple[float, float] = (0.90, 1.15),
) -> tuple[Tensor, Tensor]:
    """Compute boundary-masked 4-class covalent hop targets for trainer loss.

    Never called by the model itself (keeps topology strictly out of model inputs).
    For each structure in ``batch``, evaluates the covalent graph at nominal
    ``BOND_SCALE = 1.25`` as well as tight ``1.25 * band[0]`` and loose
    ``1.25 * band[1]`` thresholds; any pair whose class changes between tight
    and loose graphs is masked out (``valid = False``), preventing discontinuous
    label cliffs across stretched bonds and transition states (Q13A).

    When ``atom_is_b`` is provided (SAPT dimer batches), cross-monomer pairs are
    labeled class 3 (``1-5+/inter``) unless their distance falls inside the
    loose covalent threshold (where they are masked out).

    Uses batched dense tensor matrix multiplications on ``batch["slots"]`` so
    it executes purely on ``batch["ai"].device`` with zero host synchronization.

    Returns ``(target_cls, valid_mask)`` on ``batch["ai"].device`` matching
    ``pair_idx`` (or all ``batch["ai"]`` pairs when ``pair_idx is None``).
    """
    dev = batch["ai"].device
    if pair_idx is not None:
        n_pairs = int(pair_idx.shape[0])
    else:
        n_pairs = int(batch["ai"].shape[0])
    if n_pairs == 0:
        return (torch.empty((0,), dtype=torch.long, device=dev),
                torch.empty((0,), dtype=torch.bool, device=dev))

    if "slots" not in batch or "atom_local" not in batch:
        return _topology_targets_numpy(batch, pair_idx, atom_is_b, band)

    slots = batch["slots"].to(device=dev, dtype=torch.bool)
    n, m = slots.shape
    adim = batch["atom_dimer"].to(device=dev, dtype=torch.long)
    local = batch["atom_local"].to(device=dev, dtype=torch.long)
    z = batch["z"].to(device=dev, dtype=torch.long)
    R = batch["R"].detach().to(device=dev, dtype=torch.float64)

    r_cov_t, nonbond_t = _topo_tables(dev)
    z_s = torch.zeros((n, m), dtype=torch.long, device=dev)
    z_s[adim, local] = z
    R_s = torch.zeros((n, m, 3), dtype=torch.float64, device=dev)
    R_s[adim, local] = R

    # Exact Euclidean distances without mm-cancellation so boundary checks match NumPy
    d = torch.cdist(R_s, R_s, compute_mode="donot_use_mm_for_euclid_dist")
    r_cov_s = r_cov_t[z_s]
    cut1 = r_cov_s[:, :, None] + r_cov_s[:, None, :]
    nonbond_s = nonbond_t[z_s]
    eye = torch.eye(m, dtype=torch.bool, device=dev).unsqueeze(0)
    valid_edge = (
        slots[:, :, None]
        & slots[:, None, :]
        & (~nonbond_s[:, :, None])
        & (~nonbond_s[:, None, :])
        & (~eye)
    )

    nom_scale = tb.BOND_SCALE
    lo_scale = tb.BOND_SCALE * float(band[0])
    hi_scale = tb.BOND_SCALE * float(band[1])

    if atom_is_b is not None:
        is_b = atom_is_b.to(device=dev, dtype=torch.bool)
        is_b_s = torch.zeros((n, m), dtype=torch.bool, device=dev)
        is_b_s[adim, local] = is_b
        same_mon = is_b_s[:, :, None] == is_b_s[:, None, :]
        adj_hi_raw = (d < hi_scale * cut1) & valid_edge
        bond_mask = valid_edge & same_mon
    else:
        is_b = None
        adj_hi_raw = None
        bond_mask = valid_edge

    # Stack (nom, lo, hi) adjacencies into (3*n, m, m) and compute 1/2/3-hop classes
    # in two batched float32 matmuls (note: any path of length <= 3 implies same component).
    a1 = torch.cat(
        [
            (d < nom_scale * cut1) & bond_mask,
            (d < lo_scale * cut1) & bond_mask,
            (d < hi_scale * cut1) & bond_mask,
        ],
        dim=0,
    )
    a1_f = a1.to(torch.float32)
    a2 = (torch.bmm(a1_f, a1_f) > 0.5) & (~a1) & (~eye)
    a3 = (torch.bmm(a2.to(torch.float32), a1_f) > 0.5) & (~a1) & (~a2) & (~eye)

    cls3 = torch.full((3 * n, m, m), 3, dtype=torch.long, device=dev)
    cls3 = torch.where(a3, 2, cls3)
    cls3 = torch.where(a2, 1, cls3)
    cls3 = torch.where(a1, 0, cls3)
    cls_nom, cls_lo, cls_hi = cls3.chunk(3, dim=0)

    if pair_idx is not None:
        ai_s = batch["ai"][pair_idx]
        aj_s = batch["aj"][pair_idx]
        pdim_s = batch["pair_dimer"][pair_idx]
    else:
        ai_s = batch["ai"]
        aj_s = batch["aj"]
        pdim_s = batch["pair_dimer"]
    lk_s = local[ai_s]
    ll_s = local[aj_s]

    c_nom = cls_nom[pdim_s, lk_s, ll_s]
    c_lo = cls_lo[pdim_s, lk_s, ll_s]
    c_hi = cls_hi[pdim_s, lk_s, ll_s]

    if is_b is not None:
        assert adj_hi_raw is not None
        cross = is_b[ai_s] != is_b[aj_s]
        c_nom = torch.where(cross, torch.full_like(c_nom, 3), c_nom)
        valid = torch.where(cross, ~adj_hi_raw[pdim_s, lk_s, ll_s], c_lo == c_hi)
    else:
        valid = c_lo == c_hi
    return c_nom, valid


class TopologyHead(nn.Module):
    """Smooth, strictly O(3)-invariant and i<->j symmetric bounded-logit edge
    topology classifier predicting ``(1-2, 1-3, 1-4, 1-5+/inter)``."""

    def __init__(
        self,
        x_dim: int = 128,
        degrees: tuple[int, ...] = (1, 2, 3, 4),
        n_rbf: int = 16,
        r_cut: float = 4.5,
        hidden: int = 128,
        logit_cap: float = 6.0,
        bond_dim: int = 0,
    ):
        super().__init__()
        self.x_dim = int(x_dim)
        self.degrees = tuple(int(d) for d in degrees)
        self.blocks = degree_blocks(self.degrees)
        self.k1 = sum(d == 1 for d in self.degrees)
        self.k2 = sum(d == 2 for d in self.degrees)
        self.r_cut = float(r_cut)
        self.logit_cap = float(logit_cap)
        self.rbf = GaussianRBF(n_rbf, self.r_cut)
        # Angular invariants: 1 dot per degree block + 2 per l=1 + 1 per l=2
        n_ang = len(self.blocks) + 2 * self.k1 + self.k2
        n_in = 2 * self.x_dim + n_rbf + n_ang + bond_dim
        self.net = mlp(n_in, hidden, len(TOPO_CLASSES), n_layers=3)

    def forward(
        self,
        x: Tensor,
        ev: Tensor,
        R: Tensor,
        src: Tensor,
        dst: Tensor,
        *,
        U: Tensor | None = None,
        T: Tensor | None = None,
        rt_len: Tensor | None = None,
        rt: Tensor | None = None,
        bond: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(logits (E, 4), probs (E, 4))`` for pairs ``(src, dst)``."""
        dt = x.dtype
        if not torch.compiler.is_compiling() and src.numel() == 0:
            empty = x.new_zeros((0, len(TOPO_CLASSES)))
            return empty, empty
        if rt_len is None or rt is None:
            d = R.to(dt)[dst] - R.to(dt)[src]
            r2 = (d * d).sum(-1)
            rt_len = torch.sqrt(r2 + EPS_R**2)
            rt = d / rt_len[:, None]
        else:
            rt_len = rt_len.to(dt)
            rt = rt.to(dt)
        rbf = self.rbf(rt_len)

        ev_t = ev.to(dt)
        ang_parts = [
            torch.tanh(
                (ev_t[src, a:b] * ev_t[dst, a:b]).sum(-1)
                / (4.0 * math.sqrt(b - a))
            )[:, None]
            for _, a, b in self.blocks
        ]
        if U is None or T is None:
            U, T = ev_cartesian(ev_t, self.degrees)
        else:
            U, T = U.to(dt), T.to(dt)
        ui, uj = U[src], U[dst]
        u_diff_r = ((ui - uj) * rt[:, :, None]).sum(1)
        u_prod_r = ((ui * rt[:, :, None]).sum(1)) * ((uj * rt[:, :, None]).sum(1))
        ang_parts.append(torch.tanh(u_diff_r / 4.0))
        ang_parts.append(torch.tanh(u_prod_r / 4.0))
        t_sum = T[src] + T[dst]
        t_rr = ((t_sum * rt[:, :, None, None]).sum(1) * rt[:, :, None]).sum(1)
        ang_parts.append(torch.tanh(t_rr / 4.0))
        if bond is not None:
            ang_parts.append(bond)

        # Factor linear projection of (x[src] + x[dst]) to node level (N vs E)
        lin0 = self.net[0]
        W = lin0.weight
        px = F.linear(x, W[:, : self.x_dim])
        rest = torch.cat([x[src] * x[dst], rbf, *ang_parts], dim=-1)
        h0 = F.linear(rest, W[:, self.x_dim :], lin0.bias) + px[src] + px[dst]
        raw = self.net[1:](h0)
        cap = self.logit_cap
        logits = cap * torch.tanh(raw / cap)
        probs = torch.softmax(logits, dim=-1)
        return logits, probs


class BondTopoModule(nn.Module):
    """Differentiable covalent bond-graph predictor producing ``(1-2, 1-3, 1-4, 1-5+/inter)``
    probabilities BEFORE the SO3LR trunk so non-covalent edges can be strictly gated out.

    Predicts a smooth, O(3)-invariant, ``i <-> j`` symmetric 1-2 bond probability
    ``b_ij in [0, 1)`` from purely local covalent-range geometry (``r < r_cut_bond``),
    initialised to the analytical covalent-radius prior (step-0 accuracy >99%), then
    computes smooth 2-hop and 3-hop covalent reachability via batched adjacency powers
    ``B^2`` and ``B^3`` on the padded structure slots. Because ``b_ij^2`` vanishes on
    non-covalent contacts, disconnected monomers never leak into each other's 1-3 / 1-4
    classes or trunk edge gates ``g_trunk = (1 - p_inter)^2``.
    """

    def __init__(
        self,
        r_cut_bond: float = 3.8,
        r_on_bond: float | None = None,
        n_rbf: int = 16,
        embed_dim: int = 32,
        hidden: int = 64,
        logit_cap: float = 12.0,
        hop_sharpness: float = 8.0,
        max_z: int = elements.MAX_Z,
    ):
        super().__init__()
        self.r_cut_bond = float(r_cut_bond)
        self.r_on_bond = (
            min(3.0, self.r_cut_bond - 0.5)
            if r_on_bond is None
            else float(r_on_bond)
        )
        self.n_rbf = int(n_rbf)
        self.embed_dim = int(embed_dim)
        self.hidden = int(hidden)
        self.logit_cap = float(logit_cap)
        self.hop_sharpness = float(hop_sharpness)
        self.max_z = int(max_z)

        r_cov = np.zeros(self.max_z + 1, dtype=np.float32)
        n_copy = min(len(_R_COV_NP), self.max_z + 1)
        r_cov[:n_copy] = np.clip(_R_COV_NP[:n_copy], 0.2, None).astype(np.float32)
        nonbond = np.zeros(self.max_z + 1, dtype=bool)
        nb_copy = min(len(_NONBONDING_NP), self.max_z + 1)
        nonbond[:nb_copy] = _NONBONDING_NP[:nb_copy]
        self.register_buffer("r_cov", torch.from_numpy(r_cov), persistent=False)
        self.register_buffer("nonbonding", torch.from_numpy(nonbond), persistent=False)

        self.rbf = GaussianRBF(self.n_rbf, self.r_cut_bond)
        self.z_embed = nn.Embedding(self.max_z + 1, self.embed_dim)
        nn.init.normal_(self.z_embed.weight, std=0.1)
        n_in = 2 * self.embed_dim + self.n_rbf + 3
        self.bond_mlp = mlp(n_in, self.hidden, 1, n_layers=2)
        nn.init.zeros_(self.bond_mlp[-1].weight)
        nn.init.zeros_(self.bond_mlp[-1].bias)

    def forward(
        self,
        z: Tensor,
        R: Tensor,
        i_n: Tensor,
        j_n: Tensor,
        pdim_n: Tensor,
        atom_local: Tensor,
        slots: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(topo_logits (E, 4), topo_probs (E, 4), g_trunk (E,))``."""
        dt = R.dtype
        if not torch.compiler.is_compiling() and i_n.numel() == 0:
            empty4 = R.new_zeros((0, len(TOPO_CLASSES)))
            empty1 = R.new_zeros((0,))
            return empty4, empty4, empty1

        d_u = R[j_n] - R[i_n]
        r2_u = (d_u * d_u).sum(-1)
        r_u = torch.sqrt(r2_u + 1e-30)
        rt_len_u = torch.sqrt(r2_u + EPS_R**2)

        z_idx = z.clamp(0, self.max_z)
        zi, zj = z_idx[i_n], z_idx[j_n]
        r_cov_t = self.r_cov.to(dt)
        r_cov_sum = (r_cov_t[zi] + r_cov_t[zj]).clamp_min(0.4)
        r_norm = rt_len_u / r_cov_sum
        nb_pair = self.nonbonding[zi] | self.nonbonding[zj]

        cap = self.logit_cap
        l0 = torch.where(
            nb_pair,
            r_norm.new_full(r_norm.shape, -cap),
            20.0 * (tb.BOND_SCALE - r_norm),
        )
        fc_bond = smooth_switch(r_u, self.r_on_bond, self.r_cut_bond).to(dt)
        b0 = fc_bond * torch.sigmoid(cap * torch.tanh(l0 / cap))
        b0_deg = b0 * b0
        deg = (
            b0_deg.new_zeros(z.shape[0])
            .index_add(0, i_n, b0_deg)
            .index_add(0, j_n, b0_deg)
        )

        ez = self.z_embed(z_idx).to(dt)
        rbf_b = self.rbf(rt_len_u)
        feat = torch.cat(
            [
                ez[i_n] + ez[j_n],
                ez[i_n] * ez[j_n],
                rbf_b,
                torch.tanh(r_norm * 0.25)[:, None],
                (deg[i_n] + deg[j_n])[:, None],
                (deg[i_n] * deg[j_n])[:, None],
            ],
            dim=-1,
        )
        dl = self.bond_mlp(feat).squeeze(-1)
        logit_12 = cap * torch.tanh((l0 + dl) / cap)
        b_ij = fc_bond * torch.sigmoid(logit_12)

        n_s, m_s = slots.shape
        li = atom_local[i_n]
        lj = atom_local[j_n]
        pdim2 = torch.cat([pdim_n, pdim_n], dim=0)
        l1 = torch.cat([li, lj], dim=0)
        l2 = torch.cat([lj, li], dim=0)
        B = b_ij.new_zeros((n_s, m_s, m_s)).index_put(
            (pdim2, l1, l2), torch.cat([b_ij, b_ij], dim=0)
        )
        # Exact symmetric 2-hop and simple 3-hop non-backtracking walk counts:
        # B3_simple[i,j] = (B^3)[i,j] - (D_i + D_j) B[i,j] + B[i,j]^3 >= 0 (i != j),
        # where D_i = (B^2)[i,i] = sum_k B[i,k]^2.
        B2 = torch.bmm(B, B)
        B3 = torch.bmm(B2, B)
        diag2 = torch.diagonal(B2, dim1=-2, dim2=-1)
        b2_ij = B2[pdim_n, li, lj]
        b3_ij = (
            B3[pdim_n, li, lj]
            - (diag2[pdim_n, li] + diag2[pdim_n, lj]) * b_ij
            + (b_ij * b_ij) * b_ij
        )

        k_hop = self.hop_sharpness
        a1 = b_ij
        a2 = -torch.expm1(-k_hop * (b2_ij * b2_ij))
        a3 = -torch.expm1(-k_hop * (b3_ij * b3_ij))
        o1 = 1.0 - a1
        o2 = 1.0 - a2
        o3 = 1.0 - a3

        p12 = a1
        p13 = o1 * a2
        p14 = o1 * o2 * a3
        p_inter = o1 * o2 * o3
        probs = torch.stack([p12, p13, p14, p_inter], dim=-1)
        logits = torch.log(probs + 1e-7)
        g_trunk = (1.0 - p_inter) * (1.0 - p_inter)
        return logits, probs, g_trunk


class GlobalQEqLayer(nn.Module):
    """Closed-form O(N) global charge equilibration conserving total charge Q
    in float64 without monomer boundaries (Q4A / Q10B).

    Supports four charge priors:
    - ``"so3lr_q"``: globally shifted SO3LR partial-charge anchor (Wave A-E).
    - ``"so3lr_q_local"``: strictly local unshifted SO3LR charge prior decoupled
      from hardness ``eta`` (Wave F).
    - ``"topo_bond_flow"``: topology-gated antisymmetric covalent bond flux
      (exact zero sum on every covalent component) plus sparse local formal-charge
      head ``q_formal`` (Wave G).
    - ``"none"``: element + local electronegativity head only.

    Optional ``signed_eta=True`` predicts separate bounded log-hardnesses
    ``(eta_pos, eta_neg)`` smoothly switched by ``sigmoid(dQ / signed_eta_tau)``
    so positive residual charge flows to basic/cationic sites and negative
    residual charge flows to acidic/anionic sites while staying C-infinity smooth
    and exactly conserving ``sum_{i in s} q_i = Q_s`` in float64.
    """

    def __init__(
        self,
        n_feat: int = 128,
        prior: str = "so3lr_q",
        eta_min: float = 0.1,
        eta_log_cap: float | None = None,
        n_rbf: int = 16,
        flow_cap: float = 1.5,
        signed_eta: bool = False,
        signed_eta_tau: float = 0.02,
        formal_classes: bool = False,
        max_z: int = elements.MAX_Z,
        bond_dim: int = 0,
    ):
        super().__init__()
        if prior not in QEQ_PRIORS:
            raise ValueError(f"prior {prior!r} not in {QEQ_PRIORS}")
        self.n_feat = int(n_feat)
        self.prior = str(prior)
        self.eta_min = float(eta_min)
        self.eta_log_cap = None if eta_log_cap is None else float(eta_log_cap)
        if self.eta_log_cap is not None and self.eta_log_cap <= 0.0:
            raise ValueError(f"eta_log_cap must be positive, got {self.eta_log_cap}")
        self.flow_cap = float(flow_cap)
        if self.flow_cap <= 0.0:
            raise ValueError(f"flow_cap must be positive, got {self.flow_cap}")
        self.signed_eta = bool(signed_eta)
        self.signed_eta_tau = float(signed_eta_tau)
        if formal_classes and prior != "topo_bond_flow":
            raise ValueError("formal_classes requires topo_bond_flow")
        self.formal_classes = formal_classes
        if self.signed_eta_tau <= 0.0:
            raise ValueError(f"signed_eta_tau must be positive, got {self.signed_eta_tau}")
        if self.signed_eta and self.eta_log_cap is None:
            self.eta_log_cap = 4.6

        eta_dim = 2 if self.signed_eta else 1
        self.chi0 = nn.Embedding(max_z + 1, 1)
        self.eta0 = nn.Embedding(max_z + 1, eta_dim)
        nn.init.zeros_(self.chi0.weight)
        if self.eta_log_cap is not None:
            nn.init.zeros_(self.eta0.weight)
        else:
            nn.init.constant_(self.eta0.weight, _softplus_inv(1.0 - self.eta_min))
        self.chi_mlp = mlp(n_feat, n_feat, 1, n_layers=2)
        self.eta_mlp = mlp(n_feat, n_feat, eta_dim, n_layers=2)
        for head in (self.chi_mlp[-1], self.eta_mlp[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        if self.prior == "topo_bond_flow":
            self.flow_mlp: nn.Module | None = mlp(
                2 * n_feat + int(n_rbf) + bond_dim, n_feat, 1, n_layers=2
            )
            nn.init.zeros_(self.flow_mlp[-1].weight)
            nn.init.zeros_(self.flow_mlp[-1].bias)
        else:
            self.flow_mlp = None

    @staticmethod
    def unpack_qunc_inv_eta(
        chi: Tensor,
        eta_qeq: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return float64 ``(q_unc, inv_eta_pos, inv_eta_neg)`` from ``(chi, eta_qeq)``."""
        eta_d = eta_qeq.to(torch.float64)
        if eta_d.ndim == 2:
            eta_pos = eta_d[:, 0]
            eta_neg = eta_d[:, 1]
            q_unc = (-chi.to(torch.float64)) / eta_pos
            return q_unc, 1.0 / eta_pos, 1.0 / eta_neg
        q_unc = (-chi.to(torch.float64)) / eta_d
        inv_eta = 1.0 / eta_d
        return q_unc, inv_eta, inv_eta

    def _compute_bond_flow(
        self,
        n_atoms: int,
        h: Tensor,
        edge_i: Tensor | None,
        edge_j: Tensor | None,
        edge_rbf: Tensor | None,
        edge_gate: Tensor | None,
    ) -> Tensor:
        assert self.flow_mlp is not None
        if edge_i is None or edge_j is None or edge_rbf is None or edge_gate is None:
            return torch.zeros(n_atoms, dtype=torch.float64, device=h.device)
        if not torch.compiler.is_compiling() and edge_i.numel() == 0:
            return torch.zeros(n_atoms, dtype=torch.float64, device=h.device)
        lin0 = self.flow_mlp[0]
        W = lin0.weight
        nf = self.n_feat
        pa = F.linear(h, W[:, :nf])
        pb = F.linear(h, W[:, nf : 2 * nf])
        pr = F.linear(edge_rbf, W[:, 2 * nf :], lin0.bias)
        h_ij = pa[edge_i] + pb[edge_j] + pr
        h_ji = pa[edge_j] + pb[edge_i] + pr
        f_ij = self.flow_mlp[1:](h_ij).squeeze(-1).double()
        f_ji = self.flow_mlp[1:](h_ji).squeeze(-1).double()
        cap = self.flow_cap
        phi_ij = edge_gate.double() * (cap * torch.tanh((f_ij - f_ji) / cap))
        return (
            phi_ij.new_zeros(n_atoms)
            .index_add(0, edge_i, phi_ij)
            .index_add(0, edge_j, -phi_ij)
        )

    def _equilibrate_signed(
        self,
        q_unc: Tensor,
        eta_pos: Tensor,
        eta_neg: Tensor,
        unit: Tensor,
        unit_charge: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        n_units = unit_charge.shape[0]
        sum_qunc = q_unc.new_zeros(n_units).index_add(0, unit, q_unc)
        dQ = unit_charge.double() - sum_qunc
        sig = torch.sigmoid(dQ / self.signed_eta_tau)
        inv_pos = 1.0 / eta_pos
        inv_neg = 1.0 / eta_neg
        c_pos = inv_pos.new_zeros(n_units).index_add(0, unit, inv_pos)
        c_neg = inv_neg.new_zeros(n_units).index_add(0, unit, inv_neg)
        c_eff_u = (sig * c_pos + (1.0 - sig) * c_neg).clamp_min(1e-30)
        sig_a = sig[unit]
        inv_eff = sig_a * inv_pos + (1.0 - sig_a) * inv_neg
        lam = dQ / c_eff_u
        q = q_unc + lam[unit] * inv_eff
        chi = -eta_pos * q_unc
        eta_pair = torch.stack([eta_pos, eta_neg], dim=-1)
        return q, chi, eta_pair

    def forward(
        self,
        z: Tensor,
        h: Tensor,
        unit: Tensor,
        unit_charge: Tensor,
        q_prior: Tensor | None = None,
        *,
        edge_i: Tensor | None = None,
        edge_j: Tensor | None = None,
        edge_rbf: Tensor | None = None,
        edge_gate: Tensor | None = None,
        bond: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return float64 ``(q, chi, eta)`` per atom with exact ``sum_{i in s} q_i = Q_s``.

        When ``signed_eta=True``, ``eta`` has shape ``(N, 2)`` holding
        ``[eta_pos, eta_neg]`` and ``chi = -eta_pos * q_unc``.
        """
        z_idx = z.clamp(0, self.chi0.num_embeddings - 1)
        dchi = self.chi_mlp(h).squeeze(-1).double()
        raw_eta = self.eta0(z_idx).double() + self.eta_mlp(h).double()
        if self.eta_log_cap is not None:
            cap = self.eta_log_cap
            eta_full = torch.exp(cap * torch.tanh(raw_eta / cap))
        else:
            eta_full = self.eta_min + F.softplus(raw_eta)

        n_units = unit_charge.shape[0]

        if self.prior == "topo_bond_flow":
            if bond is not None:
                # Same bond input for both directions preserves antisymmetric flux.
                edge_rbf = torch.cat((edge_rbf, bond), -1)
            q_flow = self._compute_bond_flow(
                z.shape[0], h, edge_i, edge_j, edge_rbf, edge_gate
            )
            q_formal = self.chi0(z_idx).squeeze(-1).double() + dchi
            if self.formal_classes:
                # Latent integer states, not a rounding operation on partial
                # charges. The separate continuous antisymmetric flow is intact.
                levels = torch.arange(-2, 3, device=h.device, dtype=q_formal.dtype)
                logits = -2.0 * (q_formal[:, None] - levels).square()
                q_formal = (logits.softmax(-1) * levels).sum(-1)
            q_unc = q_flow + q_formal
            if self.signed_eta:
                return self._equilibrate_signed(
                    q_unc, eta_full[:, 0], eta_full[:, 1], unit, unit_charge
                )
            eta = eta_full.squeeze(-1)
            inv_eta = 1.0 / eta
            sum_inv = inv_eta.new_zeros(n_units).index_add(0, unit, inv_eta).clamp_min(1e-30)
            sum_qunc = q_unc.new_zeros(n_units).index_add(0, unit, q_unc)
            lam = (unit_charge.double() - sum_qunc) / sum_inv
            q = q_unc + lam[unit] * inv_eta
            chi = -eta * q_unc
            return q, chi, eta

        if self.prior == "so3lr_q_local" and q_prior is not None:
            q_unc = q_prior.double() + self.chi0(z_idx).squeeze(-1).double() + dchi
            if self.signed_eta:
                return self._equilibrate_signed(
                    q_unc, eta_full[:, 0], eta_full[:, 1], unit, unit_charge
                )
            eta = eta_full.squeeze(-1)
            inv_eta = 1.0 / eta
            sum_inv = inv_eta.new_zeros(n_units).index_add(0, unit, inv_eta).clamp_min(1e-30)
            sum_qunc = q_unc.new_zeros(n_units).index_add(0, unit, q_unc)
            lam = (unit_charge.double() - sum_qunc) / sum_inv
            q = q_unc + lam[unit] * inv_eta
            chi = -eta * q_unc
            return q, chi, eta

        if self.signed_eta:
            q_unc = (
                q_prior.double() + dchi
                if (self.prior == "so3lr_q" and q_prior is not None)
                else self.chi0(z_idx).squeeze(-1).double() + dchi
            )
            return self._equilibrate_signed(
                q_unc, eta_full[:, 0], eta_full[:, 1], unit, unit_charge
            )

        eta = eta_full.squeeze(-1)
        inv_eta = 1.0 / eta
        sum_inv = inv_eta.new_zeros(n_units).index_add(0, unit, inv_eta).clamp_min(1e-30)
        if self.prior == "so3lr_q" and q_prior is not None:
            chi = -eta * q_prior.double() + dchi
        else:
            chi = self.chi0(z_idx).squeeze(-1).double() + dchi
        chi_over_eta = chi * inv_eta
        sum_ce = inv_eta.new_zeros(n_units).index_add(0, unit, chi_over_eta)
        lam = (unit_charge.double() + sum_ce) / sum_inv
        q = (lam[unit] - chi) * inv_eta
        return q, chi, eta


_ATOM_PROP_KEYS: tuple[str, ...] = (
    "q", "n_act", "cn", "mu", "th", "g_el", "alpha_iso", "sqrt_alpha",
    "beta_pol", "eta", "beta", "A", "B", "D", "C", "eta_B",
    "vecs", "tens", "beta_def", "d_sr", "Q_sr", "shell_M", "shell_T", "shell_b",
)


class FF4FullEnergy(nn.Module):
    """Monomer-agnostic continuous SAPT + total-energy force field (FF4-full).

    Satisfies the :mod:`apnet_pt.total_energy` contract when ``groups`` is
    provided, while also supporting SAPT(DFT) dimer supervision via
    :meth:`sapt_readout_q9a`.
    """

    def __init__(
        self,
        so3lr_trunk: SO3LRTrunk | HybridTrunk | SpinTrunk | DoubleHelixTrunk | FF7Trunk,
        groups: Sequence[str] = (),
        *,
        n_feat: int = 128,
        n_chan: int = 16,
        n_rbf: int = 16,
        r_cut_topo: float = 4.5,
        r_on_topo: float = 3.8,
        rho_tr: float = 4.0,
        topo_hidden: int = 128,
        topo_logit_cap: float = 6.0,
        topo_mode: str = "trunk_head",
        covalent_trunk_gate: bool = False,
        r_cut_bond: float = 3.8,
        bond_topo_hidden: int = 64,
        bond_topo_embed: int = 32,
        bond_topo_logit_cap: float = 12.0,
        bond_topo_hop_sharpness: float = 8.0,
        msg_gate_mode: str = "learned_123",
        screen_mode: str = "free",
        qeq_prior: str = "so3lr_q",
        qeq_eta_log_cap: float | None = None,
        qeq_flow_cap: float = 1.5,
        qeq_signed_eta: bool = False,
        qeq_signed_eta_tau: float = 0.02,
        qeq_formal_classes: bool = False,
        use_charge_embed: bool = True,
        freeze_trunk: bool = False,
        elst_screen: str = "none",
        use_nlh: bool = False,
        nlh_r_cut: float = 1.5,
        use_elst: bool = True,
        use_exch: bool = True,
        use_pol: bool = True,
        use_ct: bool = True,
        use_disp: bool = True,
        sr_shell: bool = False,
        transverse_invariants: bool = False,
        transverse_decay: bool = False,
        alpha_anisotropy: bool = False,
        pol_field: str = "net_multipole",
        learnable_a_pol_field: bool = True,
        a_pol_field_init: float = A_POL_FIELD_INIT,
        phi_hidden: int = 128,
        phi_layers: int = 2,
        use_phi: bool = True,
        pair_residual: bool = False,
        pair_bond: bool = False,
        pair_angular: bool = False,
        pair_angular_inner: tuple[float, float] | None = None,
        use_shift: bool = True,
        trunk_dtype: torch.dtype = torch.float32,
        physics_dtype: torch.dtype = torch.float64,
        kernel_mode: str = "exact",
        point_x: float | None = None,
        check_spd: bool = True,
        element_init: dict | None = None,
    ):
        super().__init__()
        self.double_helix = isinstance(so3lr_trunk, DoubleHelixTrunk)
        if pair_bond and not (
            pair_residual and self.double_helix and so3lr_trunk.return_bonds
            and topo_mode == "trunk_head"
        ):
            raise ValueError("pair_bond needs DH bond outputs, trunk_head and pair_residual")
        self.pair_bond = pair_bond
        bond_dim = 0
        if self.double_helix and so3lr_trunk.unified:
            if topo_mode != "trunk_head" or qeq_prior != "topo_bond_flow":
                raise ValueError("dh_unified requires trunk_head and topo_bond_flow")
            bond_dim = so3lr_trunk.bond_dim
        self.ff7 = isinstance(so3lr_trunk, FF7Trunk)
        if self.ff7 and topo_mode != "trunk_head":
            raise ValueError("FF7 requires trunk_head topology")
        if isinstance(so3lr_trunk, (HybridTrunk, SpinTrunk, DoubleHelixTrunk, FF7Trunk)):
            if use_charge_embed or qeq_prior not in ("none", "topo_bond_flow"):
                raise ValueError("scratch trunk requires no charge embedding or SO3LR prior")
            if so3lr_trunk.cutoff != r_cut_topo:
                raise ValueError("trunk cutoff must match r_cut_topo")
        if elst_screen not in ELST_SCREEN_MODES:
            raise ValueError(f"elst_screen {elst_screen!r} not in {ELST_SCREEN_MODES}")
        if msg_gate_mode not in MSG_GATE_MODES:
            raise ValueError(f"msg_gate_mode {msg_gate_mode!r} not in {MSG_GATE_MODES}")
        if screen_mode not in SCREEN_MODES:
            raise ValueError(f"screen_mode {screen_mode!r} not in {SCREEN_MODES}")
        if topo_mode not in TOPO_MODES:
            raise ValueError(f"topo_mode {topo_mode!r} not in {TOPO_MODES}")
        if covalent_trunk_gate and topo_mode != "bond_graph":
            raise ValueError("covalent_trunk_gate=True requires topo_mode='bond_graph'")
        if pol_field not in ("net_multipole", "charge_penetration"):
            raise ValueError(f"unsupported pol_field {pol_field!r}")
        if kernel_mode not in physics.MODES:
            raise ValueError(f"kernel_mode {kernel_mode!r} not in {physics.MODES}")

        self.groups = list(groups)
        self.n_feat = int(n_feat)
        self.n_chan = int(n_chan)
        self.r_cut_topo = float(r_cut_topo)
        self.r_on_topo = float(r_on_topo)
        self.topo_mode = str(topo_mode)
        self.covalent_trunk_gate = bool(covalent_trunk_gate)
        self.r_cut_bond = float(r_cut_bond)
        self.msg_gate_mode = str(msg_gate_mode)
        self.screen_mode = str(screen_mode)
        self.use_charge_embed = bool(use_charge_embed)
        self.elst_screen = str(elst_screen)
        self.use_nlh = bool(use_nlh)
        self.nlh_r_cut = float(nlh_r_cut)
        self.use_elst = bool(use_elst)
        self.use_exch = bool(use_exch)
        self.use_pol = bool(use_pol)
        self.use_ct = bool(use_ct)
        self.use_disp = bool(use_disp)
        # Optional total-energy term; never part of the direct SAPT projection.
        self.many_body: nn.Module | None = None
        self.sr_shell = bool(sr_shell)
        self.transverse_invariants = bool(transverse_invariants)
        if transverse_decay and transverse_invariants:
            raise ValueError("choose either transverse amplitude or decay")
        self.transverse_decay = transverse_decay
        self.alpha_anisotropy = bool(alpha_anisotropy)
        self.pol_field = str(pol_field)
        self.learnable_a_pol_field = bool(learnable_a_pol_field)
        self.a_pol_field_init = float(a_pol_field_init)
        self.use_phi = bool(use_phi)
        self.use_shift = bool(use_shift)
        self.trunk_dtype = trunk_dtype
        self.physics_dtype = physics_dtype
        self.point_x: float | None = None if point_x is None else float(point_x)
        self.kernel_mode: str = str(kernel_mode)
        self.check_spd: bool = bool(check_spd)

        # 1. Structure-wide SO3LR trunk (T-M default: 4.5 A, F=128, l=1..4)
        self.so3lr_trunk = so3lr_trunk.to(trunk_dtype)
        if freeze_trunk:
            self.so3lr_trunk.requires_grad_(False)
        x_dim = self.so3lr_trunk.num_features
        degrees = self.so3lr_trunk.degrees

        # 2. Smooth edge topology module (either post-trunk TopologyHead or pre-trunk BondTopoModule)
        if self.topo_mode == "bond_graph":
            self.topo_head: TopologyHead | None = None
            self.bond_topo: BondTopoModule | None = BondTopoModule(
                r_cut_bond=self.r_cut_bond,
                n_rbf=n_rbf,
                embed_dim=bond_topo_embed,
                hidden=bond_topo_hidden,
                logit_cap=bond_topo_logit_cap,
                hop_sharpness=bond_topo_hop_sharpness,
            ).to(trunk_dtype)
        else:
            self.topo_head = TopologyHead(
                x_dim=x_dim,
                degrees=degrees,
                n_rbf=n_rbf,
                r_cut=self.r_cut_topo,
                hidden=topo_hidden,
                logit_cap=topo_logit_cap,
                bond_dim=bond_dim,
            ).to(trunk_dtype)
            self.bond_topo = None

        # 3. Topology-gated FF1Layer physics adapter
        self.adapter = SO3LRFeatureTrunk(
            n_feat=n_feat,
            n_chan=n_chan,
            n_rbf=n_rbf,
            r_cut=self.r_cut_topo,
            rho_tr=rho_tr,
            adapter=True,
            x_dim=x_dim,
            degrees=degrees,
        ).to(trunk_dtype)

        # 4. Closed-form global QEq
        self.qeq = GlobalQEqLayer(
            n_feat=n_feat,
            prior=qeq_prior,
            eta_log_cap=qeq_eta_log_cap,
            n_rbf=n_rbf,
            flow_cap=qeq_flow_cap,
            bond_dim=bond_dim,
            signed_eta=qeq_signed_eta,
            signed_eta_tau=qeq_signed_eta_tau,
            formal_classes=qeq_formal_classes,
        ).to(trunk_dtype)
        self._local_q = self.qeq.prior in ("so3lr_q_local", "topo_bond_flow")
        self._use_q_so3lr = self.qeq.prior in ("so3lr_q", "so3lr_q_local")

        # 5. FF-3 element tables and atomic property heads
        for name in elements.TABLE_NAMES:
            self.register_buffer(
                name, torch.tensor(elements.table(name), dtype=torch.float64)
            )
        # Effective core exponent for range-splitting: ignore dummy beta_core where n_core == 0
        self.register_buffer(
            "_beta_core_eff",
            torch.where(
                self.n_core > 0.0,
                self.beta_core,
                torch.full_like(self.beta_core, 1e9),
            ),
            persistent=False,
        )
        init = {**default_element_init(), **(element_init or {})}
        for name in GUESS_NAMES:
            self.register_buffer(
                f"log_{name}0",
                torch.tensor(init[name], dtype=torch.float64).log(),
            )
        for name, table in (
            ("scalar_bound", SCALAR_HEADS),
            ("vector_bound", VECTOR_HEADS),
            ("tensor_bound", TENSOR_HEADS),
        ):
            self.register_buffer(
                name,
                torch.tensor(list(table.values()), dtype=physics_dtype),
                persistent=False,
            )

        self.guess = nn.Embedding(elements.MAX_Z + 1, len(GUESS_NAMES))
        nn.init.zeros_(self.guess.weight)
        self.gamma_raw = nn.Parameter(torch.zeros(elements.MAX_Z + 1, 2))
        self.prop_head = mlp(n_feat + 4, n_feat, len(SCALAR_HEADS), 2).to(trunk_dtype)
        self.vec_readout = nn.Linear(n_chan, 1 + len(VECTOR_HEADS), bias=False).to(trunk_dtype)
        self.ten_readout = nn.Linear(n_chan, 1 + len(TENSOR_HEADS), bias=False).to(trunk_dtype)
        nn.init.zeros_(self.prop_head[-1].weight)
        nn.init.zeros_(self.prop_head[-1].bias)
        with torch.no_grad():
            self.vec_readout.weight.mul_(0.1)
            self.ten_readout.weight.mul_(0.1)
        self.beta_def_guess = nn.Embedding(elements.MAX_Z + 1, 1)
        nn.init.zeros_(self.beta_def_guess.weight)
        self.beta_def_head = mlp(n_feat + 4, n_feat, 1, 2).to(trunk_dtype)
        nn.init.zeros_(self.beta_def_head[-1].weight)
        nn.init.zeros_(self.beta_def_head[-1].bias)
        self.sr_vec_readout = nn.Linear(n_chan, 1, bias=False).to(trunk_dtype)
        self.sr_ten_readout = nn.Linear(n_chan, 1, bias=False).to(trunk_dtype)
        nn.init.zeros_(self.sr_vec_readout.weight)
        nn.init.zeros_(self.sr_ten_readout.weight)

        self.kappa_ex_raw = nn.Parameter(torch.zeros(4))
        self.kappa_ct_raw = nn.Parameter(torch.zeros(4))
        self.disp_raw = nn.Parameter(
            torch.tensor(
                [_softplus_inv(0.4), _softplus_inv(4.9 - 0.5), _softplus_inv(1.0)],
                dtype=torch.float64,
            )
        )
        if self.pol_field == "net_multipole" and self.learnable_a_pol_field:
            p0 = (self.a_pol_field_init - A_POL_FIELD_MIN) / (
                A_POL_FIELD_MAX - A_POL_FIELD_MIN
            )
            self.a_pol_field_raw = nn.Parameter(
                torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float64)
            )
        else:
            self.register_parameter("a_pol_field_raw", None)

        # 6. Smooth per-class gating parameters (classes 0=1-2, 1=1-3, 2=1-4; class 3 fixed)
        def _init_screen_logits(vals: tuple[float, float, float]) -> Tensor:
            p0, p1, p2 = vals
            if self.screen_mode == "monotonic":
                r2 = p2
                r1 = p1 / max(p2, 1e-6)
                r0 = p0 / max(p1, 1e-6)
                return torch.tensor([_logit(r0), _logit(r1), _logit(r2)], dtype=torch.float64)
            return torch.tensor([_logit(p0), _logit(p1), _logit(p2)], dtype=torch.float64)

        self.w_msg_logits = nn.Parameter(
            torch.tensor([_logit(p) for p in DEFAULT_MSG_WEIGHTS], dtype=torch.float64)
        )
        self.screen_exch_logits = nn.Parameter(_init_screen_logits(DEFAULT_SCREEN_EXCH))
        self.screen_ct_logits = nn.Parameter(_init_screen_logits(DEFAULT_SCREEN_CT))
        self.screen_pol_logits = nn.Parameter(_init_screen_logits(DEFAULT_SCREEN_POL))
        self.screen_elst_logits = nn.Parameter(_init_screen_logits(DEFAULT_SCREEN_ELST))

        # 7. Short-range per-atom residual energy head phi^(t)(x_i, h_i, q_i) + ElementShift
        if self.use_phi and self.groups:
            layers: list[nn.Module] = []
            width = x_dim + n_feat + 1
            for _ in range(phi_layers):
                layers += [nn.Linear(width, phi_hidden), nn.SiLU()]
                width = phi_hidden
            last = nn.Linear(width, len(self.groups))
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            self.phi: nn.Module | None = nn.Sequential(*layers, last).to(trunk_dtype)
        else:
            self.phi = None
        self.shift: ElementShift | None = (
            ElementShift(self.groups) if (self.use_shift and self.groups) else None
        )
        if pair_angular_inner is not None and not pair_angular:
            raise ValueError("pair_angular_inner requires pair_angular=True")
        if pair_angular and not pair_residual:
            raise ValueError("pair_angular requires pair_residual=True")
        if pair_residual and self.r_cut_topo < PairResidual.cutoff:
            raise ValueError("pair residual needs a neighbor radius of at least 4.5 Å")
        self.pair_residual = (
            PairResidual(n_feat, angular=pair_angular, inner=pair_angular_inner,
                         bond_dim=so3lr_trunk.bond_dim if pair_bond else 0).to(trunk_dtype)
            if pair_residual else None
        )

    @classmethod
    def from_scratch(
        cls, backbone: str, *, head_seed: int | None = None,
        group_size: int | None = None, **kwargs,
    ) -> "FF4FullEnergy":
        """Build a trainable G2-compatible trunk and fresh heads, with no checkpoint.

        ``backbone`` selects ``hybrid`` or ``hybrid_depthwise`` (3 Å local)
        or ``so3krates``, ``spin2``, ``spin2_attn``, ``spin3``, ``spin3_attn``, ``spin4``
        or ``dh_trunk``, ``dh_unified`` (three layers). All use the topology radius.
        ``group_size`` sets the hybrid's short-edge channel block width.
        Set ``head_seed`` to match downstream parameters across architectures.
        """
        kwargs.setdefault("use_charge_embed", False)
        kwargs.setdefault("qeq_prior", "topo_bond_flow")
        cutoff = kwargs.get("r_cut_topo", 4.5)
        if backbone in ("hybrid", "hybrid_depthwise"):
            trunk = HybridTrunk(
                cutoff=cutoff, depthwise=backbone == "hybrid_depthwise",
                group_size=group_size,
            )
        elif backbone in ("spin2", "spin2_attn", "spin3", "spin3_attn", "spin4"):
            if group_size is not None:
                raise ValueError("group_size applies only to hybrid backbones")
            trunk = SpinTrunk(int(backbone[4]), cutoff, attention=backbone.endswith("_attn"))
        elif backbone.startswith("ff7_"):
            if group_size is not None:
                raise ValueError("group_size applies only to hybrid backbones")
            trunk = FF7Trunk(backbone[4:5], backbone[5:])
        elif backbone in ("dh_trunk", "dh_unified"):
            if group_size is not None:
                raise ValueError("group_size applies only to hybrid backbones")
            trunk = DoubleHelixTrunk(
                cutoff, unified=backbone == "dh_unified",
                return_bonds=kwargs.get("pair_bond", False),
                repeat_last=kwargs.pop("helix_recurrent", False),
            )
        elif backbone == "so3krates":
            if group_size is not None:
                raise ValueError("group_size applies only to hybrid backbones")
            trunk = SO3LRTrunk(
                cutoff=cutoff, num_layers=3, num_features=128, num_heads=4,
                degrees=(1, 2, 3, 4), num_rbf=32, avg_num_neighbors=16.0,
            )
        else:
            raise ValueError(f"unknown FF4 backbone {backbone!r}")
        if head_seed is None:
            return cls(trunk, **kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(head_seed)
            return cls(trunk, **kwargs)

    @classmethod
    def from_so3lr_dir(
        cls,
        so3lr_dir: str | Path,
        groups: Sequence[str] = (),
        *,
        trunk_dtype: torch.dtype = torch.float32,
        freeze_trunk: bool = False,
        **kwargs,
    ) -> "FF4FullEnergy":
        trunk = SO3LRTrunk.from_so3lr_dir(
            so3lr_dir, dtype=trunk_dtype, freeze=freeze_trunk
        )
        return cls(
            trunk,
            groups,
            trunk_dtype=trunk_dtype,
            freeze_trunk=freeze_trunk,
            **kwargs,
        )

    @classmethod
    def from_preset(
        cls,
        preset: str = "so3lr-tauri-m-2606",
        groups: Sequence[str] = (),
        *,
        trunk_dtype: torch.dtype = torch.float32,
        freeze_trunk: bool = False,
        **kwargs,
    ) -> "FF4FullEnergy":
        trunk = SO3LRTrunk.from_preset(preset).to(trunk_dtype)
        if freeze_trunk:
            trunk.requires_grad_(False)
        return cls(
            trunk,
            groups,
            trunk_dtype=trunk_dtype,
            freeze_trunk=freeze_trunk,
            **kwargs,
        )

    def load_ff3_physics_state_dict(self, state: dict) -> dict[str, list[str]]:
        """Warm-start matching FF-3 adapter & property head weights from a
        trained ``FF2Model`` state dict (ignoring ``so3lr_trunk`` and charge-flow
        keys not present in FF4-full)."""
        own = self.state_dict()
        mapped = {}
        for k, v in state.items():
            kk = k.removeprefix("model.")
            if kk.startswith("trunk."):
                dst = "adapter." + kk[len("trunk."):]
            else:
                dst = kk
            if dst in own and own[dst].shape == v.shape:
                mapped[dst] = v.to(dtype=own[dst].dtype)
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        return {"loaded": sorted(mapped), "missing": missing, "unexpected": unexpected}

    # -- helpers ---------------------------------------------------------------
    def _msg_weights_vec(self, dtype: torch.dtype) -> Tensor:
        if self.msg_gate_mode == "p12_only":
            return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype, device=self.w_msg_logits.device)
        w3 = torch.sigmoid(self.w_msg_logits.to(dtype))
        if self.msg_gate_mode == "learned_23":
            one = w3.new_ones(1)
            zero = w3.new_zeros(1)
            return torch.cat([one, w3[1:3], zero], dim=0)
        return torch.cat([w3, w3.new_zeros(1)], dim=0)

    def _screen_weights_vec(
        self, logits: Tensor, dtype: torch.dtype, *, kind: str = "general"
    ) -> Tensor:
        w3 = torch.sigmoid(logits.to(dtype))
        if self.screen_mode == "monotonic":
            one = w3.new_ones(1)
            if kind == "pol_field":
                zero2 = w3.new_zeros(2)
                return torch.cat([zero2, w3[2:3], one], dim=0)
            s14 = w3[2]
            s13 = s14 * w3[1]
            s12 = s13 * w3[0]
            return torch.stack([s12, s13, s14, one[0]], dim=0)
        return torch.cat([w3, w3.new_ones(1)], dim=0)

    def screening_summary(self) -> dict[str, list[float]]:
        """Readable dict of current learned class weights (1-2, 1-3, 1-4, inter)."""
        with torch.no_grad():
            out = {
                "msg": [round(float(x), 4) for x in self._msg_weights_vec(torch.float64).tolist()],
                "exch": [round(float(x), 4) for x in self._screen_weights_vec(self.screen_exch_logits, torch.float64, kind="exch").tolist()],
                "ct": [round(float(x), 4) for x in self._screen_weights_vec(self.screen_ct_logits, torch.float64, kind="ct").tolist()],
                "pol_field": [round(float(x), 4) for x in self._screen_weights_vec(self.screen_pol_logits, torch.float64, kind="pol_field").tolist()],
            }
            if self.elst_screen == "topo":
                out["elst"] = [round(float(x), 4) for x in self._screen_weights_vec(self.screen_elst_logits, torch.float64, kind="elst").tolist()]
            return out

    def gammas(self) -> tuple[Tensor, Tensor]:
        g = 0.5 + F.softplus(
            self.gamma_raw
            + torch.tensor(
                [_softplus_inv(0.5), _softplus_inv(1.35)],
                dtype=self.gamma_raw.dtype,
                device=self.gamma_raw.device,
            )
        )
        return g[:, 0], g[:, 1]

    def dispersion_globals(self) -> dict[str, Tensor]:
        sp = F.softplus(self.disp_raw)
        return {"a1": sp[0], "a2": 0.5 + sp[1], "s8": sp[2]}

    def pol_field_scale(self) -> Tensor | float:
        if self.a_pol_field_raw is not None:
            a = (
                A_POL_FIELD_MIN
                + (A_POL_FIELD_MAX - A_POL_FIELD_MIN)
                * torch.sigmoid(self.a_pol_field_raw)
            ).to(self.physics_dtype)
            return (a / physics.A_POL) ** (1.0 / 3.0)
        return (self.a_pol_field_init / physics.A_POL) ** (1.0 / 3.0)

    def _alpha_eta(
        self,
        z: Tensor,
        f_sub: Tensor,
        f_val: Tensor,
        d_alpha: Tensor,
        d_eta: Tensor,
    ) -> tuple[Tensor, Tensor]:
        pd = self.physics_dtype
        g_sub, g_val = self.gammas()
        alpha_iso = (
            self.alpha_core[z].to(pd)
            + self.d_alpha_sub[z].to(pd) * psi(f_sub, g_sub[z].to(pd))
            + self.d_alpha_val[z].to(pd) * psi(f_val, g_val[z].to(pd))
        ) * torch.exp(d_alpha)
        ft = torch.tanh(f_val / 2.0) / math.tanh(0.5)
        e_cat, e_free = self.eta_cat[z].to(pd), self.eta_free[z].to(pd)
        return alpha_iso, e_cat * (e_free / e_cat) ** ft * torch.exp(d_eta)

    def _properties(
        self,
        z: Tensor,
        h: Tensor,
        u: Tensor,
        Q_ten: Tensor,
        q: Tensor,
        cn: Tensor,
        prop_head: Callable[[Tensor], Tensor] | None = None,
    ) -> dict[str, Tensor]:
        pd = self.physics_dtype
        zact = self.z_act[z].to(pd)
        # Exact identity z - n_core - n_act == q required by Slater elst cusp
        n_act = zact - q.to(pd)
        # Smooth positive filling for Aufbau polarizability & damping factor
        n_act_pos = phi_tau(n_act, tau=1e-3)
        zs, zv = self.z_sub[z].to(pd), self.z_val[z].to(pd)
        n_val = torch.where(zs > 0, phi_tau(n_act_pos - zs) - phi_tau(-zs), n_act_pos)
        n_sub = n_act_pos - n_val
        f_sub, f_val = n_sub / zs.clamp_min(1.0), n_val / zv
        n_tot = phi_tau(self.n_core[z].to(pd) + n_act, tau=1e-3)
        g_el = n_tot**2 / (n_tot**2 + EPS_EL**2)

        feats = torch.cat(
            [h, torch.stack([q.to(pd), n_sub, n_val, cn], 1).to(h.dtype)], 1
        )
        raw = (self.prop_head if prop_head is None else prop_head)(feats).to(pd)
        sb = self.scalar_bound.to(pd)
        delta = dict(zip(SCALAR_HEADS, (sb * torch.tanh(raw / sb)).unbind(1)))
        gz = dict(zip(GUESS_NAMES, self.guess(z).to(pd).unbind(1)))
        vec = self.vec_readout(u).to(pd)
        ten = self.ten_readout(Q_ten).to(pd)
        mu = g_el[:, None] * vec[:, :, 0]
        th = g_el[:, None, None] * ten[..., 0]
        vecs = vec_norm_cap(vec[:, :, 1:], self.vector_bound.to(pd), (1,))
        tens = vec_norm_cap(ten[..., 1:], self.tensor_bound.to(pd), (1, 2))
        alpha_iso, eta = self._alpha_eta(
            z, f_sub, f_val, delta["alpha"], delta["eta"]
        )
        sqrt_alpha = (g_el * torch.sqrt(alpha_iso + EPS_ALPHA))[:, None, None]
        if self.alpha_anisotropy:
            sqrt_alpha = sqrt_alpha * physics.expm_sym(0.5 * tens[..., -1])
        else:
            sqrt_alpha = sqrt_alpha * torch.eye(3, dtype=pd, device=z.device)

        def amp(name: str) -> Tensor:
            return torch.exp(
                getattr(self, f"log_{name}0")[z].to(pd) + gz[name] + delta[name]
            )

        beta = amp("beta")
        raw_def = self.beta_def_head(feats).to(pd)[:, 0]
        d_def = BETA_DEF_BOUND * torch.tanh(raw_def / BETA_DEF_BOUND)
        beta_def = beta * torch.exp(self.beta_def_guess(z).to(pd)[:, 0] + d_def)
        if self.sr_shell:
            cap = torch.tensor(SR_SHELL_CAP, dtype=pd, device=raw.device)
            d_sr = g_el[:, None] * vec_norm_cap(
                self.sr_vec_readout(u).to(pd), cap, (1,)
            )[..., 0]
            Q_sr = g_el[:, None, None] * vec_norm_cap(
                self.sr_ten_readout(Q_ten).to(pd), cap, (1, 2)
            )[..., 0]
        else:
            d_sr, Q_sr = torch.zeros_like(mu), torch.zeros_like(th)

        return {
            "q": q.to(pd),
            "n_act": n_act,
            "cn": cn,
            "mu": mu,
            "th": th,
            "g_el": g_el,
            "alpha_iso": alpha_iso,
            "sqrt_alpha": sqrt_alpha,
            "beta_pol": physics.beta_pol(alpha_iso),
            "eta": eta,
            "beta": beta,
            "A": g_el * amp("A"),
            "B": amp("B"),
            "D": g_el * amp("D"),
            "C": amp("C"),
            "eta_B": 0.8 + 0.2 * torch.sigmoid(delta["eta_B"]),
            "vecs": vecs,
            "tens": tens,
            "beta_def": beta_def,
            "d_sr": d_sr,
            "Q_sr": Q_sr,
            "shell_M": torch.stack([mu + d_sr, -d_sr], 1),
            "shell_T": torch.stack([th + Q_sr, -Q_sr], 1),
            "shell_b": torch.stack([beta_def, beta], 1),
        }

    def _side(self, idx: Tensor, zf: Tensor, at: dict[str, Tensor]) -> dict[str, Tensor]:
        z, pd = zf.long()[idx], zf.dtype
        return {
            "z": zf[idx],
            "nc": self.n_core[z].to(pd),
            "bc": self.beta_core[z].to(pd),
            "n": at["n_act"][idx].to(pd),
            "b": at["beta"][idx],
            "q": at["q"][idx].to(pd),
            "M": at["shell_M"][idx],
            "T": at["shell_T"][idx],
            "bs": at["shell_b"][idx],
        }

    @staticmethod
    def _beta_min(side: dict[str, Tensor]) -> Tensor:
        return torch.minimum(
            torch.minimum(side["b"], side["bc"]), side["bs"].min(-1).values
        )

    def _apply_screen(
        self,
        near_idx: Tensor,
        fsw_near: Tensor,
        p_near: Tensor,
        logits: Tensor,
        n_pairs: int,
        dtype: torch.dtype,
        *,
        kind: str = "general",
    ) -> Tensor:
        if not torch.compiler.is_compiling() and near_idx.numel() == 0:
            return torch.ones(n_pairs, dtype=dtype, device=logits.device)
        w = self._screen_weights_vec(logits, dtype, kind=kind)
        s_near = 1.0 + fsw_near * ((p_near.to(dtype) * w[None, :]).sum(-1) - 1.0)
        return torch.ones(n_pairs, dtype=dtype, device=logits.device).index_put(
            (near_idx,), s_near
        )

    def _block_geometry(
        self, xyz: Tensor, probs: Tensor, i: Tensor, j: Tensor, near: Tensor
    ) -> tuple[Tensor, ...]:
        """Shared pair geometry and learned screening for the force trainer."""
        r, unit = K.safe_unit(xyz[j] - xyz[i])
        ang = r * BOHR2ANG
        switch = smooth_switch(ang[near], self.r_on_topo, self.r_cut_topo)

        def screen(logits, kind):
            return self._apply_screen(
                near, switch, probs, logits, i.shape[0], r.dtype, kind=kind
            )

        elst = (
            screen(self.screen_elst_logits, "elst")
            if self.elst_screen == "topo"
            else torch.ones_like(r)
        )
        return (
            r, unit, ang, elst,
            screen(self.screen_exch_logits, "exch"),
            screen(self.screen_ct_logits, "ct"),
            screen(self.screen_pol_logits, "pol_field"),
        )

    @staticmethod
    def _ensure_slots(batch: dict, n_struct: int) -> tuple[Tensor, Tensor]:
        if "slots" in batch and "atom_local" in batch:
            return batch["atom_local"], batch["slots"]
        adim = batch["atom_dimer"]
        counts = torch.bincount(adim, minlength=n_struct)
        offsets = torch.cumsum(counts, 0) - counts
        local = torch.arange(adim.shape[0], device=adim.device, dtype=torch.long) - offsets[adim]
        m_max = int(counts.max().item()) if counts.numel() > 0 else 0
        slots = torch.zeros((n_struct, max(m_max, 1)), dtype=torch.bool, device=adim.device)
        if adim.numel() > 0:
            slots[adim, local] = True
        return local, slots

    # -- modular compute blocks (shared by eager and CompiledFF4) --------------
    def _block_bond_topo(
        self,
        z: Tensor,
        R_td: Tensor,
        i_n: Tensor,
        j_n: Tensor,
        pdim_n: Tensor,
        atom_local: Tensor,
        slots: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        assert self.bond_topo is not None
        return self.bond_topo(z, R_td, i_n, j_n, pdim_n, atom_local, slots)

    def _block_trunk(
        self,
        z: Tensor,
        R_td: Tensor,
        edges: Tensor,
        mon: Tensor,
        q_trunk: Tensor,
        num_unpaired: Tensor | None,
    ) -> tuple[Tensor, ...]:
        return self.so3lr_trunk(
            z, R_td, edges, mon, q_trunk, num_unpaired,
            use_charge_embed=self.use_charge_embed,
            local_q=self._local_q,
            compute_q=self._use_q_so3lr,
        )

    def _block_trunk_undir(
        self,
        z: Tensor,
        R_td: Tensor,
        i_u: Tensor,
        j_u: Tensor,
        mon: Tensor,
        q_trunk: Tensor,
        num_unpaired: Tensor | None,
    ) -> tuple[Tensor, ...]:
        return self.so3lr_trunk.forward_undirected(
            z, R_td, i_u, j_u, mon, q_trunk, num_unpaired,
            use_charge_embed=self.use_charge_embed,
            local_q=self._local_q,
            compute_q=self._use_q_so3lr,
        )

    def _block_trunk_undir_gated(
        self,
        z: Tensor,
        R_td: Tensor,
        i_u: Tensor,
        j_u: Tensor,
        mon: Tensor,
        q_trunk: Tensor,
        num_unpaired: Tensor | None,
        edge_gate: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self.so3lr_trunk.forward_undirected(
            z, R_td, i_u, j_u, mon, q_trunk, num_unpaired,
            use_charge_embed=self.use_charge_embed,
            local_q=self._local_q,
            compute_q=self._use_q_so3lr,
            edge_gate=edge_gate,
        )

    def _block_trunk_undir_from_x0(
        self,
        z: Tensor,
        R_td: Tensor,
        i_u: Tensor,
        j_u: Tensor,
        mon: Tensor,
        q_trunk: Tensor,
        x0: Tensor,
    ) -> tuple[Tensor, ...]:
        return self.so3lr_trunk.forward_undirected(
            z, R_td, i_u, j_u, mon, q_trunk, None,
            x0=x0,
            use_charge_embed=self.use_charge_embed,
            local_q=self._local_q,
            compute_q=self._use_q_so3lr,
        )

    def _block_trunk_undir_from_x0_gated(
        self,
        z: Tensor,
        R_td: Tensor,
        i_u: Tensor,
        j_u: Tensor,
        mon: Tensor,
        q_trunk: Tensor,
        x0: Tensor,
        edge_gate: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self.so3lr_trunk.forward_undirected(
            z, R_td, i_u, j_u, mon, q_trunk, None,
            x0=x0,
            use_charge_embed=self.use_charge_embed,
            local_q=self._local_q,
            compute_q=self._use_q_so3lr,
            edge_gate=edge_gate,
        )

    def _block_adapter_props_from_topo(
        self,
        z: Tensor,
        R_td: Tensor,
        x: Tensor,
        ev: Tensor,
        q_so3lr: Tensor,
        topo_probs_near: Tensor,
        mon: Tensor,
        q_mon: Tensor,
        i_n: Tensor,
        j_n: Tensor,
        prop_head: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[Tensor, ...]:
        td, pd = self.trunk_dtype, self.physics_dtype
        U_ev, T_ev = ev_cartesian(ev, self.so3lr_trunk.degrees)
        w_msg_vec = self._msg_weights_vec(td)
        d_u = R_td[j_n] - R_td[i_n]
        r2_u = (d_u * d_u).sum(-1)
        r_u = torch.sqrt(r2_u + 1e-30)
        rt_len_u = torch.sqrt(r2_u + EPS_R**2)
        rt_u = d_u / rt_len_u[:, None]
        fc_u = f_cut(r_u, self.r_cut_topo)
        rbf_u = self.adapter.rbf(rt_len_u)
        ew_u = fc_u * (topo_probs_near * w_msg_vec[None, :]).sum(-1)

        h, u, Q_ten = self.adapter.project(x, ev, U=U_ev, T=T_ev)
        for layer in self.adapter.layers:
            h, u, Q_ten = layer.forward_undirected(
                h, u, Q_ten, i_n, j_n, rt_u, rbf_u, ew_u
            )
        ew_pd = ew_u.to(pd)
        cn = (
            torch.zeros(z.shape[0], dtype=pd, device=z.device)
            .index_add(0, i_n, ew_pd)
            .index_add(0, j_n, ew_pd)
        )
        if self.qeq.prior == "topo_bond_flow":
            g_cov = fc_u * (topo_probs_near[:, 0] ** 2)
            q, chi, eta_qeq = self.qeq(
                z, h, mon, q_mon, q_prior=q_so3lr,
                edge_i=i_n, edge_j=j_n, edge_rbf=rbf_u, edge_gate=g_cov,
            )
        else:
            q, chi, eta_qeq = self.qeq(z, h, mon, q_mon, q_prior=q_so3lr)
        at = self._properties(z, h, u, Q_ten, q, cn, prop_head)
        return (
            h,
            q,
            chi,
            eta_qeq,
            *(at[k] for k in _ATOM_PROP_KEYS),
        )

    def _block_topo_adapter_props(
        self,
        z: Tensor,
        R_td: Tensor,
        x: Tensor,
        ev: Tensor,
        q_so3lr: Tensor,
        src: Tensor,
        dst: Tensor,
        mon: Tensor,
        q_mon: Tensor,
        i: Tensor,
        j: Tensor,
        near_idx: Tensor,
        prop_head: Callable[[Tensor], Tensor] | None = None,
        bond: Tensor | None = None,
    ) -> tuple[Tensor, ...]:
        if bond is not None and not self.so3lr_trunk.unified:
            bond = None
        td, pd = self.trunk_dtype, self.physics_dtype
        U_ev, T_ev = ev_cartesian(ev, self.so3lr_trunk.degrees)
        w_msg_vec = self._msg_weights_vec(td)
        i_n, j_n = i[near_idx], j[near_idx]
        d_u = R_td[j_n] - R_td[i_n]
        r2_u = (d_u * d_u).sum(-1)
        r_u = torch.sqrt(r2_u + 1e-30)
        rt_len_u = torch.sqrt(r2_u + EPS_R**2)
        rt_u = d_u / rt_len_u[:, None]
        topo_logits_near, topo_probs_near = self.topo_head(
            x, ev, R_td, i_n, j_n, U=U_ev, T=T_ev, rt_len=rt_len_u, rt=rt_u,
            bond=bond,
        )
        fc_u = f_cut(r_u, self.r_cut_topo)
        rbf_u = self.adapter.rbf(rt_len_u)
        ew_u = fc_u * (topo_probs_near * w_msg_vec[None, :]).sum(-1)

        h, u, Q_ten = self.adapter.project(x, ev, U=U_ev, T=T_ev)
        for layer in self.adapter.layers:
            h, u, Q_ten = layer.forward_undirected(
                h, u, Q_ten, i_n, j_n, rt_u, rbf_u, ew_u
            )
        ew_pd = ew_u.to(pd)
        cn = (
            torch.zeros(z.shape[0], dtype=pd, device=z.device)
            .index_add(0, i_n, ew_pd)
            .index_add(0, j_n, ew_pd)
        )
        if self.qeq.prior == "topo_bond_flow":
            g_cov = fc_u * (topo_probs_near[:, 0] ** 2)
            q, chi, eta_qeq = self.qeq(
                z, h, mon, q_mon, q_prior=q_so3lr,
                edge_i=i_n, edge_j=j_n, edge_rbf=rbf_u, edge_gate=g_cov, bond=bond,
            )
        else:
            q, chi, eta_qeq = self.qeq(z, h, mon, q_mon, q_prior=q_so3lr)
        at = self._properties(z, h, u, Q_ten, q, cn, prop_head)
        return (
            h,
            q,
            chi,
            eta_qeq,
            topo_logits_near,
            topo_probs_near,
            *(at[k] for k in _ATOM_PROP_KEYS),
        )

    def _block_elst(
        self,
        r_b: Tensor,
        rhat: Tensor,
        z: Tensor,
        zf: Tensor,
        i: Tensor,
        j: Tensor,
        s_elst: Tensor | None,
        n_act: Tensor,
        beta: Tensor,
        q: Tensor,
        shell_M: Tensor,
        shell_T: Tensor,
        shell_b: Tensor,
    ) -> Tensor:
        pd = self.physics_dtype
        zi, zj = z[i], z[j]
        si = {
            "z": zf[i], "nc": self.n_core[zi].to(pd), "bc": self.beta_core[zi].to(pd),
            "n": n_act[i].to(pd), "b": beta[i], "q": q[i].to(pd),
            "M": shell_M[i], "T": shell_T[i], "bs": shell_b[i],
        }
        sj = {
            "z": zf[j], "nc": self.n_core[zj].to(pd), "bc": self.beta_core[zj].to(pd),
            "n": n_act[j].to(pd), "b": beta[j], "q": q[j].to(pd),
            "M": shell_M[j], "T": shell_T[j], "bs": shell_b[j],
        }
        elst_fn = physics.elst_pairs if self.sr_shell else physics.elst_pairs_single
        if torch.compiler.is_compiling():
            elst_p = elst_fn(r_b, rhat, si, sj, mode=self.kernel_mode)
        else:
            elst_p = physics.by_range(
                elst_fn,
                r_b * torch.minimum(self._beta_min(si), self._beta_min(sj)),
                self.point_x,
                self.kernel_mode,
                r_b, rhat, si, sj,
            )
        if s_elst is not None:
            elst_p = elst_p * s_elst
        return elst_p

    def _block_elst_point(
        self,
        r_b: Tensor,
        rhat: Tensor,
        i: Tensor,
        j: Tensor,
        q: Tensor,
        mu: Tensor,
        th: Tensor,
    ) -> Tensor:
        return physics.elst_point_pairs_single(
            r_b, rhat, q[i], q[j], mu[i], mu[j], th[i], th[j]
        )

    def _block_sr(
        self,
        r_b: Tensor,
        rhat: Tensor,
        r_ang: Tensor,
        z: Tensor,
        zf: Tensor,
        i: Tensor,
        j: Tensor,
        s_exch: Tensor,
        s_ct: Tensor,
        A: Tensor,
        B: Tensor,
        D: Tensor,
        C: Tensor,
        eta_B: Tensor,
        vecs: Tensor,
        tens: Tensor,
        alpha_iso: Tensor,
        eta: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        pd = self.physics_dtype
        n_pairs = i.shape[0]
        if self.use_exch or self.use_ct:
            vi, vj, ti, tj = vecs[i], vecs[j], tens[i], tens[j]
            rq = rhat[:, :, None, None] * rhat[:, None, :, None]
            quad_i = (ti[..., :5] * rq).sum((1, 2))
            quad_j = (tj[..., :5] * rq).sum((1, 2))
            lin_i = (vi * rhat[:, :, None]).sum(1)
            lin_j = (vj * rhat[:, :, None]).sum(1)
            xi_i, xi_j = lin_i + quad_i, quad_j - lin_j
            pre_i, b_i, d_i, c_i = xi_i[:, 0], xi_i[:, 1], xi_i[:, 3], xi_i[:, 4]
            pre_j, b_j, d_j, c_j = xi_j[:, 0], xi_j[:, 1], xi_j[:, 3], xi_j[:, 4]
            B_ij = B[i] * torch.exp(b_i)
            B_ji = B[j] * torch.exp(b_j)
            if self.transverse_decay:
                # Symmetric bounded modulation of the shared exchange/CT range.
                twist = physics.transverse_invariants(
                    rhat, vi[:, :, 1], ti[..., 1], vj[:, :, 1], tj[..., 1]
                )
                db = (twist.tanh() * self.kappa_ex_raw.tanh().to(pd)).sum(-1)
                scale = torch.exp(0.1 * db.tanh())
                B_ij, B_ji = B_ij * scale, B_ji * scale
            if self.transverse_invariants:
                omega = physics.transverse_invariants(
                    rhat, vi[:, :, 2], ti[..., 2], vj[:, :, 2], tj[..., 2]
                )
            else:
                omega = r_b.new_zeros((n_pairs, 4))
            exch_raw = physics.exchange_pairs(
                r_b, rhat, A[i], A[j], B_ij, B_ji,
                pre_i, pre_j, omega, torch.tanh(self.kappa_ex_raw).to(pd), None,
            )
            exch_p = exch_raw * s_exch if self.use_exch else r_b.new_zeros(n_pairs)
            if self.use_ct:
                w_ct = torch.exp(
                    (omega * torch.tanh(self.kappa_ct_raw).to(pd)).sum(-1)
                )
                gamma_sum = (
                    D[i] * torch.exp(d_i) * C[j] * torch.exp(c_j)
                    + D[j] * torch.exp(d_j) * C[i] * torch.exp(c_i)
                ) * w_ct
                ct_raw = physics.charge_transfer_pairs(
                    r_b, exch_raw, zf[i], zf[j], gamma_sum,
                    eta_B[i] * B_ij, eta_B[j] * B_ji,
                    eps_ct=1e-30 if pd == torch.float64 else 1e-15,
                    s_cut=None,
                )
                ct_p = ct_raw * s_ct
            else:
                ct_p = r_b.new_zeros(n_pairs)
        else:
            exch_p = r_b.new_zeros(n_pairs)
            ct_p = r_b.new_zeros(n_pairs)

        if self.use_disp:
            dg = self.dispersion_globals()
            disp_p, _ = physics.dispersion_pairs(
                r_b, alpha_iso[i], alpha_iso[j],
                eta[i], eta[j],
                self.r42[z[i]].to(pd), self.r42[z[j]].to(pd),
                self.alpha_free[z[i]].to(pd), self.alpha_free[z[j]].to(pd),
                dg["a1"].to(pd), dg["a2"].to(pd), dg["s8"].to(pd), s_cut=None,
            )
        else:
            disp_p = r_b.new_zeros(n_pairs)

        nlh_p_kcal = (
            zbl_switched_pairs(r_ang, z[i], z[j], r_cut=self.nlh_r_cut)
            if self.use_nlh
            else r_b.new_zeros(n_pairs)
        )
        return exch_p, ct_p, disp_p, nlh_p_kcal

    def _block_pol_field(
        self,
        r_b: Tensor,
        rhat: Tensor,
        z: Tensor,
        zf: Tensor,
        i: Tensor,
        j: Tensor,
        g_pol: Tensor,
        beta_pol: Tensor,
        n_act: Tensor,
        beta: Tensor,
        q: Tensor,
        mu: Tensor,
        th: Tensor,
        shell_M: Tensor,
        shell_T: Tensor,
        shell_b: Tensor,
    ) -> Tensor:
        pd = self.physics_dtype
        n_pairs = i.shape[0]
        if self.pol_field == "net_multipole":
            c_dir = self.pol_field_scale()
            bp_f = beta_pol * c_dir
            bp_i, bp_j = bp_f[i], bp_f[j]
            if torch.compiler.is_compiling():
                f_pair = physics.permanent_field_net_pair(
                    r_b, rhat, bp_i, bp_j,
                    q[i], mu[i], th[i],
                    q[j], mu[j], th[j],
                    mode=self.kernel_mode,
                )
            else:
                f_pair = physics.by_range(
                    physics.permanent_field_net_pair,
                    r_b * torch.minimum(bp_i, bp_j),
                    self.point_x,
                    self.kernel_mode,
                    r_b, rhat, bp_i, bp_j,
                    q[i], mu[i], th[i],
                    q[j], mu[j], th[j],
                )
        else:
            probe, source = torch.cat([i, j]), torch.cat([j, i])
            r2, rh2 = torch.cat([r_b, r_b]), torch.cat([-rhat, rhat])
            zs = z[source]
            src_s = {
                "z": zf[source], "nc": self.n_core[zs].to(pd),
                "bc": self.beta_core[zs].to(pd), "n": n_act[source].to(pd),
                "b": beta[source], "q": q[source].to(pd),
                "M": shell_M[source], "T": shell_T[source], "bs": shell_b[source],
            }
            bp = beta_pol[probe]
            if torch.compiler.is_compiling():
                f2 = physics.permanent_field(
                    r2, rh2, bp, src_s, mode=self.kernel_mode,
                )
            else:
                f2 = physics.by_range(
                    physics.permanent_field,
                    r2 * torch.minimum(bp, self._beta_min(src_s)),
                    self.point_x,
                    self.kernel_mode,
                    r2, rh2, bp, src_s,
                )
            f_pair = torch.stack([f2[:n_pairs], f2[n_pairs:]], dim=1)
        return f_pair * g_pol[:, None, None]

    def _block_pol_field_point(
        self,
        r_b: Tensor,
        rhat: Tensor,
        i: Tensor,
        j: Tensor,
        q: Tensor,
        mu: Tensor,
        th: Tensor,
    ) -> Tensor:
        return physics.permanent_field_net_pair_point(
            r_b, rhat, q[i], mu[i], th[i], q[j], mu[j], th[j]
        )

    def _point_split_threshold(self) -> float | None:
        if self.kernel_mode in ("table", "table2d"):
            return min(float(self.point_x), K.X_TAB) if self.point_x is not None else K.X_TAB
        if self.point_x is not None:
            return float(self.point_x)
        return None

    def _block_pol_solve(
        self,
        R_b: Tensor,
        sqrt_alpha: Tensor,
        beta_pol: Tensor,
        field: Tensor,
        pol_k: Tensor,
        pol_l: Tensor,
        pol_dimer: Tensor,
        pol_lk: Tensor,
        pol_ll: Tensor,
        atom_local: Tensor,
        atom_dimer: Tensor,
        slots: Tensor,
        dipole_ift: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        layout = {
            "pol_k": pol_k, "pol_l": pol_l, "pol_dimer": pol_dimer,
            "pol_lk": pol_lk, "pol_ll": pol_ll,
            "atom_local": atom_local, "atom_dimer": atom_dimer, "slots": slots,
        }
        e_pol_h, p_ind, pol_det = physics.polarization(
            R_b, sqrt_alpha, beta_pol, field, layout,
            use_cholesky=True,
            point_x=None if torch.compiler.is_compiling() else self.point_x,
            mode=self.kernel_mode,
            check_spd=False, dipole_ift=dipole_ift,
            exact_2nd_order=False, return_details=True,
        )
        return e_pol_h, p_ind, pol_det["p_dipole"]

    # -- forward passes --------------------------------------------------------
    def forward_physics(
        self,
        batch: dict,
        *,
        compute_dipole_grad: bool = False,
        exact_2nd_order: bool | None = None,
        _blocks: dict | None = None,
        _prop_head: Callable[[Tensor], Tensor] | None = None,
    ) -> dict:
        """Monomer-agnostic continuous physics forward pass.

        Computes unfrozen SO3LR-T-M features, edge topology probabilities,
        topology-gated FF1Layer physics states, global QEq charges, screened
        all-pairs FF-3 kernels (plus optional ZBL/NLH), variational Gordon1
        polarization, and total molecular dipoles (e*Angstrom).

        ``exact_2nd_order`` controls whether polarization uses the exact IFT
        2nd-order surrogate for mixed force-loss gradients ``d(-dU/dR)/dtheta``.
        When ``None`` (default), it is enabled automatically whenever
        ``R.requires_grad and torch.is_grad_enabled()``; pass ``False`` for
        1st-order-only forces (validation, MD) to skip the extra IFT solve and
        enable compiled 1st-order execution.
        """
        # Wave I's SAPT projection is explicit per call, never swapped into
        # the TE model or passed to compiled blocks bound to the TE head.
        if _prop_head is not None and _blocks is not None:
            raise ValueError("custom property readout requires its own physics graph")
        head_args = () if _prop_head is None else (_prop_head,)
        td, pd = self.trunk_dtype, self.physics_dtype
        z = batch["z"].long()
        R = batch["R"]
        edges = batch["edges"]
        mon = batch["monomer"]
        q_mon = batch["monomer_charge"]
        adim = batch["atom_dimer"]
        n_struct = (
            batch["n_dimer"].shape[0] if "n_dimer" in batch else int(batch["n"])
        )
        N = z.shape[0]
        i, j = batch["ai"], batch["aj"]
        pdim = batch["pair_dimer"]
        n_pairs = i.shape[0]

        need_2nd = (
            bool(R.requires_grad and torch.is_grad_enabled())
            if exact_2nd_order is None
            else bool(exact_2nd_order)
        )
        fast_near = (
            "pair_near_idx" in batch
            and abs(float(batch.get("edges_r_cut", -1.0)) - self.r_cut_topo) < 1e-9
        )
        if self.double_helix and not fast_near:
            # Rebuild only the selector for legacy batches. The bond stream must
            # be aligned with the physics pairs, never a separate directed list.
            near = (R[j] - R[i]).square().sum(-1) < self.r_cut_topo**2
            batch = {**batch, "pair_near_idx": torch.nonzero(near, as_tuple=True)[0]}
            fast_near = True
        use_compiled = (
            _blocks is not None
            and not need_2nd
            and fast_near
            and n_struct >= 2
            and N >= 2
            and edges.shape[1] >= 2
            and n_pairs >= 2
        )

        R_td = R.to(td)
        num_unpaired = batch.get("num_unpaired_electrons")
        electronic = {}
        if self.ff7:
            if not fast_near:
                raise ValueError("FF7 requires matching pair_near_idx")
            if num_unpaired is None or num_unpaired.shape != q_mon.shape:
                raise ValueError("FF7 requires num_unpaired_electrons (M−1) per unit")
        if self.use_charge_embed:
            q_trunk = q_mon
        else:
            # Compute spin parity from the true formal charge before zeroing
            # q_trunk so closed-shell ions (e.g. Na+, Cl-) remain singlets.
            if num_unpaired is None:
                z_sum = mon.new_zeros(q_mon.shape, dtype=torch.long).index_add(
                    0, mon, z
                )
                num_unpaired = (z_sum - q_mon.round().long()) & 1
            q_trunk = torch.zeros_like(q_mon)

        src, dst = edges
        if self.topo_mode == "bond_graph":
            if fast_near:
                near_idx = batch["pair_near_idx"]
            elif n_pairs > 0:
                r_all = (R_td[j] - R_td[i]).norm(dim=-1)
                near_idx = torch.nonzero(r_all < self.r_cut_topo, as_tuple=True)[0]
            else:
                near_idx = torch.empty((0,), dtype=torch.long, device=z.device)
            i_n, j_n, pdim_n = i[near_idx], j[near_idx], pdim[near_idx]
            atom_local, slots = self._ensure_slots(batch, n_struct)
            can_comp_near = use_compiled and near_idx.shape[0] >= 2 and slots.shape[0] >= 2 and slots.shape[1] >= 2
            bt_fn = _blocks["bond_topo"] if (can_comp_near and "bond_topo" in _blocks) else self._block_bond_topo
            topo_logits_near, topo_probs_near, g_trunk_near = bt_fn(
                z, R_td, i_n, j_n, pdim_n, atom_local, slots
            )
            if self.covalent_trunk_gate:
                if can_comp_near and "trunk_undir_gated" in _blocks:
                    x, ev, q_so3lr = _blocks["trunk_undir_gated"](
                        z, R_td, i_n, j_n, mon, q_trunk, num_unpaired, g_trunk_near
                    )
                else:
                    x, ev, q_so3lr = self._block_trunk_undir_gated(
                        z, R_td, i_n, j_n, mon, q_trunk, num_unpaired, g_trunk_near
                    )
            else:
                if can_comp_near and "trunk_undir" in _blocks:
                    x, ev, q_so3lr = _blocks["trunk_undir"](
                        z, R_td, i_n, j_n, mon, q_trunk, num_unpaired
                    )
                else:
                    x, ev, q_so3lr = self._block_trunk_undir(
                        z, R_td, i_n, j_n, mon, q_trunk, num_unpaired
                    )
            ap_fn = (
                _blocks["adapter_props"]
                if (can_comp_near and "adapter_props" in _blocks)
                else self._block_adapter_props_from_topo
            )
            ap_out = ap_fn(
                z, R_td, x, ev, q_so3lr, topo_probs_near, mon, q_mon, i_n, j_n, *head_args
            )
            h, q, chi, eta_qeq = ap_out[:4]
            at = dict(zip(_ATOM_PROP_KEYS, ap_out[4:]))
        elif fast_near:
            near_idx = batch["pair_near_idx"]
            i_n, j_n = i[near_idx], j[near_idx]
            if self.ff7:
                trunk = _blocks["ff7"] if use_compiled else self.so3lr_trunk
                x, ev, electronic = trunk(
                    z, R_td, i_n, j_n, mon, q_mon, num_unpaired, i, j
                )
                trunk_out = x, ev, x.new_zeros(z.shape)
            elif use_compiled and near_idx.shape[0] >= 2 and "trunk_undir" in _blocks:
                trunk_out = _blocks["trunk_undir"](
                    z, R_td, i_n, j_n, mon, q_trunk, num_unpaired
                )
            elif not use_compiled or self.double_helix:
                trunk_out = self._block_trunk_undir(
                    z, R_td, i_n, j_n, mon, q_trunk, num_unpaired
                )
            else:
                edges_in = edges.t().contiguous().t()
                trunk_out = _blocks["trunk"](
                    z, R_td, edges_in, mon, q_trunk, num_unpaired
                )
            x, ev, q_so3lr, *bonds = trunk_out
            # Fast deduplicated path: edges == [ai[near], aj[near]] + [aj[near], ai[near]].
            # Evaluate edge geometry, RBF, cutoff, and symmetric TopologyHead ONCE on
            # undirected near pairs (1/3 FLOPs, zero host-sync torch.nonzero).
            tap_fn = (
                _blocks["topo_adapter"]
                if use_compiled
                else self._block_topo_adapter_props
            )
            tap_out = tap_fn(
                z, R_td, x, ev, q_so3lr, src, dst, mon, q_mon, i, j, near_idx,
                _prop_head, *bonds,
            )
            h, q, chi, eta_qeq, topo_logits_near, topo_probs_near = tap_out[:6]
            at = dict(zip(_ATOM_PROP_KEYS, tap_out[6:]))
        else:
            edges_in = edges.t().contiguous().t() if use_compiled else edges
            trunk_fn = _blocks["trunk"] if use_compiled else self._block_trunk
            x, ev, q_so3lr = trunk_fn(z, R_td, edges_in, mon, q_trunk, num_unpaired)
            U_ev, T_ev = ev_cartesian(ev, self.so3lr_trunk.degrees)
            w_msg_vec = self._msg_weights_vec(td)
            near_idx = None
            topo_logits_near = None
            topo_probs_near = None
            r_e, rt_len_e, rt_e = self.adapter.edge_geometry(R_td, edges)
            fc_e = f_cut(r_e, self.r_cut_topo)
            rbf_e = self.adapter.rbf(rt_len_e)
            e_near = torch.nonzero(r_e < self.r_cut_topo, as_tuple=True)[0]
            if e_near.numel() > 0:
                _, p_e_near = self.topo_head(
                    x, ev, R_td, src[e_near], dst[e_near], U=U_ev, T=T_ev
                )
                w_e_near = (p_e_near * w_msg_vec[None, :]).sum(-1)
                w_e = fc_e.new_zeros(fc_e.shape).index_put((e_near,), w_e_near)
            else:
                w_e = fc_e.new_zeros(fc_e.shape)
            edge_weight = fc_e * w_e
            h, u, Q_ten = self.adapter.project(x, ev, U=U_ev, T=T_ev)
            for layer in self.adapter.layers:
                h, u, Q_ten = layer(h, u, Q_ten, src, dst, rt_e, rbf_e, edge_weight)
            cn = torch.zeros(N, dtype=pd, device=z.device).index_add(
                0, src, edge_weight.to(pd)
            )
            if self.qeq.prior == "topo_bond_flow":
                if e_near.numel() > 0:
                    keep_u = src[e_near] < dst[e_near]
                    e_u = e_near[keep_u]
                    g_cov_u = fc_e[e_u] * (p_e_near[keep_u, 0] ** 2)
                    q, chi, eta_qeq = self.qeq(
                        z, h, mon, q_mon, q_prior=q_so3lr,
                        edge_i=src[e_u], edge_j=dst[e_u],
                        edge_rbf=rbf_e[e_u], edge_gate=g_cov_u,
                    )
                else:
                    q, chi, eta_qeq = self.qeq(z, h, mon, q_mon, q_prior=q_so3lr)
            else:
                q, chi, eta_qeq = self.qeq(z, h, mon, q_mon, q_prior=q_so3lr)
            at = self._properties(z, h, u, Q_ten, q, cn, _prop_head)

        # All-pairs float64 physics with smooth topology screening
        R_b = R.to(pd) * ANG2BOHR
        zf = z.to(pd)

        if n_pairs > 0:
            r_b, rhat = K.safe_unit(R_b[j] - R_b[i])
            r_ang = r_b * BOHR2ANG
            if not fast_near and self.topo_mode != "bond_graph":
                near_idx = torch.nonzero(r_ang < self.r_cut_topo, as_tuple=True)[0]
                topo_logits_near, topo_probs_near = self.topo_head(
                    x, ev, R_td, i[near_idx], j[near_idx], U=U_ev, T=T_ev
                )
            assert near_idx is not None and topo_probs_near is not None and topo_logits_near is not None
            fsw_near = smooth_switch(
                r_ang[near_idx], self.r_on_topo, self.r_cut_topo
            ).to(pd)

            s_elst = (
                self._apply_screen(
                    near_idx, fsw_near, topo_probs_near,
                    self.screen_elst_logits, n_pairs, pd, kind="elst"
                )
                if self.elst_screen == "topo"
                else None
            )
            s_exch = self._apply_screen(
                near_idx, fsw_near, topo_probs_near,
                self.screen_exch_logits, n_pairs, pd, kind="exch"
            )
            s_ct = self._apply_screen(
                near_idx, fsw_near, topo_probs_near,
                self.screen_ct_logits, n_pairs, pd, kind="ct"
            )
            g_pol = self._apply_screen(
                near_idx, fsw_near, topo_probs_near,
                self.screen_pol_logits, n_pairs, pd, kind="pol_field"
            )

            x_split = self._point_split_threshold()

            # Electrostatics (range-split damped vs exact point-multipole for large pair batches)
            if self.use_elst:
                elst_fn = _blocks["elst"] if use_compiled else self._block_elst
                elst_pt_fn = (
                    _blocks["elst_point"]
                    if (use_compiled and "elst_point" in _blocks)
                    else self._block_elst_point
                )
                did_split_elst = False
                if x_split is not None and not self.sr_shell and n_pairs >= 65_536:
                    b_atom_min = torch.minimum(
                        torch.minimum(at["beta"].detach(), at["beta_def"].detach()),
                        self._beta_core_eff[z].to(pd),
                    )
                    far_elst = (
                        r_b.detach() * torch.minimum(b_atom_min[i], b_atom_min[j]) > x_split
                    ) & (r_ang.detach() >= self.r_cut_topo)
                    d_idx = torch.nonzero(~far_elst, as_tuple=True)[0]
                    f_idx = torch.nonzero(far_elst, as_tuple=True)[0]
                    if d_idx.shape[0] >= 2 and f_idx.shape[0] >= 2:
                        s_elst_d = s_elst[d_idx] if s_elst is not None else None
                        el_d = elst_fn(
                            r_b[d_idx], rhat[d_idx], z, zf, i[d_idx], j[d_idx], s_elst_d,
                            at["n_act"], at["beta"], at["q"],
                            at["shell_M"], at["shell_T"], at["shell_b"],
                        )
                        el_f = elst_pt_fn(
                            r_b[f_idx], rhat[f_idx], i[f_idx], j[f_idx],
                            at["q"], at["mu"], at["th"],
                        )
                        elst_p = (
                            r_b.new_zeros(n_pairs)
                            .index_put((d_idx,), el_d)
                            .index_put((f_idx,), el_f)
                        )
                        did_split_elst = True
                    elif d_idx.shape[0] == 0 and f_idx.shape[0] >= 2:
                        elst_p = elst_pt_fn(
                            r_b, rhat, i, j, at["q"], at["mu"], at["th"],
                        )
                        did_split_elst = True
                if not did_split_elst:
                    elst_p = elst_fn(
                        r_b, rhat, z, zf, i, j, s_elst,
                        at["n_act"], at["beta"], at["q"],
                        at["shell_M"], at["shell_T"], at["shell_b"],
                    )
            else:
                elst_p = r_b.new_zeros(n_pairs)

            # Short-range pair physics: exchange, CT, dispersion, optional ZBL/NLH
            if self.use_exch or self.use_ct or self.use_disp or self.use_nlh:
                sr_fn = _blocks["sr"] if use_compiled else self._block_sr
                exch_p, ct_p, disp_p, nlh_p_kcal = sr_fn(
                    r_b, rhat, r_ang, z, zf, i, j, s_exch, s_ct,
                    at["A"], at["B"], at["D"], at["C"], at["eta_B"],
                    at["vecs"], at["tens"], at["alpha_iso"], at["eta"],
                )
            else:
                exch_p = ct_p = disp_p = nlh_p_kcal = r_b.new_zeros(n_pairs)

            # Direct permanent field (screened by g_pol) and variational polarization
            if self.use_pol:
                pf_fn = _blocks["pol_field"] if use_compiled else self._block_pol_field
                f_pair = pf_fn(
                    r_b, rhat, z, zf, i, j, g_pol,
                    at["beta_pol"], at["n_act"], at["beta"],
                    at["q"], at["mu"], at["th"],
                    at["shell_M"], at["shell_T"], at["shell_b"],
                )
                field = (
                    R_b.new_zeros(R_b.shape)
                    .index_add(0, i, f_pair[:, 0])
                    .index_add(0, j, f_pair[:, 1])
                )
                sa_pol = at["sqrt_alpha"] if self.alpha_anisotropy else at["sqrt_alpha"][:, 0, 0]
                if (
                    use_compiled
                    and batch["pol_k"].shape[0] >= 2
                    and batch["slots"].shape[0] >= 2
                    and batch["slots"].shape[1] >= 2
                ):
                    e_pol_h, p_ind, p_for_dip = _blocks["pol_solve"](
                        R_b, sa_pol, at["beta_pol"], field,
                        batch["pol_k"], batch["pol_l"], batch["pol_dimer"],
                        batch["pol_lk"], batch["pol_ll"],
                        batch["atom_local"], batch["atom_dimer"], batch["slots"],
                        compute_dipole_grad,
                    )
                    n_spd_fb = 0
                else:
                    e_pol_h, p_ind, pol_det = physics.polarization(
                        R_b, sa_pol, at["beta_pol"], field, batch,
                        use_cholesky=True, point_x=self.point_x, mode=self.kernel_mode,
                        check_spd=self.check_spd, dipole_ift=compute_dipole_grad,
                        exact_2nd_order=need_2nd, return_details=True,
                    )
                    n_spd_fb = pol_det["n_spd_fallback"]
                    p_for_dip = pol_det["p_dipole"]
            else:
                f_pair = R_b.new_zeros((n_pairs, 2, 3))
                e_pol_h = R_b.new_zeros(n_struct)
                p_ind = R_b.new_zeros(R_b.shape)
                p_for_dip = p_ind
                n_spd_fb = 0

            elst_p_kcal = elst_p * H2KCAL
            exch_p_kcal = exch_p * H2KCAL
            ct_p_kcal = ct_p * H2KCAL
            disp_p_kcal = disp_p * H2KCAL
            sums_kcal = R_b.new_zeros((n_struct, 5)).index_add(
                0,
                pdim,
                torch.stack(
                    [elst_p_kcal, exch_p_kcal, ct_p_kcal, disp_p_kcal, nlh_p_kcal],
                    dim=1,
                ),
            )
            elst_s, exch_s, ct_s, disp_s, nlh_s = sums_kcal.unbind(1)
            pol_s = e_pol_h * H2KCAL
        else:
            near_idx = torch.empty((0,), dtype=torch.long, device=z.device)
            topo_logits_near = x.new_zeros((0, len(TOPO_CLASSES)))
            topo_probs_near = topo_logits_near
            s_elst = None
            s_exch = s_ct = g_pol = R_b.new_zeros((0,))
            elst_p_kcal = exch_p_kcal = ct_p_kcal = disp_p_kcal = nlh_p_kcal = R_b.new_zeros((0,))
            f_pair = R_b.new_zeros((0, 2, 3))
            elst_s = exch_s = ct_s = pol_s = disp_s = nlh_s = R_b.new_zeros(n_struct)
            p_ind = R_b.new_zeros(R_b.shape)
            p_for_dip = p_ind
            n_spd_fb = 0

        ind_s = pol_s + ct_s
        components_kcal = torch.stack([elst_s, exch_s, ind_s, disp_s], dim=1)
        physics_kcal = elst_s + exch_s + ind_s + disp_s + nlh_s
        physics_ev = physics_kcal.to(torch.float64) * EV_PER_KCAL

        # Total molecular dipole D = sum_i (q_i R_i + (mu_i + p_ind_i) * BOHR2ANG) in e*Angstrom
        d_atom = (
            q.to(torch.float64)[:, None] * R.to(torch.float64)
            + (at["mu"].to(torch.float64) + p_for_dip.to(torch.float64)) * BOHR2ANG
        )
        dipole_eA = R.new_zeros((n_struct, 3), dtype=torch.float64).index_add(
            0, adim, d_atom
        )

        return {
            **electronic,
            "R_b": R_b,
            "bond": bonds[0] if self.pair_bond else None,
            "x": x,
            "ev": ev,
            "h": h,
            "q": q.to(torch.float64),
            "q_so3lr": q_so3lr,
            "chi": chi,
            "eta_qeq": eta_qeq,
            "atoms": at,
            "elst_pair": elst_p_kcal,
            "exch_pair": exch_p_kcal,
            "ct_pair": ct_p_kcal,
            "disp_pair": disp_p_kcal,
            "nlh_pair": nlh_p_kcal,
            "pol_field_pair": f_pair,
            "elst_kcal": elst_s,
            "exch_kcal": exch_s,
            "pol_kcal": pol_s,
            "ct_kcal": ct_s,
            "ind_kcal": ind_s,
            "disp_kcal": disp_s,
            "nlh_kcal": nlh_s,
            "components_kcal": components_kcal,
            "physics_kcal": physics_kcal,
            "physics_ev": physics_ev,
            "p_ind": p_ind,
            "dipole_eA": dipole_eA,
            "topo_pair_idx": near_idx,
            "topo_logits_near": topo_logits_near,
            "topo_probs_near": topo_probs_near,
            "s_elst": s_elst,
            "s_exch": s_exch,
            "s_ct": s_ct,
            "g_pol": g_pol,
            "spd_fallbacks": n_spd_fb,
        }

    def _many_body_ev(
        self, batch: dict, xyz: Tensor, alpha: Tensor, eta: Tensor
    ) -> Tensor:
        if "slots" not in batch or "atom_local" not in batch:
            n = len(batch["n_dimer"]) if "n_dimer" in batch else int(batch["n"])
            local, slots = self._ensure_slots(batch, n)
            batch = {**batch, "slots": slots, "atom_local": local}
        if isinstance(self.many_body, SiteATM):
            dg = self.dispersion_globals()
            energy = self.many_body(
                xyz, alpha, eta, batch,
                r42=self.r42.to(alpha), alpha_free=self.alpha_free.to(alpha),
                a1=dg["a1"].to(alpha), a2=dg["a2"].to(alpha),
            )
        else:
            energy = self.many_body(xyz, alpha, eta, batch)
        return energy.double() * (H2KCAL * EV_PER_KCAL)

    def _near_residual(self, batch: dict, phys: dict) -> Tensor:
        idx = phys["topo_pair_idx"]
        at = phys["atoms"]
        return self.pair_residual(
            batch["R"], phys["h"], phys["q"], at["mu"], at["th"],
            batch["ai"][idx], batch["aj"][idx],
            phys["bond"] if self.pair_bond else None,
        ).to(self.physics_dtype)

    @staticmethod
    def _residual_terms(
        pairs: Tensor, pdim: Tensor, components: Tensor,
    ) -> dict[str, Tensor]:
        """Preserve the raw analytical and phi energies for attribution."""
        sums = torch.zeros_like(components).index_add(0, pdim, pairs)
        return {
            "pair_residual_kcal": pairs,
            "pair_residual_components_kcal": sums,
            "energy_pair_residual": sums.to(torch.float64).sum(1) * EV_PER_KCAL,
        }

    def forward(
        self,
        batch: dict,
        *,
        compute_dipole_grad: bool = False,
        exact_2nd_order: bool | None = None,
        _blocks: dict | None = None,
    ) -> dict:
        """Return total eV and corrected components in kcal/mol.

        With ``pair_residual=True``, ``energy_pair_residual`` is added alongside
        ``energy_physics``, ``energy_phi`` and ``energy_shift``. Pair corrections
        follow ``topo_pair_idx`` order. Analytical physics stays separately available.
        """
        check_model_inputs(batch)
        phys = self.forward_physics(
            batch,
            compute_dipole_grad=compute_dipole_grad,
            exact_2nd_order=exact_2nd_order,
            _blocks=_blocks,
        )
        extra = {}
        if self.many_body is not None:
            at = phys["atoms"]
            mbd_args = phys["R_b"], at["alpha_iso"], at["eta"]
            if _blocks and "atm" in _blocks and "slots" in batch and "atom_local" in batch:
                mbd = _blocks["atm"](*mbd_args, *_atm_indices(batch))
            else:
                mbd = self._many_body_ev(batch, *mbd_args)
            extra["energy_mbd"] = mbd
            phys["physics_ev"] = phys["physics_ev"] + mbd
            comp = phys["components_kcal"].clone()
            comp[:, 3] = comp[:, 3] + mbd / EV_PER_KCAL
            phys["components_kcal"] = comp
        e_total = phys["physics_ev"]
        if "spin" in phys:
            extra.update(spin=phys["spin"], latent_charge=phys["latent_charge"])
        if "spin_atomic_ev" in phys:
            extra["energy_spin"] = per_structure(batch, phys["spin_atomic_ev"])
            e_total = e_total + extra["energy_spin"]
        components = phys["components_kcal"]
        if self.pair_residual is not None:
            extra.update(self._residual_terms(
                self._near_residual(batch, phys),
                batch["pair_dimer"][phys["topo_pair_idx"]], components,
            ))
            e_total = e_total + extra["energy_pair_residual"]
            components = components + extra["pair_residual_components_kcal"]
        e_phi = torch.zeros_like(e_total)
        e_shift = torch.zeros_like(e_total)
        has_grp = ("group_idx" in batch) or ("group" in batch)
        g_atom = (
            group_index(batch, self.groups)[batch["atom_dimer"]]
            if has_grp and (self.phi is not None or self.shift is not None)
            else None
        )
        if self.phi is not None and g_atom is not None:
            phi_in = torch.cat(
                [phys["x"], phys["h"], phys["q"].to(self.trunk_dtype)[:, None]],
                dim=-1,
            )
            e_atom = self.phi(phi_in).gather(1, g_atom[:, None])[:, 0]
            e_phi = per_structure(batch, e_atom)
            e_total = e_total + e_phi
        if self.shift is not None and g_atom is not None:
            e_shift = per_structure(batch, self.shift.shift[g_atom, batch["z"].long()])
            e_total = e_total + e_shift
        return {
            **extra,
            "energy": e_total,
            "energy_physics": phys["physics_ev"],
            "energy_phi": e_phi,
            "energy_shift": e_shift,
            "components_kcal": components,
            "nlh_kcal": phys["nlh_kcal"],
            "dipole_eA": phys["dipole_eA"],
            "q": phys["q"],
            "q_so3lr": phys["q_so3lr"],
            "chi": phys["chi"],
            "eta_qeq": phys["eta_qeq"],
            "topo_pair_idx": phys["topo_pair_idx"],
            "topo_logits_near": phys["topo_logits_near"],
            "topo_probs_near": phys["topo_probs_near"],
            "spd_fallbacks": phys["spd_fallbacks"],
        }

    def sapt_readout_q9a(
        self,
        phys: dict,
        batch: dict,
        atom_is_b: Tensor,
        *,
        mon_layout: dict | None = None,
        _blocks: dict | None = None,
    ) -> dict[str, Tensor]:
        """Single-pass Q9(A) SAPT(DFT) dimer interaction readout from ``phys``.

        ``atom_is_b`` is ``(N,)`` bool marking monomer-B atoms (used strictly
        outside the model forward for SAPT supervision / benchmarking).
        Optional precomputed ``mon_layout`` (from :func:`sapt_monomer_layout`)
        avoids rebuilding the 2n monomer slot layout on every step.

        Computes:
        - Cross-pair ``elst``, ``exch``, ``ct``, ``disp`` (kcal/mol);
        - Split-solve polarization ``U_ind(AB) - U_ind(A; p_AB) - U_ind(B; p_AB)``
          in one batched ``2*n`` polarization solve reusing ``AB`` atom parameters;
        - Predicted monomer-A charge ``Q_A(AB) = sum_{i in A} q_i`` (e).
        """
        n_struct = (
            batch["n_dimer"].shape[0] if "n_dimer" in batch else int(batch["n"])
        )
        adim = batch["atom_dimer"]
        ai, aj, pdim = batch["ai"], batch["aj"], batch["pair_dimer"]
        is_b = atom_is_b.to(torch.bool)
        cross = is_b[ai] != is_b[aj]
        pd = self.physics_dtype
        R_b = phys["R_b"]
        at = phys["atoms"]

        # Mask-weighted index_add avoids host syncs (bool(cross.any())) and
        # dynamic boolean-gather shapes so this readout compiles as one graph.
        cross_f = cross.to(pd)[:, None]
        p_all = torch.stack(
            [
                phys["elst_pair"],
                phys["exch_pair"],
                phys["ct_pair"],
                phys["disp_pair"],
            ],
            dim=1,
        )
        cross_sums = R_b.new_zeros((n_struct, 4)).index_add(
            0, pdim, p_all * cross_f
        )
        elst_ab, exch_ab, ct_ab, disp_ab = cross_sums.unbind(1)

        if self.use_pol:
            if mon_layout is None:
                mon_layout = sapt_monomer_layout(batch, is_b)
            same_f = (~cross).to(pd)[:, None, None]
            f_same = phys["pol_field_pair"] * same_f
            field_mon = (
                R_b.new_zeros(R_b.shape)
                .index_add(0, ai, f_same[:, 0])
                .index_add(0, aj, f_same[:, 1])
            )
            sa_pol = at["sqrt_alpha"] if self.alpha_anisotropy else at["sqrt_alpha"][:, 0, 0]
            if (
                _blocks is not None
                and mon_layout["pol_k"].shape[0] >= 2
                and mon_layout["slots"].shape[0] >= 2
                and mon_layout["slots"].shape[1] >= 2
            ):
                e_pol_mon_h, _, _ = _blocks["pol_solve"](
                    R_b, sa_pol, at["beta_pol"], field_mon,
                    mon_layout["pol_k"], mon_layout["pol_l"], mon_layout["pol_dimer"],
                    mon_layout["pol_lk"], mon_layout["pol_ll"],
                    mon_layout["atom_local"], mon_layout["atom_dimer"], mon_layout["slots"],
                    False,
                )
            else:
                e_pol_mon_h, _ = physics.polarization(
                    R_b, sa_pol, at["beta_pol"], field_mon, mon_layout,
                    use_cholesky=True, point_x=self.point_x, mode=self.kernel_mode,
                    check_spd=self.check_spd,
                )
            e_pol_mon_kcal = e_pol_mon_h * H2KCAL
            pol_ab = phys["pol_kcal"] - (e_pol_mon_kcal[0::2] + e_pol_mon_kcal[1::2])
        else:
            pol_ab = R_b.new_zeros(n_struct)

        ind_ab = pol_ab + ct_ab
        q_a = phys["q"].new_zeros(n_struct, dtype=torch.float64).index_add(
            0, adim, phys["q"] * (~is_b).to(torch.float64)
        )
        pred = torch.stack([elst_ab, exch_ab, ind_ab, disp_ab], dim=1)
        extra = {}
        if self.pair_residual is not None:
            idx = phys["topo_pair_idx"]
            pairs = self._near_residual(batch, phys) * cross_f[idx]
            correction = torch.zeros_like(pred).index_add(0, pdim[idx], pairs)
            extra["pair_residual_components_kcal"] = correction
            pred = pred + correction
            # The learned induction residual is neither analytical CT nor pol.
            elst_ab, exch_ab, ind_ab, disp_ab = pred.unbind(1)
        return {
            **extra,
            "pred": pred,
            "elst": elst_ab,
            "exch": exch_ab,
            "pol": pol_ab,
            "ct": ct_ab,
            "ind": ind_ab,
            "disp": disp_ab,
            "total": pred.sum(dim=1),
            "q_a": q_a,
        }


@torch.no_grad()
def sapt_monomer_layout(batch: dict, atom_is_b: Tensor) -> dict:
    """Build the ``2*n`` monomer slot layout used by :meth:`FF4FullEnergy.sapt_readout_q9a`.

    Kept strictly outside ``batch`` so the model's continuous forward pass
    never sees monomer boundaries, while allowing trainers to precompute it
    during CPU collation/prefetching with zero GPU host syncs.
    """
    adim = batch["atom_dimer"]
    n_struct = int(batch["n"])
    atom_mon2 = 2 * adim + atom_is_b.to(device=adim.device, dtype=torch.long)
    layout = ff2_batching.dimer_layout(atom_mon2, 2 * n_struct)
    layout["atom_dimer"] = atom_mon2
    return layout


@torch.no_grad()
def continuous_dimer_batch(
    z: Tensor,
    R: Tensor,
    natoms_ab: Tensor,
    charges_ab: Tensor,
    *,
    r_cut: float = 4.5,
) -> tuple[dict, Tensor, Tensor]:
    """Convert stacked dimer atoms ``[A_0, B_0, A_1, B_1, ...]`` into a
    monomer-agnostic continuous FF4 batch plus external supervision tensors.

    Returns ``(batch, atom_is_b, q_a_target)`` where ``batch`` contains ZERO
    monomer boundaries (one unit per dimer, total charge ``qA + qB``,
    structure-wide edges within ``r_cut``, all pairs ``i < j``), ``atom_is_b``
    is ``(N,)`` bool, and ``q_a_target`` is ``(n,)`` float64.
    """
    dev = z.device
    nat = natoms_ab.to(device=dev, dtype=torch.long)
    q_ab = charges_ab.to(device=dev, dtype=torch.float64)
    n_dimers = int(nat.shape[0])
    na, nb = nat[:, 0], nat[:, 1]
    n_tot = na + nb
    atom_dimer = torch.repeat_interleave(
        torch.arange(n_dimers, device=dev, dtype=torch.long), n_tot
    )
    # Build atom_is_b without Python loops
    mon_counts = nat.reshape(-1)
    mon_is_b = torch.tensor([False, True], device=dev).repeat(n_dimers)
    atom_is_b = torch.repeat_interleave(mon_is_b, mon_counts)

    layout = ff2_batching.dimer_layout(atom_dimer, n_dimers)
    ai, aj, pdim = layout["pol_k"], layout["pol_l"], layout["pol_dimer"]
    if ai.numel() > 0:
        d = (R[aj].detach() - R[ai].detach()).norm(dim=-1)
        pair_near_idx = torch.nonzero(d < r_cut, as_tuple=True)[0]
        src_n, dst_n = ai[pair_near_idx], aj[pair_near_idx]
        edges = torch.stack(
            [torch.cat([src_n, dst_n]), torch.cat([dst_n, src_n])], dim=0
        )
    else:
        pair_near_idx = torch.empty((0,), dtype=torch.long, device=dev)
        edges = torch.empty((2, 0), dtype=torch.long, device=dev)

    q_tot = q_ab[:, 0] + q_ab[:, 1]
    batch = {
        "z": z.long(),
        "R": R.to(torch.float64),
        "edges": edges,
        "pair_near_idx": pair_near_idx,
        "edges_r_cut": float(r_cut),
        "monomer": atom_dimer,
        "monomer_charge": q_tot,
        "atom_dimer": atom_dimer,
        "ai": ai,
        "aj": aj,
        "pair_dimer": pdim,
        "n": n_dimers,
        "n_atoms": n_tot,
        "charge": q_tot.round().long(),
        **layout,
    }
    return batch, atom_is_b, q_ab[:, 0]


_TE_SPLIT_PAIRS = 32_768


def _point_pair_mask(far: Tensor, real: Tensor) -> Tensor:
    """Match the compact force path's size and singleton guards on device."""
    far = far & real
    total = real.sum()
    points = far.sum()
    # A single pair in either partition falls back to the damped block.
    split = (total >= _TE_SPLIT_PAIRS) & (points >= 2) & (total - points != 1)
    return far & split


def _wrap_dynamic_block(
    fn,
    *,
    dim1_args: tuple[int, ...] = (),
    dim0_skip: tuple[int, ...] = (),
    **options,
):
    """Compile a modular block with only batch/atom/edge/pair dimensions marked
    dynamic, keeping fixed geometric/channel dimensions (3, 2, 5, 6, F) static
    for faster Inductor codegen and zero unbind errors."""
    opts = {"fullgraph": True, "dynamic": None, **options}
    compiled = torch.compile(fn, **opts)

    def _call(*args):
        for idx, arg in enumerate(args):
            if torch.is_tensor(arg):
                if idx not in dim0_skip and arg.ndim > 0 and arg.shape[0] > 1:
                    torch._dynamo.maybe_mark_dynamic(arg, 0)
                if idx in dim1_args and arg.ndim > 1 and arg.shape[1] > 1:
                    torch._dynamo.maybe_mark_dynamic(arg, 1)
        return compiled(*args)

    return _call


def _atm_indices(batch):
    return tuple(batch[k] for k in ("z", "ai", "aj", "atom_dimer", "atom_local", "slots"))


def _compile_atm(model, response, options):
    """Compile with separate dynamic atom, edge, group and padding axes."""
    def block(xyz, alpha, eta, z, i, j, group, local, slots):
        batch = dict(z=z, ai=i, aj=j, atom_dimer=group, atom_local=local, slots=slots)
        if not response:
            return model._many_body_ev(batch, xyz, alpha, eta)

        def couplings(r, a, e):
            kernel = model.many_body
            beta = None
            if isinstance(kernel, SiteATM):
                dg = model.dispersion_globals()
                beta = kernel._edge_beta(
                    a, e, batch, model.r42.to(a), model.alpha_free.to(a),
                    dg["a1"].to(a), dg["a2"].to(a),
                )
                kernel = kernel.kernel
            return kernel._couplings(r, a, e, batch, beta)

        return _atm_response(
            couplings, xyz, alpha, eta, group, local, slots, H2KCAL * EV_PER_KCAL
        )

    return _wrap_dynamic_block(block, dim1_args=(8,), **options)


class CompiledFF4(nn.Module):
    """Modular ``torch.compile(fullgraph=True)`` wrapper for
    :class:`FF4FullEnergy`.

    Compiles the six heavy compute blocks independently (SO3LR trunk,
    topology+adapter+QEq+properties, Slater electrostatics, short-range
    exchange/CT/dispersion/NLH, permanent field, and Gordon1 polarization)
    rather than one monolithic graph, marking only batch/atom/edge/pair axes
    dynamic so geometric and channel dimensions stay compile-time constants.
    This avoids Inductor scheduler stalls (~20-70 s/block cold, ~2 s warm from
    ``TORCHINDUCTOR_CACHE_DIR``) while accelerating all 1st-order paths (SAPT
    training, Stage 0.5 prefit, validation, and 1st-order MD forces
    ``exact_2nd_order=False``).

    Calls requiring 2nd-order autograd (``exact_2nd_order=True`` or
    ``R.requires_grad=True`` with ``exact_2nd_order=None``) automatically run
    eager blocks so PyTorch ``aot_autograd``'s double-backward limitation is
    never triggered.  Warm kernel tables (``table2d``) once in eager mode
    before invoking the compiled paths.
    """

    def __init__(
        self,
        model: FF4FullEnergy,
        *,
        compile_pol_solve: bool = True,
        min_atoms: int = 2,
        min_structs: int = 2,
        **options,
    ):
        super().__init__()
        self.model = model
        self.min_atoms = int(min_atoms)
        self.min_structs = int(min_structs)
        self._compile_pol_solve = bool(compile_pol_solve)
        self._compile_options = dict(options)
        self._vjp_blocks: dict | None = None
        self.compiled_blocks: dict = {
            # edges (arg 2) has shape (2, E): dim 0 is static 2, dim 1 is dynamic E
            "trunk": _wrap_dynamic_block(
                model._block_trunk, dim1_args=(2,), dim0_skip=(2,), **options
            ),
            "trunk_undir": _wrap_dynamic_block(
                model._block_trunk_undir, **options
            ),
            "trunk_undir_from_x0": _wrap_dynamic_block(
                model._block_trunk_undir_from_x0, **options
            ),
            "topo_adapter": _wrap_dynamic_block(
                model._block_topo_adapter_props, **options
            ),
            "geometry": _wrap_dynamic_block(model._block_geometry, **options),
            "elst": _wrap_dynamic_block(model._block_elst, **options),
            "elst_point": _wrap_dynamic_block(model._block_elst_point, **options),
            "sr": _wrap_dynamic_block(model._block_sr, **options),
            "pol_field": _wrap_dynamic_block(model._block_pol_field, **options),
            # slots (arg 11) has shape (n, m): both dims 0 and 1 are dynamic
            "pol_solve": (
                _wrap_dynamic_block(
                    model._block_pol_solve, dim1_args=(11,), **options
                )
                if compile_pol_solve
                else model._block_pol_solve
            ),
        }
        if model.ff7:
            self.compiled_blocks["ff7"] = _wrap_dynamic_block(
                model.so3lr_trunk, **options
            )
        # Subclasses (angular, sparse, third-party terms) own their forward.
        term = model.many_body
        if type(term) is AtomicATM or (type(term) is SiteATM and type(term.kernel) is AtomicATM):
            self.compiled_blocks["atm"] = _compile_atm(model, False, options)
        if model.topo_mode == "bond_graph":
            # slots (arg 6) has shape (n, m): both dims 0 and 1 are dynamic
            self.compiled_blocks["bond_topo"] = _wrap_dynamic_block(
                model._block_bond_topo, dim1_args=(6,), **options
            )
            self.compiled_blocks["trunk_undir_gated"] = _wrap_dynamic_block(
                model._block_trunk_undir_gated, **options
            )
            self.compiled_blocks["trunk_undir_from_x0_gated"] = _wrap_dynamic_block(
                model._block_trunk_undir_from_x0_gated, **options
            )
            self.compiled_blocks["adapter_props"] = _wrap_dynamic_block(
                model._block_adapter_props_from_topo, **options
            )

    def _can_compile_batch(self, batch: dict) -> bool:
        n_struct = (
            batch["n_dimer"].shape[0] if "n_dimer" in batch else int(batch["n"])
        )
        return (
            n_struct >= self.min_structs
            and batch["z"].shape[0] >= self.min_atoms
            and batch["edges"].shape[1] >= 2
            and batch["ai"].shape[0] >= 2
        )

    def forward(
        self,
        batch: dict,
        *,
        compute_dipole_grad: bool = False,
        exact_2nd_order: bool | None = None,
    ) -> dict:
        from torch.fx.experimental import _config as fx_config

        R = batch["R"]
        need_2nd = (
            bool(R.requires_grad and torch.is_grad_enabled())
            if exact_2nd_order is None
            else bool(exact_2nd_order)
        )
        if need_2nd or not self._can_compile_batch(batch):
            return self.model(
                batch,
                compute_dipole_grad=compute_dipole_grad,
                exact_2nd_order=need_2nd,
            )
        with fx_config.patch(use_duck_shape=False), \
                torch._dynamo.config.patch(specialize_float=True), \
                torch.backends.opt_einsum.flags(enabled=False):
            return self.model(
                batch,
                compute_dipole_grad=compute_dipole_grad,
                exact_2nd_order=False,
                _blocks=self.compiled_blocks,
            )

    def _get_vjp_blocks(self) -> dict:
        """Lazily compile the 6 modular 2nd-order VJP blocks for compiled force training."""
        if self._vjp_blocks is not None:
            return self._vjp_blocks
        m = self.model
        opts = self._compile_options
        scale_h = H2KCAL * EV_PER_KCAL
        scale_k = EV_PER_KCAL

        if m.elst_screen == "topo":
            def _elst_vjp(r_b, rhat, z, zf, i, j, s_elst, n_act, beta, q, shell_M, shell_T, shell_b):
                def f(rb, rh, se, na, bt, qq, sm, st, sb):
                    ep = m._block_elst(rb, rh, z, zf, i, j, se, na, bt, qq, sm, st, sb)
                    return (ep * scale_h).sum(), ep
                grads, (_, ep) = torch.func.grad_and_value(
                    f, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8), has_aux=True
                )(r_b, rhat, s_elst, n_act, beta, q, shell_M, shell_T, shell_b)
                return (ep, *grads)
        else:
            def _elst_vjp(r_b, rhat, z, zf, i, j, n_act, beta, q, shell_M, shell_T, shell_b):
                def f(rb, rh, na, bt, qq, sm, st, sb):
                    ep = m._block_elst(rb, rh, z, zf, i, j, None, na, bt, qq, sm, st, sb)
                    return (ep * scale_h).sum(), ep
                grads, (_, ep) = torch.func.grad_and_value(
                    f, argnums=(0, 1, 2, 3, 4, 5, 6, 7), has_aux=True
                )(r_b, rhat, n_act, beta, q, shell_M, shell_T, shell_b)
                return (ep, *grads)

        def _elst_masked_vjp(
            r_b, rhat, z, zf, i, j, s_elst, n_act, beta, q, shell_M, shell_T,
            shell_b, mu, th, point,
        ):
            # Select before the VJP, not after its per-atom reductions: an
            # atom can participate in both point and damped interactions.
            def f(rb, rh, se, na, bt, qq, sm, st, sb, mm, tt):
                screen = se if m.elst_screen == "topo" else None
                damped = m._block_elst(
                    rb, rh, z, zf, i, j, screen, na, bt, qq, sm, st, sb
                )
                exact = m._block_elst_point(rb, rh, i, j, qq, mm, tt)
                ep = torch.where(point, exact, damped)
                return (ep * scale_h).sum(), ep

            grads, (_, ep) = torch.func.grad_and_value(
                f, argnums=tuple(range(11)), has_aux=True
            )(r_b, rhat, s_elst, n_act, beta, q, shell_M, shell_T, shell_b, mu, th)
            return (ep, *grads)

        def _elst_point_vjp(r_b, rhat, i, j, q, mu, th):
            def f(rb, rh, qq, mm, tt):
                ep = m._block_elst_point(rb, rh, i, j, qq, mm, tt)
                return (ep * scale_h).sum(), ep
            grads, (_, ep) = torch.func.grad_and_value(
                f, argnums=(0, 1, 2, 3, 4), has_aux=True
            )(r_b, rhat, q, mu, th)
            return (ep, *grads)

        def _sr_vjp(
            r_b, rhat, r_ang, z, zf, i, j, s_exch, s_ct,
            A, B, D, C, eta_B, vecs, tens, alpha_iso, eta,
        ):
            def f(rb, rh, ra, sx, sc, a, b_, d, c, eb, v, t, ai_, et):
                ex, ct, di, nl = m._block_sr(
                    rb, rh, ra, z, zf, i, j, sx, sc, a, b_, d, c, eb, v, t, ai_, et
                )
                tot = ((ex + ct + di) * scale_h + nl * scale_k).sum()
                return tot, (ex, ct, di, nl)
            grads, (_, aux) = torch.func.grad_and_value(
                f, argnums=tuple(range(14)), has_aux=True
            )(r_b, rhat, r_ang, s_exch, s_ct, A, B, D, C, eta_B, vecs, tens, alpha_iso, eta)
            return (*aux, *grads)

        def _pol_solve_vjp(
            R_b, sqrt_alpha, beta_pol, field,
            pol_k, pol_l, pol_dimer, pol_lk, pol_ll, atom_local, atom_dimer, slots,
        ):
            layout = {
                "pol_k": pol_k, "pol_l": pol_l, "pol_dimer": pol_dimer,
                "pol_lk": pol_lk, "pol_ll": pol_ll,
                "atom_local": atom_local, "atom_dimer": atom_dimer, "slots": slots,
            }
            def f(rb, sa, bp, fl):
                ep, p_ind, det = physics.polarization(
                    rb, sa, bp, fl, layout,
                    use_cholesky=True,
                    point_x=None if torch.compiler.is_compiling() else m.point_x,
                    mode=m.kernel_mode,
                    check_spd=False, dipole_ift=False, exact_2nd_order=True,
                    return_details=True,
                )
                return (ep * scale_h).sum(), (ep, p_ind, det["p_dipole"])
            grads, (_, aux) = torch.func.grad_and_value(
                f, argnums=(0, 1, 2, 3), has_aux=True
            )(R_b, sqrt_alpha, beta_pol, field)
            return (*aux, *grads)

        def _pol_field_vjp(
            r_b, rhat, z, zf, i, j, g_pol, beta_pol, n_act, beta, q, mu, th,
            shell_M, shell_T, shell_b, cot_field,
        ):
            cot_fp = torch.stack([cot_field[i], cot_field[j]], dim=1)
            def f(rb, rh, gp, bp, na, bt, qq, mu_, th_, sm, st, sb):
                fp = m._block_pol_field(
                    rb, rh, z, zf, i, j, gp, bp, na, bt, qq, mu_, th_, sm, st, sb
                )
                return (fp * cot_fp).sum()
            return torch.func.grad(
                f, argnums=tuple(range(12))
            )(r_b, rhat, g_pol, beta_pol, n_act, beta, q, mu, th, shell_M, shell_T, shell_b)

        def _tap_vjp(
            z, R_td, x, ev, q_so3lr, src, dst, mon, q_mon, i, j, near_idx,
            bond, cot_h, cot_q, cot_tp, *cot_at,
        ):
            def f(rt, xx, evv, qs, *edges):
                out = m._block_topo_adapter_props(
                    z, rt, xx, evv, qs, src, dst, mon, q_mon, i, j, near_idx,
                    None, *edges,
                )
                s = (out[0] * cot_h).sum() + (out[1] * cot_q).sum() + (out[5] * cot_tp).sum()
                for v, cv in zip(out[6:], cot_at):
                    s = s + (v * cv).sum()
                return s
            args = (R_td, x, ev, q_so3lr)
            if bond is not None:
                args = (*args, bond)
            return torch.func.grad(f, argnums=tuple(range(len(args))))(*args)

        use_qs = m.qeq.prior in ("so3lr_q", "so3lr_q_local")

        def _trunk_vjp(z, R_td, edges_in, mon, q_trunk, num_u, cot_x, cot_ev, cot_qs):
            def f(rt):
                x, ev, qs = m._block_trunk(z, rt, edges_in, mon, q_trunk, num_u)
                s = (x * cot_x).sum() + (ev * cot_ev).sum()
                return s + (qs * cot_qs).sum() if use_qs else s
            return torch.func.grad(f)(R_td)

        def _trunk_undir_vjp(
            z, R_td, i_u, j_u, mon, q_trunk, x0, cot_x, cot_ev, cot_qs, *cot_bond,
        ):
            def f(rt):
                x, ev, qs, *bonds = m._block_trunk_undir_from_x0(
                    z, rt, i_u, j_u, mon, q_trunk, x0
                )
                s = (x * cot_x).sum() + (ev * cot_ev).sum()
                if bonds:
                    s = s + (bonds[0] * cot_bond[0]).sum()
                return s + (qs * cot_qs).sum() if use_qs else s
            return torch.func.grad(f)(R_td)

        self._vjp_blocks = {
            "elst_vjp": _wrap_dynamic_block(_elst_vjp, **opts),
            "elst_masked_vjp": _wrap_dynamic_block(_elst_masked_vjp, **opts),
            "elst_point_vjp": _wrap_dynamic_block(_elst_point_vjp, **opts),
            "sr_vjp": _wrap_dynamic_block(_sr_vjp, **opts),
            "pol_solve_vjp": (
                _wrap_dynamic_block(_pol_solve_vjp, dim1_args=(11,), **opts)
                if self._compile_pol_solve
                else _pol_solve_vjp
            ),
            "pol_field_vjp": _wrap_dynamic_block(_pol_field_vjp, **opts),
            "tap_vjp": _wrap_dynamic_block(_tap_vjp, **opts),
            "trunk_vjp": _wrap_dynamic_block(
                _trunk_vjp, dim1_args=(2,), dim0_skip=(2,), **opts
            ),
            "trunk_undir_vjp": _wrap_dynamic_block(_trunk_undir_vjp, **opts),
        }
        if m.ff7:
            def _ff7_vjp(z, pos, ii, jj, mon, charge, spin, i, j, cot_x, cot_ev):
                def f(rt):
                    x, ev, state = m.so3lr_trunk(
                        z, rt, ii, jj, mon, charge, spin, i, j
                    )
                    energy = (x * cot_x).sum() + (ev * cot_ev).sum()
                    # D's explicit exchange is already in eV and bypasses
                    # the topology and atomic-property heads entirely.
                    if "spin_atomic_ev" in state:
                        energy = energy + state["spin_atomic_ev"].sum()
                    return energy

                return torch.func.grad(f)(pos)

            self._vjp_blocks["ff7"] = _wrap_dynamic_block(_ff7_vjp, **opts)
        if m.topo_mode == "bond_graph":
            def _adapter_props_vjp(
                z, R_td, x, ev, q_so3lr, topo_probs_near, mon, q_mon, i_n, j_n,
                cot_h, cot_q, *cot_at,
            ):
                def f(rt, xx, evv, qs, tp):
                    out = m._block_adapter_props_from_topo(
                        z, rt, xx, evv, qs, tp, mon, q_mon, i_n, j_n
                    )
                    s = (out[0] * cot_h).sum() + (out[1] * cot_q).sum()
                    for v, cv in zip(out[4:], cot_at):
                        s = s + (v * cv).sum()
                    return s
                return torch.func.grad(f, argnums=(0, 1, 2, 3, 4))(
                    R_td, x, ev, q_so3lr, topo_probs_near
                )

            def _trunk_undir_gated_vjp(
                z, R_td, i_u, j_u, mon, q_trunk, x0, edge_gate, cot_x, cot_ev, cot_qs,
            ):
                def f(rt, eg):
                    x, ev, qs = m._block_trunk_undir_from_x0_gated(
                        z, rt, i_u, j_u, mon, q_trunk, x0, eg
                    )
                    s = (x * cot_x).sum() + (ev * cot_ev).sum()
                    return s + (qs * cot_qs).sum() if use_qs else s
                return torch.func.grad(f, argnums=(0, 1))(R_td, edge_gate)

            def _bond_topo_vjp(
                z, R_td, i_n, j_n, pdim_n, atom_local, slots, cot_tp, cot_g_trunk,
            ):
                def f(rt):
                    _, tp, gt = m._block_bond_topo(
                        z, rt, i_n, j_n, pdim_n, atom_local, slots
                    )
                    s = (tp * cot_tp).sum()
                    return s + (gt * cot_g_trunk).sum() if m.covalent_trunk_gate else s
                return torch.func.grad(f)(R_td)

            self._vjp_blocks["adapter_props_vjp"] = _wrap_dynamic_block(
                _adapter_props_vjp, **opts
            )
            self._vjp_blocks["trunk_undir_gated_vjp"] = _wrap_dynamic_block(
                _trunk_undir_gated_vjp, **opts
            )
            self._vjp_blocks["bond_topo_vjp"] = _wrap_dynamic_block(
                _bond_topo_vjp, dim1_args=(6,), **opts
            )
        def _geometry_vjp(xyz, probs, i, j, near, *cotangents):
            # Recompute inexpensive distances rather than retaining an eager
            # VJP tape across the electrostatic, short-range and field blocks.
            def geometry(x, p):
                return m._block_geometry(x, p, i, j, near)

            _, pullback = torch.func.vjp(geometry, xyz, probs)
            return pullback(cotangents)

        self._vjp_blocks["geometry"] = _wrap_dynamic_block(_geometry_vjp, **opts)
        if "atm" in self.compiled_blocks:
            self._vjp_blocks["atm"] = _compile_atm(m, True, opts)
        return self._vjp_blocks

    def _can_compile_te_2nd(self, batch: dict, compute_dipole_grad: bool) -> bool:
        m = self.model
        if compute_dipole_grad or not self._can_compile_batch(batch):
            return False
        fast_near = (
            "pair_near_idx" in batch
            and abs(float(batch.get("edges_r_cut", -1.0)) - m.r_cut_topo) < 1e-9
        )
        if not fast_near:
            return False
        needs_undir = m.topo_mode == "bond_graph" or m.double_helix or m.ff7
        if needs_undir and batch["pair_near_idx"].shape[0] < 2:
            return False
        if not (m.use_elst and m.use_pol and (m.use_exch or m.use_ct or m.use_disp or m.use_nlh)):
            return False
        if (
            batch["pol_k"].shape[0] < 2
            or batch["slots"].shape[0] < 2
            or batch["slots"].shape[1] < 2
        ):
            return False
        return True

    def forward_te_and_forces(
        self,
        batch: dict,
        *,
        compute_dipole_grad: bool = False,
        elst_real_pairs: Tensor | None = None,
    ) -> dict:
        """Compiled 2nd-order total-energy + conservative forces pass for training.

        Computes ``(energy, forces=-dU/dR)`` through the 6 modular
        ``torch.func.grad_and_value`` / VJP blocks so downstream
        ``loss(energy, forces, topo).backward()`` executes purely 1st-order
        ``aot_autograd`` graphs (compatible with ``AOTAutogradCache``) while
        matching eager ``autograd.grad(..., create_graph=True)`` parameter
        gradients to machine precision.

        For CUDA graph replay, pass a boolean ``elst_real_pairs`` vector
        identifying non-padding pairs (all true if unpadded). In the modular
        force path this trades compact evaluation for fixed-size masked
        electrostatics. Padding must be disjoint, with its outputs discarded
        by the caller. The default retains dynamic range partitioning.
        """
        from torch.fx.experimental import _config as fx_config

        check_model_inputs(batch)
        if not self._can_compile_te_2nd(batch, compute_dipole_grad):
            R = batch["R"].detach().requires_grad_(True)
            out = self.model(
                {**batch, "R": R},
                compute_dipole_grad=compute_dipole_grad,
                exact_2nd_order=True,
            )
            (grad,) = torch.autograd.grad(out["energy"].sum(), R, create_graph=True)
            return {**out, "forces": -grad}

        m = self.model
        td, pd = m.trunk_dtype, m.physics_dtype
        fwd = self.compiled_blocks
        vjp = self._get_vjp_blocks()

        z = batch["z"].long()
        R = batch["R"].detach()
        edges = batch["edges"]
        edges_in = edges.t().contiguous().t()
        src, dst = edges
        mon = batch["monomer"]
        q_mon = batch["monomer_charge"]
        adim = batch["atom_dimer"]
        i, j, pdim = batch["ai"], batch["aj"], batch["pair_dimer"]
        near_idx = batch["pair_near_idx"]
        n_struct = (
            batch["n_dimer"].shape[0] if "n_dimer" in batch else int(batch["n"])
        )
        n_pairs = i.shape[0]
        if elst_real_pairs is not None and (
            elst_real_pairs.dtype != torch.bool
            or elst_real_pairs.shape != i.shape
            or elst_real_pairs.device != i.device
        ):
            raise ValueError("elst_real_pairs must be a boolean mask matching batch ai")
        R_td = R.to(td)

        num_unpaired = batch.get("num_unpaired_electrons")
        if m.ff7 and (num_unpaired is None or num_unpaired.shape != q_mon.shape):
            raise ValueError("FF7 requires num_unpaired_electrons (M−1) per unit")
        if m.use_charge_embed:
            q_trunk = q_mon
        else:
            if num_unpaired is None:
                z_sum = mon.new_zeros(q_mon.shape, dtype=torch.long).index_add(0, mon, z)
                num_unpaired = (z_sum - q_mon.round().long()) & 1
            q_trunk = torch.zeros_like(q_mon)

        with fx_config.patch(use_duck_shape=False), \
                torch._dynamo.config.patch(specialize_float=True), \
                torch.backends.opt_einsum.flags(enabled=False):
            use_undir = near_idx.shape[0] >= 2
            x0_trunk = None
            g_trunk_near = None
            atom_local = None
            slots = None
            pdim_n = None
            if m.topo_mode == "bond_graph":
                i_n, j_n, pdim_n = i[near_idx], j[near_idx], pdim[near_idx]
                atom_local, slots = m._ensure_slots(batch, n_struct)
                topo_logits_near, topo_probs_near, g_trunk_near = fwd["bond_topo"](
                    z, R_td, i_n, j_n, pdim_n, atom_local, slots
                )
                x0_trunk = m.so3lr_trunk.init_node_features(
                    z, mon, q_trunk, num_unpaired,
                    dtype=td, use_charge_embed=m.use_charge_embed,
                )
                if m.covalent_trunk_gate:
                    x, ev, q_so3lr = fwd["trunk_undir_from_x0_gated"](
                        z, R_td, i_n, j_n, mon, q_trunk, x0_trunk, g_trunk_near
                    )
                else:
                    x, ev, q_so3lr = fwd["trunk_undir_from_x0"](
                        z, R_td, i_n, j_n, mon, q_trunk, x0_trunk
                    )
                ap_out = fwd["adapter_props"](
                    z, R_td, x, ev, q_so3lr, topo_probs_near, mon, q_mon, i_n, j_n
                )
                h, q, chi, eta_qeq = ap_out[:4]
                at = dict(zip(_ATOM_PROP_KEYS, ap_out[4:]))
            else:
                if m.ff7:
                    electronic_args = (
                        z, R_td, i[near_idx], j[near_idx], mon, q_mon, num_unpaired, i, j
                    )
                    x, ev, electronic = fwd["ff7"](*electronic_args)
                    trunk_out = x, ev, x.new_zeros(z.shape)
                elif use_undir:
                    i_n, j_n = i[near_idx], j[near_idx]
                    x0_trunk = m.so3lr_trunk.init_node_features(
                        z, mon, q_trunk, num_unpaired,
                        dtype=td, use_charge_embed=m.use_charge_embed,
                    )
                    trunk_out = fwd["trunk_undir_from_x0"](
                        z, R_td, i_n, j_n, mon, q_trunk, x0_trunk
                    )
                else:
                    trunk_out = fwd["trunk"](
                        z, R_td, edges_in, mon, q_trunk, num_unpaired
                    )
                x, ev, q_so3lr, *bonds = trunk_out
                tap_out = fwd["topo_adapter"](
                    z, R_td, x, ev, q_so3lr, src, dst, mon, q_mon, i, j, near_idx,
                    None, *bonds,
                )
                h, q, chi, eta_qeq, topo_logits_near, topo_probs_near = tap_out[:6]
                at = dict(zip(_ATOM_PROP_KEYS, tap_out[6:]))

            R_b = R.to(pd) * ANG2BOHR
            zf = z.to(pd)
            topo_elst = m.elst_screen == "topo"
            x_split = m._point_split_threshold()

            geometry_args = R_b, topo_probs_near, i, j, near_idx
            r_b, rhat, r_ang, s_elst, s_exch, s_ct, g_pol = fwd["geometry"](
                *geometry_args
            )

            cot_at = {k: torch.zeros_like(at[k]) for k in _ATOM_PROP_KEYS}

            # 1. Electrostatics + VJP (range-split damped vs exact point-multipole for large batches)
            did_split_elst = False
            split_elst = x_split is not None and not m.sr_shell and n_pairs >= _TE_SPLIT_PAIRS
            if split_elst:
                b_atom_min = torch.minimum(
                    torch.minimum(at["beta"].detach(), at["beta_def"].detach()),
                    m._beta_core_eff[z].to(pd),
                )
                far_elst = (
                    r_b.detach() * torch.minimum(b_atom_min[i], b_atom_min[j]) > x_split
                ) & (r_ang.detach() >= m.r_cut_topo)
                if elst_real_pairs is not None:
                    keys = ("n_act", "beta", "q", "shell_M", "shell_T", "shell_b", "mu", "th")
                    el_out = vjp["elst_masked_vjp"](
                        r_b, rhat, z, zf, i, j, s_elst,
                        *(at[k] for k in keys), _point_pair_mask(far_elst, elst_real_pairs),
                    )
                    elst_p, cot_rb, cot_rh, cot_se = el_out[:4]
                    cot_at.update(zip(keys, el_out[4:], strict=True))
                    did_split_elst = True
            if split_elst and elst_real_pairs is None:
                d_idx = torch.nonzero(~far_elst, as_tuple=True)[0]
                f_idx = torch.nonzero(far_elst, as_tuple=True)[0]
                if d_idx.shape[0] >= 2 and f_idx.shape[0] >= 2:
                    if topo_elst:
                        el_d = vjp["elst_vjp"](
                            r_b[d_idx], rhat[d_idx], z, zf, i[d_idx], j[d_idx], s_elst[d_idx],
                            at["n_act"], at["beta"], at["q"],
                            at["shell_M"], at["shell_T"], at["shell_b"],
                        )
                        cot_se = r_b.new_zeros(n_pairs).index_put((d_idx,), el_d[3])
                        el_d_grads = el_d[4:]
                    else:
                        el_d = vjp["elst_vjp"](
                            r_b[d_idx], rhat[d_idx], z, zf, i[d_idx], j[d_idx],
                            at["n_act"], at["beta"], at["q"],
                            at["shell_M"], at["shell_T"], at["shell_b"],
                        )
                        cot_se = torch.zeros_like(s_elst)
                        el_d_grads = el_d[3:]
                    el_f = vjp["elst_point_vjp"](
                        r_b[f_idx], rhat[f_idx], i[f_idx], j[f_idx],
                        at["q"], at["mu"], at["th"],
                    )
                    elst_p = (
                        r_b.new_zeros(n_pairs)
                        .index_put((d_idx,), el_d[0])
                        .index_put((f_idx,), el_f[0])
                    )
                    cot_rb = (
                        r_b.new_zeros(n_pairs)
                        .index_put((d_idx,), el_d[1])
                        .index_put((f_idx,), el_f[1])
                    )
                    cot_rh = (
                        rhat.new_zeros(rhat.shape)
                        .index_put((d_idx,), el_d[2])
                        .index_put((f_idx,), el_f[2])
                    )
                    for k, g in zip(
                        ("n_act", "beta", "q", "shell_M", "shell_T", "shell_b"), el_d_grads
                    ):
                        cot_at[k] = cot_at[k] + g
                    for k, g in zip(("q", "mu", "th"), el_f[3:]):
                        cot_at[k] = cot_at[k] + g
                    did_split_elst = True
                elif d_idx.shape[0] == 0 and f_idx.shape[0] >= 2:
                    el_f = vjp["elst_point_vjp"](
                        r_b, rhat, i, j, at["q"], at["mu"], at["th"],
                    )
                    elst_p, cot_rb, cot_rh = el_f[0], el_f[1], el_f[2]
                    cot_se = torch.zeros_like(s_elst)
                    for k, g in zip(("q", "mu", "th"), el_f[3:]):
                        cot_at[k] = cot_at[k] + g
                    did_split_elst = True

            if not did_split_elst:
                if topo_elst:
                    el_out = vjp["elst_vjp"](
                        r_b, rhat, z, zf, i, j, s_elst,
                        at["n_act"], at["beta"], at["q"],
                        at["shell_M"], at["shell_T"], at["shell_b"],
                    )
                    elst_p = el_out[0]
                    cot_rb, cot_rh, cot_se = el_out[1], el_out[2], el_out[3]
                    el_at_grads = el_out[4:]
                else:
                    el_out = vjp["elst_vjp"](
                        r_b, rhat, z, zf, i, j,
                        at["n_act"], at["beta"], at["q"],
                        at["shell_M"], at["shell_T"], at["shell_b"],
                    )
                    elst_p = el_out[0]
                    cot_rb, cot_rh = el_out[1], el_out[2]
                    cot_se = torch.zeros_like(s_elst)
                    el_at_grads = el_out[3:]
                for k, g in zip(
                    ("n_act", "beta", "q", "shell_M", "shell_T", "shell_b"), el_at_grads
                ):
                    cot_at[k] = cot_at[k] + g

            # 2. Short-range (exch + CT + disp + NLH) + VJP
            sr_out = vjp["sr_vjp"](
                r_b, rhat, r_ang, z, zf, i, j, s_exch, s_ct,
                at["A"], at["B"], at["D"], at["C"], at["eta_B"],
                at["vecs"], at["tens"], at["alpha_iso"], at["eta"],
            )
            exch_p, ct_p, disp_p, nlh_p_kcal = sr_out[:4]
            cot_rb = cot_rb + sr_out[4]
            cot_rh = cot_rh + sr_out[5]
            cot_ra = sr_out[6]
            cot_sx, cot_sc = sr_out[7], sr_out[8]
            for k, g in zip(
                ("A", "B", "D", "C", "eta_B", "vecs", "tens", "alpha_iso", "eta"),
                sr_out[9:],
            ):
                cot_at[k] = cot_at[k] + g

            # 3. Permanent field forward (compiled) -> polarization solve + VJP -> field VJP
            f_pair = fwd["pol_field"](
                r_b, rhat, z, zf, i, j, g_pol,
                at["beta_pol"], at["n_act"], at["beta"],
                at["q"], at["mu"], at["th"],
                at["shell_M"], at["shell_T"], at["shell_b"],
            )
            field = (
                R_b.new_zeros(R_b.shape)
                .index_add(0, i, f_pair[:, 0])
                .index_add(0, j, f_pair[:, 1])
            )
            sa_pol = at["sqrt_alpha"] if m.alpha_anisotropy else at["sqrt_alpha"][:, 0, 0]
            ps_out = vjp["pol_solve_vjp"](
                R_b, sa_pol, at["beta_pol"], field,
                batch["pol_k"], batch["pol_l"], batch["pol_dimer"],
                batch["pol_lk"], batch["pol_ll"],
                batch["atom_local"], batch["atom_dimer"], batch["slots"],
            )
            e_pol_h, p_ind, p_for_dip = ps_out[:3]
            cot_Rb_pol, g_sa, g_bp_ps, cot_field = ps_out[3:]
            if m.alpha_anisotropy:
                cot_at["sqrt_alpha"] = cot_at["sqrt_alpha"] + g_sa
            else:
                eye3 = torch.eye(3, dtype=pd, device=z.device)
                cot_at["sqrt_alpha"] = cot_at["sqrt_alpha"] + (g_sa * (1.0 / 3.0))[:, None, None] * eye3
            cot_at["beta_pol"] = cot_at["beta_pol"] + g_bp_ps

            pf_out = vjp["pol_field_vjp"](
                r_b, rhat, z, zf, i, j, g_pol,
                at["beta_pol"], at["n_act"], at["beta"],
                at["q"], at["mu"], at["th"],
                at["shell_M"], at["shell_T"], at["shell_b"],
                cot_field,
            )
            cot_rb = cot_rb + pf_out[0]
            cot_rh = cot_rh + pf_out[1]
            cot_gp = pf_out[2]
            for k, g in zip(
                ("beta_pol", "n_act", "beta", "q", "mu", "th", "shell_M", "shell_T", "shell_b"),
                pf_out[3:],
            ):
                cot_at[k] = cot_at[k] + g

            # 4. Pair geometry + screening pullback
            cot_Rb_pair, cot_tp = vjp["geometry"](
                *geometry_args, cot_rb, cot_rh, cot_ra, cot_se, cot_sx, cot_sc, cot_gp
            )

            extra = {}
            if m.many_body is not None:
                # Both the explicit positions and the two learned site
                # responses contribute to the conservative force.
                args = R_b, at["alpha_iso"], at["eta"]
                if "atm" in vjp:
                    mbd, g_r, g_a, g_e = vjp["atm"](*args, *_atm_indices(batch))
                else:
                    mbd, pullback = torch.func.vjp(
                        lambda xyz, a, e: m._many_body_ev(batch, xyz, a, e), *args
                    )
                    g_r, g_a, g_e = pullback(torch.ones_like(mbd))
                extra["energy_mbd"] = mbd
                cot_Rb_pair = cot_Rb_pair + g_r
                cot_at["alpha_iso"] = cot_at["alpha_iso"] + g_a
                cot_at["eta"] = cot_at["eta"] + g_e

            # 5. Per-theory phi residual + element shift
            has_grp = ("group_idx" in batch) or ("group" in batch)
            g_atom = (
                group_index(batch, m.groups)[adim]
                if has_grp and (m.phi is not None or m.shift is not None)
                else None
            )
            if m.phi is not None and g_atom is not None:
                def _phi_fn(x_in, h_in, q_in):
                    phi_in = torch.cat([x_in, h_in, q_in.to(td)[:, None]], dim=-1)
                    e_a = m.phi(phi_in).gather(1, g_atom[:, None])[:, 0]
                    e_p = per_structure(batch, e_a)
                    return e_p.sum(), e_p
                (cot_x_phi, cot_h_phi, cot_q_phi), (_, e_phi) = torch.func.grad_and_value(
                    _phi_fn, argnums=(0, 1, 2), has_aux=True
                )(x, h, q)
            else:
                e_phi = R_b.new_zeros(n_struct)
                cot_x_phi = torch.zeros_like(x)
                cot_h_phi = torch.zeros_like(h)
                cot_q_phi = torch.zeros_like(q)

            if m.pair_residual is not None:
                def _pair_fn(pos, features, charges, mu, th, *edge):
                    pairs = m.pair_residual(
                        pos, features, charges, mu, th, i[near_idx], j[near_idx], *edge,
                    ).to(pd)
                    return pairs.to(torch.float64).sum() * EV_PER_KCAL, pairs

                pair_args = (R, h, q, at["mu"], at["th"])
                if m.pair_bond:
                    pair_args = (*pair_args, bonds[0])
                pair_grads, (_, pair_delta) = torch.func.grad_and_value(
                    _pair_fn, argnums=tuple(range(len(pair_args))), has_aux=True
                )(*pair_args)
                direct, gh, gq, gmu, gth, *edge_grad = pair_grads
                cot_h_phi = cot_h_phi + gh
                cot_q_phi = cot_q_phi + gq
                cot_at["mu"] = cot_at["mu"] + gmu
                cot_at["th"] = cot_at["th"] + gth

            if m.shift is not None and g_atom is not None:
                e_shift = per_structure(batch, m.shift.shift[g_atom, z])
            else:
                e_shift = R_b.new_zeros(n_struct)

            # 6. Topology+adapter+QEq+properties VJP -> SO3LR trunk VJP (-> BondTopo VJP)
            if m.topo_mode == "bond_graph":
                assert x0_trunk is not None and g_trunk_near is not None
                assert atom_local is not None and slots is not None and pdim_n is not None
                cot_R_td_ap, cot_x_ap, cot_ev_ap, cot_qs_ap, cot_tp_ap = vjp["adapter_props_vjp"](
                    z, R_td, x, ev, q_so3lr, topo_probs_near, mon, q_mon, i_n, j_n,
                    cot_h_phi, cot_q_phi, *(cot_at[k] for k in _ATOM_PROP_KEYS),
                )
                if m.covalent_trunk_gate:
                    cot_R_td_trunk, cot_g_trunk = vjp["trunk_undir_gated_vjp"](
                        z, R_td, i_n, j_n, mon, q_trunk, x0_trunk, g_trunk_near,
                        cot_x_phi + cot_x_ap, cot_ev_ap, cot_qs_ap,
                    )
                else:
                    cot_R_td_trunk = vjp["trunk_undir_vjp"](
                        z, R_td, i_n, j_n, mon, q_trunk, x0_trunk,
                        cot_x_phi + cot_x_ap, cot_ev_ap, cot_qs_ap,
                    )
                    cot_g_trunk = torch.zeros_like(g_trunk_near)
                cot_R_td_bt = vjp["bond_topo_vjp"](
                    z, R_td, i_n, j_n, pdim_n, atom_local, slots,
                    cot_tp + cot_tp_ap, cot_g_trunk,
                )
                cot_R_td_total = cot_R_td_ap + cot_R_td_trunk + cot_R_td_bt
            else:
                tap_grads = vjp["tap_vjp"](
                    z, R_td, x, ev, q_so3lr, src, dst, mon, q_mon, i, j, near_idx,
                    bonds[0] if bonds else None,
                    cot_h_phi, cot_q_phi, cot_tp, *(cot_at[k] for k in _ATOM_PROP_KEYS),
                )
                cot_R_td_tap, cot_x_tap, cot_ev_tap, cot_qs_tap, *cot_bond = tap_grads
                if m.pair_bond:
                    cot_bond[0] = cot_bond[0] + edge_grad[0]
                if m.ff7:
                    cot_R_td_trunk = vjp["ff7"](
                        *electronic_args, cot_x_phi + cot_x_tap, cot_ev_tap
                    )
                elif use_undir:
                    assert x0_trunk is not None
                    cot_R_td_trunk = vjp["trunk_undir_vjp"](
                        z, R_td, i_n, j_n, mon, q_trunk, x0_trunk,
                        cot_x_phi + cot_x_tap, cot_ev_tap, cot_qs_tap, *cot_bond,
                    )
                else:
                    cot_R_td_trunk = vjp["trunk_vjp"](
                        z, R_td, edges_in, mon, q_trunk, num_unpaired,
                        cot_x_phi + cot_x_tap, cot_ev_tap, cot_qs_tap,
                    )
                cot_R_td_total = cot_R_td_tap + cot_R_td_trunk

        elst_p_kcal = elst_p * H2KCAL
        exch_p_kcal = exch_p * H2KCAL
        ct_p_kcal = ct_p * H2KCAL
        disp_p_kcal = disp_p * H2KCAL
        sums_kcal = R_b.new_zeros((n_struct, 5)).index_add(
            0,
            pdim,
            torch.stack(
                [elst_p_kcal, exch_p_kcal, ct_p_kcal, disp_p_kcal, nlh_p_kcal],
                dim=1,
            ),
        )
        elst_s, exch_s, ct_s, disp_s, nlh_s = sums_kcal.unbind(1)
        pol_s = e_pol_h * H2KCAL
        ind_s = pol_s + ct_s
        components_kcal = torch.stack([elst_s, exch_s, ind_s, disp_s], dim=1)
        physics_kcal = elst_s + exch_s + ind_s + disp_s + nlh_s
        physics_ev = physics_kcal.to(torch.float64) * EV_PER_KCAL
        if m.many_body is not None:
            physics_ev = physics_ev + mbd
            components_kcal[:, 3] = components_kcal[:, 3] + mbd / EV_PER_KCAL
        e_total = physics_ev + e_phi + e_shift
        if m.ff7 and "spin" in electronic:
            extra.update(
                spin=electronic["spin"], latent_charge=electronic["latent_charge"]
            )
            if "spin_atomic_ev" in electronic:
                extra["energy_spin"] = per_structure(batch, electronic["spin_atomic_ev"])
                e_total = e_total + extra["energy_spin"]
        forces = -((cot_Rb_pair + cot_Rb_pol) * ANG2BOHR + cot_R_td_total.to(pd))
        if m.pair_residual is not None:
            extra.update(m._residual_terms(pair_delta, pdim[near_idx], components_kcal))
            components_kcal = components_kcal + extra["pair_residual_components_kcal"]
            e_total = e_total + extra["energy_pair_residual"]
            forces = forces - direct.to(forces.dtype)

        d_atom = (
            q.to(torch.float64)[:, None] * R.to(torch.float64)
            + (at["mu"].to(torch.float64) + p_for_dip.to(torch.float64)) * BOHR2ANG
        )
        dipole_eA = R.new_zeros((n_struct, 3), dtype=torch.float64).index_add(
            0, adim, d_atom
        )

        return {
            **extra,
            "energy": e_total,
            "forces": forces,
            "energy_physics": physics_ev,
            "energy_phi": e_phi,
            "energy_shift": e_shift,
            "components_kcal": components_kcal,
            "nlh_kcal": nlh_s,
            "dipole_eA": dipole_eA,
            "q": q.to(torch.float64),
            "q_so3lr": q_so3lr,
            "chi": chi,
            "eta_qeq": eta_qeq,
            "topo_pair_idx": near_idx,
            "topo_logits_near": topo_logits_near,
            "topo_probs_near": topo_probs_near,
            "spd_fallbacks": 0,
        }

    def forward_sapt(
        self,
        batch: dict,
        atom_is_b: Tensor,
        *,
        mon_layout: dict | None = None,
    ) -> dict[str, Tensor]:
        from torch.fx.experimental import _config as fx_config

        check_model_inputs(batch)
        ml = sapt_monomer_layout(batch, atom_is_b) if mon_layout is None else mon_layout
        if not self._can_compile_batch(batch):
            phys = self.model.forward_physics(
                batch,
                compute_dipole_grad=False,
                exact_2nd_order=False,
            )
            sapt = self.model.sapt_readout_q9a(
                phys,
                batch,
                atom_is_b,
                mon_layout=ml,
            )
        else:
            with fx_config.patch(use_duck_shape=False), \
                    torch._dynamo.config.patch(specialize_float=True), \
                    torch.backends.opt_einsum.flags(enabled=False):
                phys = self.model.forward_physics(
                    batch,
                    compute_dipole_grad=False,
                    exact_2nd_order=False,
                    _blocks=self.compiled_blocks,
                )
                sapt = self.model.sapt_readout_q9a(
                    phys,
                    batch,
                    atom_is_b,
                    mon_layout=ml,
                    _blocks=self.compiled_blocks,
                )
        return {
            **sapt,
            "chi": phys["chi"],
            "eta_qeq": phys["eta_qeq"],
            "topo_pair_idx": phys["topo_pair_idx"],
            "topo_logits_near": phys["topo_logits_near"],
            "topo_probs_near": phys["topo_probs_near"],
            "spd_fallbacks": phys["spd_fallbacks"],
        }


def compile_ff4(model: FF4FullEnergy, **options) -> CompiledFF4:
    """Wrap :class:`FF4FullEnergy` in a modular fullgraph dynamic :class:`CompiledFF4`."""
    return CompiledFF4(model, **options)


__all__ = [
    "TOPO_CLASSES",
    "ELST_SCREEN_MODES",
    "MSG_GATE_MODES",
    "SCREEN_MODES",
    "TOPO_MODES",
    "QEQ_PRIORS",
    "smooth_switch",
    "zbl_switched_pairs",
    "topology_targets_from_batch",
    "sapt_monomer_layout",
    "continuous_dimer_batch",
    "TopologyHead",
    "BondTopoModule",
    "GlobalQEqLayer",
    "FF4FullEnergy",
    "CompiledFF4",
    "compile_ff4",
]

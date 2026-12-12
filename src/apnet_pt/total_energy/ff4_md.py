"""FF-4 as a stand-alone molecular-dynamics potential (no Sage, no frozen monomers).

:class:`~apnet_pt.total_energy.ff4.FF4FullEnergy` is a unified all-atom total
energy: intramolecular and intermolecular physics come from one continuous
potential, so an MD system needs only atomic masses plus this force.

Two engines map positions to ``(energy kJ/mol, forces kJ/mol/nm)``:

* :class:`FF4ClusterEnergy` -- non-periodic reference.  Every call rebuilds the
  continuous FF-4 batch (all ``i < j`` pairs, 4.5 A trunk/topology edges) and
  runs :meth:`FF4FullEnergy.forward` unchanged, so it *is* FF-4 (exact dense
  Cholesky polarization).  O(N^2) pairs and O(N^3) polarization: clusters only.
* :class:`FF4PeriodicEnergy` -- O(N) / O(N log N) engine for periodic boxes
  (and large clusters).  One skin-buffered neighbor list at ``r_cut + skin``
  is split at every rebuild into

  - **near** pairs, reference distance ``< r_topo + skin``: they are the SO3LR
    trunk / topology-head / adapter edges (with periodic shift vectors) and
    carry the learned topology screening ``s_elst, s_exch, s_CT, g_pol``;
  - **far** pairs, the rest: plain (unscreened) FF-4 pair physics.

  While the skin criterion holds a far pair cannot come inside ``r_topo``, so
  the split is exact (every cutoff function is identically zero there).  FF-4
  has no exclusions: intramolecular pairs are ordinary pairs, so periodic
  electrostatics is ``s * E_Slater - E_erf`` in real space plus multipolar
  SPME (q, mu, Theta), the permanent field likewise, polarization a sparse
  real-space + SPME dipole CG solve (envelope-theorem forces), dispersion BJ
  real space plus low-rank Casimir-Polder dispersion PME and a C8 tail.

Charge units
------------
FF-4's charge-conservation unit (``monomer`` in its batch) drives both the
trunk's ``ChargeSpinEmbed`` (when the checkpoint has ``use_charge_embed``) and
the closed-form QEq.  ``charge_units="molecule"`` gives every molecule its
formal charge (exact ion charges, no intermolecular charge flow);
``"global"`` uses one unit for the whole system (training convention for
continuous structures: dimers/clusters were one unit).  QEq is closed form
(no Coulomb coupling), so both are O(N).
"""

from __future__ import annotations

import copy
import functools
import json
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from torch_pes.calculators.dispersion_pme import (DispersionPME,
                                                  homogeneous_tail_correction)
from torch_pes.calculators.multipole_pme import MultipolePME, SPMEState
from torch_pes.calculators.neighbor_list import _build_cell_list
from torch_pes.lib.boys import (dipole_tensor_coeffs, ewald_boys_erf,
                                multipole_pair_energy, multipole_pair_field)
from torch_pes.tuning.multipole import tune_dispersion_pme, tune_multipole_pme

from ..ff1.model import H2KCAL
from ..ff1.trunk import ANG2BOHR, EPS_R, f_cut
from ..ff2 import batching as ff2_batching
from ..ff2 import kernels as K
from ..ff2 import physics
from ..ff2.so3lr_backbone import ev_cartesian
from .ff4 import _ATOM_PROP_KEYS, FF4FullEnergy, smooth_switch
from .models import EV_PER_KCAL

BOHR2ANG = 1.0 / ANG2BOHR
NM2ANG = 10.0
KCAL2KJ = 4.184
EV2KJ = KCAL2KJ / EV_PER_KCAL
CHARGE_UNITS = ("molecule", "global")
FAR_VEC_ANG = 100.0  # dummy displacement for padded neighbor slots


# -- checkpoint loading ---------------------------------------------------------
def load_ff4(
    checkpoint: str | Path,
    *,
    run_json: str | Path | None = None,
    so3lr_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
    trunk_dtype: torch.dtype | None = None,
    physics_dtype: torch.dtype | None = None,
) -> tuple[FF4FullEnergy, dict]:
    """Rebuild a trained :class:`FF4FullEnergy` from ``checkpoint`` (``*.pt``).

    The model config comes from ``run_json`` (default: ``run.json`` next to the
    checkpoint) or the checkpoint's own ``config``.  ``so3lr_dir`` overrides the
    recorded SO3LR model directory (only its architecture is used: every trunk
    tensor is then overwritten by the checkpoint).  Returns ``(model, meta)``
    with the model in eval mode, parameters frozen.
    """
    ckpt_path = Path(checkpoint)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rj = Path(run_json) if run_json is not None else ckpt_path.parent / "run.json"
    run_meta = json.loads(rj.read_text()) if rj.is_file() else {}
    cfg = run_meta.get("config") or ck["config"]
    groups = list(run_meta.get("groups") or ck.get("groups") or [])
    m = dict(cfg["model"])
    td = getattr(torch, m.pop("trunk_dtype", "float32"))
    pd = getattr(torch, m.pop("physics_dtype", "float64"))
    td = trunk_dtype or td
    pd = physics_dtype or pd
    rec_dir = m.pop("so3lr_dir", None)
    preset = m.pop("preset", "so3lr-tauri-m-2606")
    for k in ("ff3_init_ckpt", "ff4_init_ckpt", "type"):
        m.pop(k, None)
    m["check_spd"] = True
    sdir = so3lr_dir or rec_dir
    if sdir is not None and Path(sdir).is_dir():
        model = FF4FullEnergy.from_so3lr_dir(
            sdir, groups=groups, trunk_dtype=td, physics_dtype=pd, **m)
    else:
        model = FF4FullEnergy.from_preset(
            preset, groups=groups, trunk_dtype=td, physics_dtype=pd, **m)
    state = ck["model"] if "model" in ck else ck
    own = model.state_dict()
    state = {k: (v.to(own[k].dtype) if k in own and torch.is_tensor(v) else v)
             for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta = {
        "checkpoint": str(ckpt_path),
        "groups": groups,
        "config_model": cfg["model"],
        "ckpt_state": ck.get("state", {}),
        "train_source_commit": run_meta.get("source_commit"),
        "train_experiment_commit": run_meta.get("experiment_commit"),
    }
    return model, meta


def _units(molecule: Tensor, molecule_charge: Tensor,
           charge_units: str) -> tuple[Tensor, Tensor]:
    if charge_units not in CHARGE_UNITS:
        raise ValueError(f"charge_units {charge_units!r} not in {CHARGE_UNITS}")
    if charge_units == "molecule":
        return molecule, molecule_charge
    return torch.zeros_like(molecule), molecule_charge.sum().reshape(1)


def _group_idx(model: FF4FullEnergy, group: str | int | None) -> int:
    if not model.groups:
        return 0
    if group is None:
        return 0
    if isinstance(group, int):
        return group
    return model.groups.index(group)


# -- exact non-periodic reference ---------------------------------------------
class FF4ClusterEnergy(nn.Module):
    """Exact FF-4 total energy of a fixed cluster (positions nm -> kJ/mol).

    Builds the continuous FF-4 batch at every call (all-pairs ``ai < aj``,
    structure-wide 4.5 A edges) and calls the model's own forward, so it is
    identical to :class:`FF4FullEnergy` evaluated on that structure.
    """

    def __init__(self, model: FF4FullEnergy, z: Sequence[int],
                 molecule: Sequence[int], molecule_charge: Sequence[float],
                 *, charge_units: str = "molecule", group: str | int | None = None):
        super().__init__()
        self.model = model
        dev = next(model.parameters()).device
        z_t = torch.as_tensor(z, dtype=torch.long, device=dev)
        mol = torch.as_tensor(molecule, dtype=torch.long, device=dev)
        mq = torch.as_tensor(molecule_charge, dtype=torch.float64, device=dev)
        unit, uq = _units(mol, mq, charge_units)
        n = z_t.shape[0]
        adim = torch.zeros(n, dtype=torch.long, device=dev)
        layout = ff2_batching.dimer_layout(adim, 1)
        self.static = {
            "z": z_t, "monomer": unit, "monomer_charge": uq,
            "atom_dimer": adim, "ai": layout["pol_k"], "aj": layout["pol_l"],
            "pair_dimer": layout["pol_dimer"], "n": 1,
            "group_idx": torch.tensor([_group_idx(model, group)], device=dev),
            "edges_r_cut": float(model.r_cut_topo),
            **layout,
        }

    def batch(self, R_ang: Tensor) -> dict:
        b = dict(self.static)
        ai, aj = b["ai"], b["aj"]
        d = (R_ang[aj].detach() - R_ang[ai].detach()).norm(dim=-1)
        near = torch.nonzero(d < self.model.r_cut_topo, as_tuple=True)[0]
        s, t = ai[near], aj[near]
        b["edges"] = torch.stack([torch.cat([s, t]), torch.cat([t, s])])
        b["pair_near_idx"] = near
        b["R"] = R_ang
        return b

    def forward_ev(self, R_ang: Tensor) -> dict:
        return self.model(self.batch(R_ang), exact_2nd_order=False)

    def forward(self, positions_nm: Tensor) -> Tensor:
        R = positions_nm.to(torch.float64) * NM2ANG
        return self.forward_ev(R)["energy"].sum() * EV2KJ

    def energy_forces(self, positions_nm: Tensor) -> tuple[Tensor, Tensor]:
        x = positions_nm.detach().to(torch.float64).requires_grad_(True)
        e = self(x)
        (g,) = torch.autograd.grad(e, x)
        return e.detach(), -g


# -- neighbor lists -----------------------------------------------------------
class NearFarPairs:
    """Skin-buffered half neighbor list at ``r_cut + skin`` split into near
    (topology/trunk) and far pairs at every rebuild, each padded to a static
    capacity.  Lengths in Angstrom; ``shift`` in lattice units.

    Rebuild rule: max atom displacement since the last build exceeds half the
    available margin (exact affine NPT criterion when the box changes).

    Capacities are sized ``capacity_factor`` above the first build; a later
    overflow regrows by ``regrow_factor`` (larger), because every capacity
    change is a new static shape and so a full recompile of a compiled engine.
    ``n_regrows`` counts them.
    """

    def __init__(self, r_cut: float, r_topo: float, skin: float,
                 capacity_factor: float = 1.2, r_outer: float | None = None,
                 regrow_factor: float = 1.2):
        if r_cut < r_topo:
            raise ValueError("r_cut must be >= r_topo")
        if r_outer is not None and not (r_topo < r_outer < r_cut):
            raise ValueError("need r_topo < r_outer < r_cut")
        # pairs whose list distance is >= r_outer + skin stay beyond r_outer
        # until the next rebuild: they form the point-multipole ``outer`` group
        self.r_outer = None if r_outer is None else float(r_outer)
        self.outer_cap = 0
        self.outer: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        self.r_cut = float(r_cut)
        self.r_topo = float(r_topo)
        self.skin = float(skin)
        self.r_list = self.r_cut + self.skin
        self.capacity_factor = float(capacity_factor)
        self.regrow_factor = max(float(regrow_factor), self.capacity_factor)
        self.n_regrows = 0
        self.near_cap = 0
        self.far_cap = 0
        self.n_rebuilds = 0
        self._ref_pos: Tensor | None = None
        self._ref_cell: Tensor | None = None
        self._ref_inv: Tensor | None = None
        self._ref_frac: Tensor | None = None
        self.near: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        self.far: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        self.stats: dict = {}

    def needs_rebuild(self, pos: Tensor, cell: Tensor | None) -> bool:
        if self._ref_pos is None or self.skin == 0.0:
            return True
        if (cell is None) != (self._ref_cell is None):
            return True
        if cell is not None:
            cd = cell.detach()
            if float((cd - self._ref_cell).abs().max()) > 1e-12:
                F = self._ref_inv @ cd
                s_min = float(torch.linalg.svdvals(F).min())
                margin = min(s_min * self.r_list - self.r_cut, self.skin) - 1e-9
                if margin <= 0.0:
                    return True
                delta = pos.detach() - self._ref_frac @ cd
                return float((delta * delta).sum(-1).max()) > (0.5 * margin) ** 2
        d2 = ((pos.detach() - self._ref_pos) ** 2).sum(-1).max()
        return float(d2) > (0.5 * self.skin) ** 2

    def _pad(self, ai, aj, sh, cap, n_atoms):
        n = ai.shape[0]
        pad = cap - n
        dev = ai.device
        pidx = torch.arange(pad, device=dev) % max(n_atoms, 1)
        return (torch.cat([ai, pidx]), torch.cat([aj, pidx]),
                torch.cat([sh, sh.new_zeros((pad, 3))]),
                torch.cat([torch.ones(n, dtype=torch.bool, device=dev),
                           torch.zeros(pad, dtype=torch.bool, device=dev)]))

    def update(self, pos: Tensor, cell: Tensor | None, force: bool = False):
        if not force and not self.needs_rebuild(pos, cell):
            return self.near, self.far, False
        pd_ = pos.detach()
        cd = None if cell is None else cell.detach()
        ai, aj, sh = _build_cell_list(pd_, cd, self.r_list)
        d = pd_[aj] - pd_[ai]
        if cd is not None:
            d = d + sh.to(pd_.dtype) @ cd
        r = d.norm(dim=-1)
        is_near = r < (self.r_topo + self.skin)
        n_near = int(is_near.sum())
        n_far = int(ai.shape[0]) - n_near
        first = self.n_rebuilds == 0
        cf = self.capacity_factor if first else self.regrow_factor

        def grow(n, cap):
            if n <= cap:
                return cap
            if not first:
                self.n_regrows += 1
            # relative fluctuation ~ 1/sqrt(n): small boxes need a wider margin
            # rounded to a multiple of 32: aligned rows for vectorized kernels
            # (Inductor's Triton GEMM templates fault on misaligned shapes)
            c = int(math.ceil(n * cf + 4.0 * math.sqrt(n))) + 8
            return -(-c // 32) * 32

        self.near_cap = grow(n_near, self.near_cap)
        if self.r_outer is None:
            self.far_cap = grow(n_far, self.far_cap)
        n_atoms = pd_.shape[0]
        self.near = self._pad(ai[is_near], aj[is_near], sh[is_near], self.near_cap, n_atoms)
        far = ~is_near
        n_outer = 0
        if self.r_outer is not None:
            is_outer = far & (r >= self.r_outer + self.skin)
            far = far & ~is_outer
            n_outer = int(is_outer.sum())
            n_far = n_far - n_outer
            self.far_cap = grow(n_far, self.far_cap)
            self.outer_cap = grow(n_outer, self.outer_cap)
            self.outer = self._pad(ai[is_outer], aj[is_outer], sh[is_outer],
                                   self.outer_cap, n_atoms)
        self.far = self._pad(ai[far], aj[far], sh[far], self.far_cap, n_atoms)
        self._ref_pos = pd_.clone()
        if cd is not None:
            self._ref_cell = cd.clone()
            self._ref_inv = torch.linalg.inv(cd)
            self._ref_frac = pd_ @ self._ref_inv
        else:
            self._ref_cell = self._ref_inv = self._ref_frac = None
        self.n_rebuilds += 1
        self.stats = {"n_near": n_near, "n_far": n_far,
                      "near_cap": self.near_cap, "far_cap": self.far_cap,
                      "n_regrows": self.n_regrows}
        if self.r_outer is not None:
            self.stats.update(n_outer=n_outer, outer_cap=self.outer_cap)
        return self.near, self.far, True


# -- periodic / linear-scaling engine ------------------------------------------
def _cg(matvec, b: Tensor, x0: Tensor, n_iter: int) -> Tensor:
    x = x0
    r = b - matvec(x)
    d = r
    rr = (r * r).sum()
    tiny = torch.finfo(b.dtype).tiny
    for _ in range(n_iter):
        ad = matvec(d)
        step = rr / (d * ad).sum().clamp_min(tiny)
        x = x + step * d
        r = r - step * ad
        rr_new = (r * r).sum()
        d = r + (rr_new / rr.clamp_min(tiny)) * d
        rr = rr_new
    return x


class FF4PeriodicEnergy(nn.Module):
    """Linear-scaling FF-4 energy for periodic boxes (or large clusters).

    Parameters
    ----------
    model : FF4FullEnergy
    z, molecule, molecule_charge
        Atomic numbers, 0-based molecule index per atom, formal molecule charges.
    cell_nm : (3, 3) tensor, optional
        Initial box (rows = box vectors, nm).  ``None``: non-periodic.
    r_cut : float
        Real-space cutoff (Angstrom) for all pair physics.  Non-periodic mode
        with ``r_cut`` above the cluster diameter reproduces FF-4 exactly.
    skin : float
        Verlet skin (Angstrom).
    accuracy : float
        SPME tuning target when ``elst_alpha``/``elst_mesh`` are not given.
    pol_cg_iters : int
        Fixed CG iterations per step (warm-started from the previous step).
    disp_pme : bool
        Periodic dispersion by low-rank PME (else homogeneous tail only).
    """

    def __init__(
        self,
        model: FF4FullEnergy,
        z: Sequence[int],
        molecule: Sequence[int],
        molecule_charge: Sequence[float],
        *,
        cell_nm: Tensor | None = None,
        charge_units: str = "molecule",
        group: str | int | None = None,
        r_cut: float = 9.0,
        skin: float = 1.0,
        accuracy: float = 1e-6,
        elst_alpha: float | None = None,
        elst_mesh: tuple[int, int, int] | None = None,
        elst_order: int = 6,
        disp_pme: bool = True,
        disp_rank: int = 4,
        disp_order: int = 4,
        c8_tail: bool = True,
        pol_cg_iters: int = 12,
        pol_warm_start: bool = True,
        capacity_factor: float = 1.2,
        regrow_factor: float = 1.2,
        far_dtype: torch.dtype | None = None,
        near_dtype: torch.dtype | None = None,
        pol_predictor: int = 0,
        far_chunks: int = 1,
        cuda_graph: bool = False,
        checkpoint_front: bool = False,
        r_outer: float | None = None,
        outer_width: float = 1.0,
    ):
        super().__init__()
        self.model = model
        self.far_dtype = far_dtype or model.physics_dtype
        if self.far_dtype == model.physics_dtype:
            far_model = model
        else:  # shallow view: shares every parameter/buffer, kernels in far_dtype
            far_model = copy.copy(model)
            far_model.physics_dtype = self.far_dtype
        object.__setattr__(self, "_far_model", far_model)
        # near-pair physics kernels (geometry, Ewald subtraction, masks and sums
        # stay in physics_dtype, as for far pairs)
        self.near_dtype = near_dtype or model.physics_dtype
        # pair-symmetric trunk filters once per pair (exact; see SO3LRTrunk)
        self.mirrored_trunk = True
        # first edge-MLP layers of the topology head / adapter split per node
        self.split_edge_linear = True
        # trunk and adapter layers on undirected near pairs (ff4-full 32939870
        # forward_undirected): symmetric edge work once per pair, no 2E concat
        self.undirected_front = True
        # trunk charge head as trained (ff4-full Wave F/G): local SO3LR charges
        # for so3lr_q_local, none at all for topo_bond_flow
        self._trunk_q = {"local_q": bool(getattr(model, "_local_q", False)),
                         "compute_q": bool(getattr(model, "_use_q_so3lr", True))}
        # far pairs evaluated in this many checkpointed slices (memory for large
        # boxes; 1 = one group, no recompute)
        self.far_chunks = int(far_chunks)
        # compiled step (forward + force backward + CG) replayed as one CUDA
        # graph; pair buffers are capacity-padded, so the graph is re-captured
        # only when a capacity (and thus the compiled graph) changes
        self.cuda_graph = bool(cuda_graph)
        # recompute trunk layers, topology head and adapter layers in backward
        # (memory for large boxes)
        self.checkpoint_front = bool(checkpoint_front)
        self._graph = None
        self._graph_key = None
        self.n_graph_captures = 0
        if self.near_dtype == model.physics_dtype:
            near_model = model
        elif self.near_dtype == self.far_dtype:
            near_model = far_model
        else:
            near_model = copy.copy(model)
            near_model.physics_dtype = self.near_dtype
        object.__setattr__(self, "_near_model", near_model)
        # outer shell (r > r_outer): point multipoles, no exchange/CT/ZBL;
        # [r_outer - outer_width, r_outer] blends damped -> point (C2 switch)
        self.r_outer = None if r_outer is None else float(r_outer)
        self.outer_width = float(outer_width)
        if self.r_outer is not None:
            if self.r_outer - self.outer_width < model.r_cut_topo:
                raise ValueError("r_outer - outer_width must be >= the topology cutoff")
            pt = copy.copy(far_model)
            pt.kernel_mode = "point"
            pt.use_exch = pt.use_ct = pt.use_nlh = False
        else:
            pt = None
        object.__setattr__(self, "_point_model", pt)
        dev = next(model.parameters()).device
        self.register_buffer("z", torch.as_tensor(z, dtype=torch.long, device=dev))
        mol = torch.as_tensor(molecule, dtype=torch.long, device=dev)
        mq = torch.as_tensor(molecule_charge, dtype=torch.float64, device=dev)
        unit, uq = _units(mol, mq, charge_units)
        self.register_buffer("unit", unit)
        self.register_buffer("unit_charge", uq)
        self.charge_units = charge_units
        self.group = _group_idx(model, group)
        self.pbc = cell_nm is not None
        self.r_cut = float(r_cut)
        self.skin = float(skin)
        self.pol_cg_iters = int(pol_cg_iters)
        self.pol_warm_start = bool(pol_warm_start)
        self.c8_tail = bool(c8_tail) and self.pbc
        self.pairs = NearFarPairs(self.r_cut, model.r_cut_topo, self.skin,
                                  capacity_factor, r_outer=self.r_outer,
                                  regrow_factor=regrow_factor)
        self._w_prev: Tensor | None = None
        self._w_hist: list[Tensor] = []
        self.pol_predictor = int(pol_predictor)
        self._compiled_core = None
        self._cudagraphs = False
        self._warm = False
        self.last_cg_rel_residual = torch.zeros(())
        self.elst_pme: MultipolePME | None = None
        self.disp_pme: DispersionPME | None = None
        if self.pbc:
            cell_b = cell_nm.detach().to(torch.float64).to(dev) * NM2ANG * ANG2BOHR
            rc_b = self.r_cut * ANG2BOHR
            if elst_alpha is None or elst_mesh is None:
                mp = tune_multipole_pme(cell_b, cutoff=rc_b, accuracy=accuracy,
                                        max_rank=2, order=elst_order)
                elst_alpha = mp.alpha if elst_alpha is None else elst_alpha
                elst_mesh = mp.ns_mesh if elst_mesh is None else elst_mesh
            self.elst_pme = MultipolePME(alpha=elst_alpha, ns_mesh=elst_mesh,
                                         order=elst_order).to(dev)
            if disp_pme:
                dp = tune_dispersion_pme(cell_b, cutoff=rc_b,
                                         accuracy=max(accuracy * 10.0, 1e-6),
                                         order=disp_order, rank=disp_rank)
                self.disp_pme = DispersionPME(alpha=dp.alpha, ns_mesh=dp.ns_mesh,
                                              order=disp_order, rank=disp_rank,
                                              mode="chebyshev_nystrom").to(dev)

    # -- configuration summary --
    def describe(self) -> dict:
        out = {"pbc": self.pbc, "r_cut_ang": self.r_cut, "skin_ang": self.skin,
               "charge_units": self.charge_units, "group": self.group,
               "pol_cg_iters": self.pol_cg_iters, "pol_warm_start": self.pol_warm_start,
               "pol_predictor": self.pol_predictor,
               "c8_tail": self.c8_tail, "far_dtype": str(self.far_dtype),
               "near_dtype": str(self.near_dtype), "far_chunks": self.far_chunks,
               "cuda_graph": self.cuda_graph, "undirected_front": self.undirected_front,
               "checkpoint_front": self.checkpoint_front, "n_graph_captures": self.n_graph_captures,
               "r_outer_ang": self.r_outer, "outer_width_ang": self.outer_width,
               "physics_dtype": str(self.model.physics_dtype),
               "qeq_prior": self.model.qeq.prior, "qeq_signed_eta": self.model.qeq.signed_eta,
               **self._trunk_q, **self.pairs.stats}
        if self.elst_pme is not None:
            out["elst_alpha_bohr"] = self.elst_pme.alpha
            out["elst_mesh"] = list(self.elst_pme.ns_mesh)
            out["elst_order"] = self.elst_pme.order
        if self.disp_pme is not None:
            out["disp_alpha_bohr"] = self.disp_pme.alpha
            out["disp_mesh"] = list(self.disp_pme.ns_mesh)
        return out

    def _pair_vec(self, R: Tensor, cell: Tensor | None, buf) -> Tensor:
        ai, aj, sh, mk = buf
        d = R[aj] - R[ai]
        if cell is not None:
            d = d + sh.to(R.dtype) @ cell
        far = torch.zeros_like(d)
        far[:, 0] = FAR_VEC_ANG
        return torch.where(mk[:, None], d, far)

    def components(self, R: Tensor, cell: Tensor | None, near, far, w0: Tensor,
                   timer=None, outer=None) -> dict[str, Tensor]:
        """FF-4 energy components (kcal/mol, float64) at ``R`` (Angstrom).

        ``cell`` in Angstrom (rows) or ``None``; ``near``/``far`` are padded
        ``(ai, aj, shift, mask)`` buffers; ``w0`` (N, 3) is the CG start
        (previous solution or zeros).  Pure function of its inputs (no state is
        mutated), with static shapes, so it compiles as one graph.
        """
        m = self.model
        pd = m.physics_dtype
        z = self.z
        tick = timer if timer is not None else (lambda name: None)
        ai_n, aj_n, _, mk_n = near
        d_n, x, h, q, topo_p, at = self._front(R, cell, near, tick)

        # ---- real-space pairs: near (physics dtype, topology-screened) and
        # far (``far_dtype`` kernels, s = 1); geometry, Ewald and sums in pd ----
        R_b = R.to(pd) * ANG2BOHR
        cell_b = None if cell is None else cell.to(pd) * ANG2BOHR
        n_near = ai_n.shape[0]
        r_bn, rhat_n = K.safe_unit(d_n.to(pd) * ANG2BOHR)
        r_an = r_bn * BOHR2ANG
        # hard real-space cutoff: the pair set must not depend on when the
        # skin list was built (pairs in [r_cut, r_cut + skin] are dropped)
        w_n = (mk_n & (r_an.detach() < self.r_cut)).to(pd)
        fsw = smooth_switch(r_an, m.r_on_topo, m.r_cut_topo).to(pd)
        near_idx = torch.arange(n_near, device=z.device)

        def screen(logits):
            return m._apply_screen(near_idx, fsw, topo_p, logits, n_near, pd)

        s_elst = screen(m.screen_elst_logits) if m.elst_screen == "topo" else None
        s_exch = screen(m.screen_exch_logits)
        s_ct = screen(m.screen_ct_logits)
        g_pol = screen(m.screen_pol_logits)

        ai_f, aj_f, _, mk_f = far
        d_f = self._pair_vec(R, cell, far)
        r_bf, rhat_f = K.safe_unit(d_f.to(pd) * ANG2BOHR)
        r_af = r_bf * BOHR2ANG
        w_f = (mk_f & (r_af.detach() < self.r_cut)).to(pd)
        tick("pair_geometry")

        fac = (self.disp_pme.factors(at["alpha_iso"].to(pd), at["eta"].to(pd))
               if (self.pbc and self.disp_pme is not None) else None)
        kn = self.near_dtype
        kd = self.far_dtype
        at_f = at if kd == pd else {k: v.to(kd) for k, v in at.items()}
        at_n = at if kn == pd else (at_f if kn == kd else
                                    {k: v.to(kn) for k, v in at.items()})

        def cast(s):
            return None if s is None else s.to(kn)

        gn = self._pair_group(self._near_model, at, at_n, ai_n, aj_n, r_bn, rhat_n,
                              r_an, w_n, cast(s_elst), cast(s_exch), cast(s_ct),
                              cast(g_pol), fac)
        tick("near_pairs")
        mf = self._far_model
        one = torch.ones(1, dtype=kd, device=z.device)
        if self.r_outer is None and self.far_chunks > 1:
            gf = self._pair_group_chunked(mf, at, at_f, ai_f, aj_f, r_bf, rhat_f, r_af,
                                          w_f, one, fac)
        elif self.r_outer is None:
            gf = self._pair_group(mf, at, at_f, ai_f, aj_f, r_bf, rhat_f, r_af, w_f,
                                  None, one, one, one, fac)
        else:  # mid shell: damped * S + point * (1 - S); S = 1 below r_outer - width
            s_o = smooth_switch(r_af, self.r_outer - self.outer_width,
                                self.r_outer).to(pd)
            gd = self._pair_group(mf, at, at_f, ai_f, aj_f, r_bf, rhat_f, r_af,
                                  w_f * s_o, None, one, one, one, fac)
            gp = self._pair_group(self._point_model, at, at_f, ai_f, aj_f, r_bf,
                                  rhat_f, r_af, w_f * (1.0 - s_o), None, one, one,
                                  one, fac)
            gf = {k: gd[k] + gp[k] for k in gd}
        tick("far_pairs")
        groups = [gn, gf]
        ais, ajs, rhats = [ai_n, ai_f], [aj_n, aj_f], [rhat_n, rhat_f]
        if self.r_outer is not None:
            ai_o, aj_o, _, mk_o = outer
            d_o = self._pair_vec(R, cell, outer)
            r_bo, rhat_o = K.safe_unit(d_o.to(pd) * ANG2BOHR)
            r_ao = r_bo * BOHR2ANG
            w_o = (mk_o & (r_ao.detach() < self.r_cut)).to(pd)
            groups.append(self._pair_group(self._point_model, at, at_f, ai_o, aj_o,
                                           r_bo, rhat_o, r_ao, w_o, None, one, one,
                                           one, fac))
            ais.append(ai_o)
            ajs.append(aj_o)
            rhats.append(rhat_o)
            tick("outer_pairs")
        elst = sum(g["elst"] for g in groups)
        exch = sum(g["exch"] for g in groups)
        ct = sum(g["ct"] for g in groups)
        nlh = sum(g["nlh"] for g in groups)
        disp = sum(g["disp"] for g in groups)
        field = sum(g["field"] for g in groups)
        q_p, mu_p, th_p = at["q"], at["mu"], at["th"]
        ai = torch.cat(ais)
        aj = torch.cat(ajs)
        rhat = torch.cat(rhats)
        l33 = torch.cat([g["l33"] for g in groups])
        l53 = torch.cat([g["l53"] for g in groups])

        # reciprocal space
        state: SPMEState | None = None
        if self.pbc:
            e_rec, f_rec, state = self.elst_pme.reciprocal_energy_and_field(
                R_b, cell_b, q_p, mu_p, th_p)
            if m.use_elst:
                elst = elst + e_rec
            if m.use_pol:
                field = field + f_rec
            if self.disp_pme is not None:
                disp = disp + self.disp_pme.reciprocal_energy(R_b, cell_b, fac)
            vol = torch.abs(torch.linalg.det(cell_b))
            if self.disp_pme is None:
                c_g = at["alpha_iso"].to(pd) * torch.sqrt(at["eta"].to(pd))
                disp = disp + homogeneous_tail_correction(
                    vol, self.r_cut * ANG2BOHR, c_g.sum() ** 2)
            if self.c8_tail:
                disp = disp + self._c8_tail(at, vol, pd)
        tick("reciprocal")

        # polarization: sparse real space + SPME dipole matvec, CG
        if m.use_pol:
            S = at["sqrt_alpha"]
            iso = not m.alpha_anisotropy
            s_iso = S[:, 0, 0]
            rhs = s_iso[:, None] * field if iso else physics._mat_vec(S, field)
            with torch.no_grad():
                w_star, cg_res = self._solve(
                    S.detach(), s_iso.detach(), iso, rhs.detach(), ai, aj,
                    rhat.detach(), l33.detach(), l53.detach(), state, w0)
            p = s_iso[:, None] * w_star if iso else physics._mat_vec(S, w_star)
            pk, pl = p[ai], p[aj]
            e_pp = (l33 * (pk * pl).sum(-1)
                    - 3.0 * l53 * (pk * rhat).sum(-1) * (pl * rhat).sum(-1)).sum()
            pol = 0.5 * (w_star * w_star).sum() - (p * field).sum() + e_pp
            if self.pbc:
                pol = pol + self.elst_pme.reciprocal_dipole_energy(p, state)
            p_ind = p.detach()
        else:
            pol = R_b.new_zeros(())
            p_ind = torch.zeros_like(R_b)
            w_star, cg_res = torch.zeros_like(R_b), R_b.new_zeros(())
        tick("polarization")

        out = {
            "elst": elst * H2KCAL, "exch": exch * H2KCAL, "ct": ct * H2KCAL,
            "pol": pol * H2KCAL, "disp": disp * H2KCAL, "nlh": nlh,
        }
        # per-atom residual + element shift (eV)
        e_res = R_b.new_zeros(())
        if m.phi is not None:
            phi_in = torch.cat([x, h, q.to(m.trunk_dtype)[:, None]], dim=-1)
            e_res = e_res + m.phi(phi_in)[:, self.group].to(torch.float64).sum()
        if m.shift is not None:
            e_res = e_res + m.shift.shift[self.group, z].sum()
        out["residual_ev"] = e_res
        out["q"] = q.detach()
        out["w_star"] = w_star.detach()
        out["cg_res"] = cg_res
        # total dipole (e bohr) of the given (unwrapped) coordinates
        out["dipole_au"] = (q_p.detach()[:, None] * R_b.detach()
                            + mu_p.detach() + p_ind).sum(0)
        tick("residual")
        return out


    def _front(self, R: Tensor, cell: Tensor | None, near, tick):
        """Near-pair geometry, SO3LR trunk, topology head, adapter and atom
        properties: ``(d_n, x, h, q, topo_p, at)``."""
        m = self.model
        td, pd = m.trunk_dtype, m.physics_dtype
        z = self.z
        unit, uq = self.unit, self.unit_charge
        ai_n, aj_n, _, mk_n = near
        d_n = self._pair_vec(R, cell, near)  # (Pn, 3) Angstrom, float64
        d_n_t = d_n.to(td)
        src = torch.cat([ai_n, aj_n])
        dst = torch.cat([aj_n, ai_n])
        edges = torch.stack([src, dst])
        if m.use_charge_embed:
            q_trunk, num_unp = uq, None
        else:
            z_sum = unit.new_zeros(uq.shape, dtype=torch.long).index_add(0, unit, z)
            num_unp = (z_sum - uq.round().long()) & 1
            q_trunk = torch.zeros_like(uq)
        R_td = R.to(td)
        if self.undirected_front:
            x, ev, q_so3lr = m.so3lr_trunk.forward_undirected(
                z, R_td, ai_n, aj_n, unit, q_trunk, num_unp, edge_vec_u=d_n_t,
                checkpoint_layers=self.checkpoint_front, **self._trunk_q)
        else:
            x, ev, q_so3lr = m.so3lr_trunk(z, R_td, edges, unit, q_trunk, num_unp,
                                           edge_vec=torch.cat([d_n_t, -d_n_t]),
                                           mirrored_edges=self.mirrored_trunk,
                                           checkpoint_layers=self.checkpoint_front,
                                           **self._trunk_q)
        tick("trunk")

        U_ev, T_ev = ev_cartesian(ev, m.so3lr_trunk.degrees)
        w_msg = m._msg_weights_vec(td)
        r2_u = (d_n_t * d_n_t).sum(-1)
        r_u = torch.sqrt(r2_u + 1e-30)
        rt_len_u = torch.sqrt(r2_u + EPS_R**2)
        rt_u = d_n_t / rt_len_u[:, None]
        topo = functools.partial(m.topo_head, U=U_ev, T=T_ev,
                                 split_linear=self.split_edge_linear)
        if self.checkpoint_front:
            _, topo_p = checkpoint(topo, x, ev, R_td, ai_n, aj_n, rt_len=rt_len_u,
                                   rt=rt_u, use_reentrant=False)
        else:
            _, topo_p = topo(x, ev, R_td, ai_n, aj_n, rt_len=rt_len_u, rt=rt_u)
        fc_u = f_cut(r_u, m.r_cut_topo)
        rbf_u = m.adapter.rbf(rt_len_u)
        ew_u = fc_u * (topo_p * w_msg[None, :]).sum(-1)
        edge_w = torch.cat([ew_u, ew_u])
        rbf_e = torch.cat([rbf_u, rbf_u])
        rt_e = torch.cat([rt_u, -rt_u])
        h, u, Q_ten = m.adapter.project(x, ev, U=U_ev, T=T_ev)
        for layer in m.adapter.layers:
            if self.undirected_front:
                fwd = layer.forward_undirected
                h, u, Q_ten = (checkpoint(fwd, h, u, Q_ten, ai_n, aj_n, rt_u, rbf_u, ew_u,
                                          use_reentrant=False)
                               if self.checkpoint_front else
                               fwd(h, u, Q_ten, ai_n, aj_n, rt_u, rbf_u, ew_u))
            elif self.checkpoint_front:
                h, u, Q_ten = checkpoint(layer, h, u, Q_ten, src, dst, rt_e, rbf_e,
                                         edge_w, split_linear=self.split_edge_linear,
                                         use_reentrant=False)
            else:
                h, u, Q_ten = layer(h, u, Q_ten, src, dst, rt_e, rbf_e, edge_w,
                                    split_linear=self.split_edge_linear)
        cn = torch.zeros(z.shape[0], dtype=pd, device=z.device).index_add(
            0, src, edge_w.to(pd))
        if m.qeq.prior == "topo_bond_flow":
            # Wave G: covalent bond flux over the (undirected) near pairs, gated
            # by the 1-2 topology probability as in FF4FullEnergy; padded slots
            # lie beyond r_cut_topo, so fc_u = 0 and they carry no flow.
            q, _, _ = m.qeq(z, h, unit, uq, q_prior=q_so3lr, edge_i=ai_n, edge_j=aj_n,
                            edge_rbf=rbf_u, edge_gate=fc_u * topo_p[:, 0] ** 2)
        else:
            q, _, _ = m.qeq(z, h, unit, uq, q_prior=q_so3lr)
        at = m._properties(z, h, u, Q_ten, q, cn)
        tick("topo_adapter_props")
        return d_n, x, h, q, topo_p, at

    _GROUP_KEYS = ("elst", "exch", "ct", "nlh", "disp", "field", "l33", "l53")

    def _pair_group_chunked(self, mv, at, at_k, ai, aj, r_b, rhat, r_ang, w, one, fac):
        """:meth:`_pair_group` of an unscreened (far) group over ``far_chunks``
        slices, each under activation checkpointing: only the slice inputs are
        saved, and the backward recomputes one slice at a time.  Same result;
        peak memory of the group / ``far_chunks`` for one extra forward."""

        keys = self._GROUP_KEYS

        def run(ai_c, aj_c, r_c, rh_c, ra_c, w_c):
            g = self._pair_group(mv, at, at_k, ai_c, aj_c, r_c, rh_c, ra_c, w_c,
                                 None, one, one, one, fac)
            return tuple(g[k] for k in keys)

        parts = [checkpoint(run, *c, use_reentrant=False)
                 for c in zip(*(torch.tensor_split(t, self.far_chunks)
                                for t in (ai, aj, r_b, rhat, r_ang, w)))]
        out = {k: sum(p[i] for p in parts) for i, k in enumerate(keys[:6])}
        out["l33"] = torch.cat([p[6] for p in parts])
        out["l53"] = torch.cat([p[7] for p in parts])
        return out

    def _pair_group(self, mv, at, at_k, ai, aj, r_b, rhat, r_ang, w,
                    s_elst, s_exch, s_ct, g_pol, fac):
        """Pair physics of one group.  Kernels run in ``mv.physics_dtype`` on
        ``at_k``; Ewald subtractions, masks and reductions in float64 on ``at``."""
        m = self.model
        pd = m.physics_dtype
        kd = mv.physics_dtype
        z = self.z
        zf_k = z.to(kd)
        r_k, rhat_k, ra_k = r_b.to(kd), rhat.to(kd), r_ang.to(kd)
        q_p, mu_p, th_p = at["q"], at["mu"], at["th"]
        out = {}
        boys = ewald_boys_erf(r_b, self.elst_pme.alpha) if self.pbc else None
        if m.use_elst:
            e = mv._block_elst(r_k, rhat_k, z, zf_k, ai, aj, s_elst, at_k["n_act"],
                               at_k["beta"], at_k["q"], at_k["shell_M"],
                               at_k["shell_T"], at_k["shell_b"]).to(pd)
            if self.pbc:
                e = e - multipole_pair_energy(r_b, rhat, q_p[ai], mu_p[ai], th_p[ai],
                                              q_p[aj], mu_p[aj], th_p[aj], boys)
            out["elst"] = (e * w).sum()
        else:
            out["elst"] = r_b.new_zeros(())
        ex, ctp, di, nl = mv._block_sr(
            r_k, rhat_k, ra_k, z, zf_k, ai, aj, s_exch, s_ct, at_k["A"], at_k["B"],
            at_k["D"], at_k["C"], at_k["eta_B"], at_k["vecs"], at_k["tens"],
            at_k["alpha_iso"], at_k["eta"])
        di = di.to(pd)
        if fac is not None:
            di = di + self.disp_pme.real_space_correction(r_b, fac, ai, aj)
        out["exch"] = (ex.to(pd) * w).sum()
        out["ct"] = (ctp.to(pd) * w).sum()
        out["nlh"] = (nl.to(pd) * w).sum()
        out["disp"] = (di * w).sum()
        if m.use_pol:
            f = mv._block_pol_field(
                r_k, rhat_k, z, zf_k, ai, aj, g_pol, at_k["beta_pol"], at_k["n_act"],
                at_k["beta"], at_k["q"], at_k["mu"], at_k["th"], at_k["shell_M"],
                at_k["shell_T"], at_k["shell_b"]).to(pd)
            if self.pbc:
                f_i = multipole_pair_field(r_b, -rhat, q_p[aj], mu_p[aj], th_p[aj], boys)
                f_j = multipole_pair_field(r_b, rhat, q_p[ai], mu_p[ai], th_p[ai], boys)
                f = f - torch.stack([f_i, f_j], 1)
            f = f * w[:, None, None]
            out["field"] = (r_b.new_zeros((z.shape[0], 3)).index_add(0, ai, f[:, 0])
                            .index_add(0, aj, f[:, 1]))
            bp = at_k["beta_pol"]
            lam = physics._two(bp[ai], bp[aj], r_k, K.DIPOLE_T, mv.kernel_mode).to(pd)
            l33, l53 = lam[:, 0], lam[:, 1]
            if self.pbc:
                e33, e53 = dipole_tensor_coeffs(r_b, boys)
                l33, l53 = l33 - e33, l53 - e53
            out["l33"], out["l53"] = l33 * w, l53 * w
        else:
            out["field"] = r_b.new_zeros((z.shape[0], 3))
            out["l33"] = out["l53"] = r_b.new_zeros(r_b.shape)
        return out

    def _c8_tail(self, at, volume, pd):
        m = self.model
        z = self.z
        af = m.alpha_free[z].to(pd)
        r42 = m.r42[z].to(pd)
        a_iso, eta_v = at["alpha_iso"].to(pd), at["eta"].to(pd)
        scale = math.sqrt(3.0) * r42 * ((a_iso + 1e-6) / (af + 1e-6)) ** (1.0 / 3.0)
        fac = (self.disp_pme.factors(a_iso, eta_v) if self.disp_pme is not None
               else (a_iso * torch.sqrt(eta_v))[:, None])
        c8_vec = (scale[:, None] * fac).sum(0)
        dg = m.dispersion_globals()
        return homogeneous_tail_correction(
            volume=volume, r_cut=self.r_cut * ANG2BOHR,
            c6_sum=torch.zeros((), dtype=pd, device=volume.device),
            c8_sum=(c8_vec * c8_vec).sum(), s8=dg["s8"].to(pd))

    def _solve(self, S, s_iso, iso, rhs, ai, aj, rhat, l33, l53, state, w0):
        st = None
        if state is not None:
            st = SPMEState(ns_mesh=state.ns_mesh, order=state.order,
                           volume=state.volume.detach(),
                           jacobian=state.jacobian.detach(),
                           flat_idx=state.flat_idx, w0=state.w0.detach(),
                           w1=state.w1.detach(), w2=None,
                           k_kernel=state.k_kernel.detach())

        def apply_S(v):
            return s_iso[:, None] * v if iso else physics._mat_vec(S, v)

        def matvec(v):
            pv = apply_S(v)
            pk, pl = pv[ai], pv[aj]
            tk = l33[:, None] * pl - (3.0 * l53 * (pl * rhat).sum(-1))[:, None] * rhat
            tl = l33[:, None] * pk - (3.0 * l53 * (pk * rhat).sum(-1))[:, None] * rhat
            tp = pv.new_zeros(pv.shape).index_add(0, ai, tk).index_add(0, aj, tl)
            if st is not None:
                tp = tp + self.elst_pme.reciprocal_dipole_matvec(pv, st)
            return v + apply_S(tp)

        w_star = _cg(matvec, rhs, w0.to(rhs.dtype), self.pol_cg_iters)
        res = rhs - matvec(w_star)
        rel = res.norm() / rhs.norm().clamp_min(1e-300)
        return w_star, rel

    def _core(self, R, cell, near, far, w0, outer=None):
        c = self.components(R, cell, near, far, w0, outer=outer)
        phys_kcal = c["elst"] + c["exch"] + c["ct"] + c["pol"] + c["disp"] + c["nlh"]
        c["physics_kcal"] = phys_kcal
        c["energy_ev"] = phys_kcal * EV_PER_KCAL + c["residual_ev"]
        return c

    def compile(self, **options) -> "FF4PeriodicEnergy":
        """Compile the per-step core (``fullgraph``, static shapes: the padded
        neighbor capacities only change on a capacity overflow).  Kernel tables
        are built by one eager call first."""
        opts = {"fullgraph": True, "dynamic": False, **options}
        self._cudagraphs = opts.get("mode") in ("reduce-overhead", "max-autotune")
        self._compiled_core = torch.compile(self._core, **opts)
        return self

    def energy_ev_parts(self, R: Tensor, cell: Tensor | None, timer=None) -> dict:
        near, far, rebuilt = self.pairs.update(R, cell)
        w0 = self._cg_guess(R)
        if timer is not None or self._compiled_core is None or not self._warm:
            with torch.backends.opt_einsum.flags(enabled=False):
                c = self.components(R, cell, near, far, w0, timer=timer,
                                    outer=self.pairs.outer)
            phys_kcal = (c["elst"] + c["exch"] + c["ct"] + c["pol"] + c["disp"]
                         + c["nlh"])
            c["physics_kcal"] = phys_kcal
            c["energy_ev"] = phys_kcal * EV_PER_KCAL + c["residual_ev"]
            self._warm = True
        else:
            if self._cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.backends.opt_einsum.flags(enabled=False):
                c = self._compiled_core(R, cell, near, far, w0, self.pairs.outer)
        # copies: CUDA-graph (reduce-overhead) outputs are overwritten by the next replay
        w = c["w_star"].detach().clone()
        self._w_prev = w
        if self.pol_warm_start:
            self._w_hist = ([w] + self._w_hist)[: self.pol_predictor + 1]
        self.last_cg_rel_residual = c["cg_res"].detach().clone()
        return c

    def _cg_guess(self, R: Tensor) -> Tensor:
        """CG start: zeros (cold), the previous solution (``pol_predictor=0``),
        or order-``m`` Lagrange extrapolation of the last ``m + 1`` solutions
        (``sum_j (-1)^(j+1) binom(m+1, j) w_{n-j}``)."""
        h = [w for w in self._w_hist if w.shape == R.shape]
        if not self.pol_warm_start or not h:
            return torch.zeros_like(R, dtype=self.model.physics_dtype)
        m = min(self.pol_predictor, len(h) - 1)
        if m == 0:
            return h[0]
        w = torch.zeros_like(h[0])
        for j in range(1, m + 2):
            w = w + ((-1) ** (j + 1) * math.comb(m + 1, j)) * h[j - 1]
        return w

    def forward(self, positions_nm: Tensor, cell_nm: Tensor | None = None) -> Tensor:
        R = positions_nm.to(torch.float64) * NM2ANG
        cell = None
        if self.pbc:
            if cell_nm is None:
                raise ValueError("periodic engine needs cell_nm")
            cell = cell_nm.to(torch.float64) * NM2ANG
        return self.energy_ev_parts(R, cell)["energy_ev"] * EV2KJ

    def energy_forces(self, positions_nm: Tensor,
                      cell_nm: Tensor | None = None) -> tuple[Tensor, Tensor]:
        dev = self.z.device
        if (self.cuda_graph and dev.type == "cuda" and self._warm
                and self._compiled_core is not None and not self._cudagraphs):
            return self._graphed_energy_forces(positions_nm, cell_nm)
        x = positions_nm.detach().to(device=dev, dtype=torch.float64).requires_grad_(True)
        e = self(x, None if cell_nm is None else cell_nm.to(dev))
        (g,) = torch.autograd.grad(e, x)
        return e.detach().clone(), -g

    # -- whole-step CUDA graph --
    @staticmethod
    def _flat(tree) -> list:
        out = []
        for t in tree:
            if isinstance(t, (tuple, list)):
                out.extend(FF4PeriodicEnergy._flat(t))
            elif t is not None:
                out.append(t)
        return out

    @staticmethod
    def _clone_tree(tree):
        return tuple(FF4PeriodicEnergy._clone_tree(t) if isinstance(t, (tuple, list))
                     else (None if t is None else t.detach().clone()) for t in tree)

    def _graph_step(self, x, cell, near, far, outer, w0) -> dict:
        R = x * NM2ANG
        cA = None if cell is None else cell * NM2ANG
        with torch.backends.opt_einsum.flags(enabled=False):
            c = self._compiled_core(R, cA, near, far, w0, outer)
        e = c["energy_ev"] * EV2KJ
        (g,) = torch.autograd.grad(e, x)
        return {"e": e.detach(), "f": -g, "w_star": c["w_star"].detach(),
                "cg_res": c["cg_res"].detach()}

    def _graphed_energy_forces(self, positions_nm: Tensor, cell_nm: Tensor | None):
        dev = self.z.device
        x = positions_nm.detach().to(device=dev, dtype=torch.float64)
        cell = (None if cell_nm is None
                else cell_nm.detach().to(device=dev, dtype=torch.float64))
        near, far, _ = self.pairs.update(x * NM2ANG,
                                         None if cell is None else cell * NM2ANG)
        w0 = self._cg_guess(x)
        ins = (x, cell, near, far, self.pairs.outer, w0)
        key = tuple((tuple(t.shape), t.dtype, i)
                    for i, t in enumerate(ins[:2] + ins[5:]) if t is not None) + tuple(
            (tuple(t.shape), t.dtype) for t in self._flat(ins[2:5]))
        if self._graph is None or key != self._graph_key:
            self._graph = None
            static = self._clone_tree(ins)
            static[0].requires_grad_(True)
            side = torch.cuda.Stream(dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                for _ in range(2):  # lazy backward compile, allocator warm-up
                    self._graph_step(*static)
            torch.cuda.current_stream(dev).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._graph_step(*static)
            self._graph, self._graph_key = graph, key
            self._g_in, self._g_out = static, out
            self.n_graph_captures += 1
        with torch.no_grad():
            for d, s_ in zip(self._flat(self._g_in), self._flat(ins)):
                d.copy_(s_)
        self._graph.replay()
        o = self._g_out
        w = o["w_star"].clone()
        self._w_prev = w
        if self.pol_warm_start:
            self._w_hist = ([w] + self._w_hist)[: self.pol_predictor + 1]
        self.last_cg_rel_residual = o["cg_res"].clone()
        return o["e"].clone(), o["f"].clone()


# -- OpenMM -------------------------------------------------------------------
def openmm_system(z: Sequence[int], cell_nm=None):
    """OpenMM ``System`` holding ONLY the atomic masses (+ box): no bonded terms,
    no Sage nonbonded.  Add :func:`openmm_python_force` to it."""
    import openmm as mm
    from openmm import app

    system = mm.System()
    for zi in z:
        system.addParticle(app.element.Element.getByAtomicNumber(int(zi)).mass)
    if cell_nm is not None:
        import numpy as np
        c = np.asarray(cell_nm, dtype=float)
        system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in c])
    return system


def openmm_python_force(engine: nn.Module, *, pbc: bool, force_group: int = 0,
                        name: str = "FF4", guard: bool = True):
    """OpenMM 8.5 ``PythonForce`` around ``engine.energy_forces(pos_nm[, cell_nm])``.

    With ``guard`` (default), non-finite positions, energies or forces and
    kernel failures at out-of-domain geometries return a ``1e30`` kJ/mol wall
    with zero force, so a minimizer line search backtracks instead of
    aborting.  During dynamics such a wall shows up as an energy blow-up.
    """
    import numpy as np
    import openmm as mm

    nm = mm.unit.nanometer
    dev = next(engine.parameters()).device

    def compute(state):
        pos_np = np.asarray(state.getPositions(asNumpy=True).value_in_unit(nm),
                            dtype=np.float64)
        if not np.isfinite(pos_np).all():
            # e.g. a minimizer line-search overshoot: report a wall, not a crash
            return 1.0e30, np.zeros_like(pos_np)
        pos = torch.from_numpy(pos_np).to(dev)
        try:
            if pbc:
                box = torch.from_numpy(np.asarray(
                    state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(nm),
                    dtype=np.float64)).to(dev)
                e, f = engine.energy_forces(pos, box)
            else:
                e, f = engine.energy_forces(pos)
        except (IndexError, RuntimeError):
            if not guard:
                raise
            # out-of-domain geometry (e.g. near-overlapping atoms) whose
            # non-finite features break a kernel-table lookup
            return 1.0e30, np.zeros_like(pos_np)
        e = float(e)
        f = f.detach().cpu().numpy()
        if not (math.isfinite(e) and np.isfinite(f).all()):
            return 1.0e30, np.zeros_like(pos_np)
        return e, f

    force = mm.PythonForce(compute)
    force.setUsesPeriodicBoundaryConditions(bool(pbc))
    force.setForceGroup(force_group)
    force.setName(name)
    return force


__all__ = [
    "CHARGE_UNITS", "EV2KJ", "FF4ClusterEnergy", "FF4PeriodicEnergy",
    "NearFarPairs", "load_ff4", "openmm_python_force", "openmm_system",
]

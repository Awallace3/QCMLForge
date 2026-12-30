"""Tauri-L-2606 scalar, spherical and partial-charge features in PyTorch."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .adapter import scatter_sum


def real_sph(r: Tensor) -> Tensor:
    """Orthonormal real spherical harmonics l = 1..4 (24 components, m = -l..l)
    of the rows of ``r`` (E, 3), written as homogeneous polynomials so a
    zero-length vector maps to 0 for every degree."""
    x, y, z = r.unbind(-1)
    pi = math.pi
    x2, y2, z2 = x * x, y * y, z * z
    r2 = x2 + y2 + z2
    c1 = math.sqrt(3 / (4 * pi))
    out = [
        c1 * y,
        c1 * z,
        c1 * x,
        0.5 * math.sqrt(15 / pi) * x * y,
        0.5 * math.sqrt(15 / pi) * y * z,
        0.25 * math.sqrt(5 / pi) * (3 * z2 - r2),
        0.5 * math.sqrt(15 / pi) * x * z,
        0.25 * math.sqrt(15 / pi) * (x2 - y2),
        0.25 * math.sqrt(35 / (2 * pi)) * y * (3 * x2 - y2),
        0.5 * math.sqrt(105 / pi) * x * y * z,
        0.25 * math.sqrt(21 / (2 * pi)) * y * (5 * z2 - r2),
        0.25 * math.sqrt(7 / pi) * z * (5 * z2 - 3 * r2),
        0.25 * math.sqrt(21 / (2 * pi)) * x * (5 * z2 - r2),
        0.25 * math.sqrt(105 / pi) * z * (x2 - y2),
        0.25 * math.sqrt(35 / (2 * pi)) * x * (x2 - 3 * y2),
        0.75 * math.sqrt(35 / pi) * x * y * (x2 - y2),
        0.75 * math.sqrt(35 / (2 * pi)) * y * z * (3 * x2 - y2),
        0.75 * math.sqrt(5 / pi) * x * y * (7 * z2 - r2),
        0.75 * math.sqrt(5 / (2 * pi)) * y * z * (7 * z2 - 3 * r2),
        (3 / 16) * math.sqrt(1 / pi) * (35 * z2 * z2 - 30 * z2 * r2 + 3 * r2 * r2),
        0.75 * math.sqrt(5 / (2 * pi)) * x * z * (7 * z2 - 3 * r2),
        (3 / 8) * math.sqrt(5 / pi) * (x2 - y2) * (7 * z2 - r2),
        0.75 * math.sqrt(35 / (2 * pi)) * x * z * (x2 - 3 * y2),
        (3 / 16) * math.sqrt(35 / pi) * (x2 * (x2 - 3 * y2) - y2 * (3 * x2 - y2)),
    ]
    return torch.stack(out, -1)


BERNSTEIN_GAMMA = 0.5 / 0.529177210903
PAIR_FLOOR_WIDTH = 0.05
RMS_EPS = 1e-6
_SPH_DEGREE_SLICE = {1: (0, 3), 2: (3, 8), 3: (8, 15), 4: (15, 24)}


def phys_cutoff(d: Tensor, cutoff: float) -> Tensor:
    """SO3LR polynomial physical cutoff ``1 - 6u^5 + 15u^4 - 10u^3`` on ``(0, cutoff)``."""
    inside = (d > 0.0) & (d < cutoff)
    u = torch.where(inside, d / cutoff, torch.ones_like(d))
    u2 = u * u
    u3 = u2 * u
    val = 1.0 - 6.0 * u3 * u2 + 15.0 * u2 * u2 - 10.0 * u3
    return torch.where(inside, val, torch.zeros_like(d))


def floor_descriptor_distance(
    d: Tensor,
    z: Tensor,
    src: Tensor,
    dst: Tensor,
    rmin_table: Tensor,
    width: float = PAIR_FLOOR_WIDTH,
) -> Tensor:
    """C1 per-element-pair distance floor handed to the radial basis only."""
    max_idx = rmin_table.shape[0] - 1
    zi = (z[src] - 1).clamp(0, max_idx)
    zj = (z[dst] - 1).clamp(0, max_idx)
    rmin = rmin_table[torch.minimum(zi, zj), torch.maximum(zi, zj)].to(d.dtype)
    d_off = rmin + width
    u = (d_off - d) / width
    return torch.where(d >= d_off, d, d_off - width * torch.tanh(u))


def rms_norm(x: Tensor, eps: float = RMS_EPS) -> Tensor:
    """Parameter-free RMSNorm along the last axis."""
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)


def real_sph_degrees(unit_r: Tensor, degrees: tuple[int, ...]) -> Tensor:
    """Concatenated orthonormal real spherical harmonics for ``degrees`` (each in 1..4)."""
    y24 = real_sph(unit_r)
    if degrees == (1, 2, 3, 4):
        return y24
    parts = []
    for deg in degrees:
        lo, hi = _SPH_DEGREE_SLICE[deg]
        parts.append(y24[:, lo:hi])
    return torch.cat(parts, dim=-1)


class BernsteinRBF(nn.Module):
    """SO3LR exponential Bernstein radial basis ``B_{k,K-1}(exp(-gamma d))``."""

    def __init__(self, num_rbf: int, gamma: float = BERNSTEIN_GAMMA):
        super().__init__()
        self.num_rbf = int(num_rbf)
        self.gamma = float(gamma)
        k = torch.arange(self.num_rbf, dtype=torch.float64)
        n = float(self.num_rbf - 1)
        log_binom = (
            torch.lgamma(torch.tensor(n + 1.0, dtype=torch.float64))
            - torch.lgamma(k + 1.0)
            - torch.lgamma(n - k + 1.0)
        )
        self.register_buffer("k", k, persistent=False)
        self.register_buffer("n_minus_k", n - k, persistent=False)
        self.register_buffer("log_binom", log_binom, persistent=False)

    def forward(self, d: Tensor) -> Tensor:
        dt = d.dtype
        exp_r = torch.exp(-self.gamma * d)
        valid = (exp_r > 0.0) & (exp_r < 1.0)
        er = torch.where(valid, exp_r, torch.full_like(exp_r, 0.5))
        log_er = torch.log(er)[:, None]
        log_1m = torch.log1p(-er)[:, None]
        arg = (
            self.log_binom.to(dt)
            + self.k.to(dt) * log_er
            + self.n_minus_k.to(dt) * log_1m
        )
        out = torch.exp(arg)
        return torch.where(valid[:, None], out, torch.zeros_like(out))


class ChargeSpinEmbed(nn.Module):
    """SpookyNet / SO3LR per-monomer total-charge or unpaired-spin embedding."""

    def __init__(self, num_features: int, zmax: int = 118):
        super().__init__()
        self.num_features = int(num_features)
        self.atom_embed = nn.Embedding(zmax + 1, self.num_features)
        self.key_embed = nn.Embedding(2, self.num_features)
        self.val_embed = nn.Embedding(2, self.num_features)
        self.res1 = nn.Linear(self.num_features, self.num_features, bias=False)
        self.res2 = nn.Linear(self.num_features, self.num_features, bias=False)

    def forward(self, z: Tensor, psi: Tensor, monomer: Tensor) -> Tensor:
        sign = (psi < 0).long()
        q = self.atom_embed(z)
        k = self.key_embed(sign)[monomer]
        v = self.val_embed(sign)[monomer]
        y = F.softplus((q * k).sum(dim=-1) / math.sqrt(self.num_features))
        den = y.new_zeros(psi.shape).index_add(0, monomer, y).clamp_min(1e-30)
        a = psi.to(y.dtype)[monomer] * y / den[monomer]
        x = a[:, None] * v
        return x + self.res2(F.silu(self.res1(F.silu(x))))


class SO3kratesLayer(nn.Module):
    """One SO3LR-Tauri message-passing layer (Attention + RMSNorm + ResMLP + Exchange)."""

    def __init__(
        self,
        num_features: int,
        num_heads: int,
        degrees: tuple[int, ...],
        num_rbf: int,
        avg_num_neighbors: float,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.num_heads = int(num_heads)
        self.degrees = tuple(int(d) for d in degrees)
        self.num_degrees = len(self.degrees)
        if self.num_features % self.num_heads != 0:
            raise ValueError(
                f"num_features {num_features} not divisible by num_heads {num_heads}"
            )
        if self.num_features % self.num_degrees != 0:
            raise ValueError(
                f"num_features {num_features} not divisible by len(degrees) {self.num_degrees}"
            )
        self.d_head1 = self.num_features // self.num_heads
        self.d_head2 = self.num_features // self.num_degrees
        self.avg_num_neighbors = float(avg_num_neighbors)

        slices = []
        lo = 0
        for d in self.degrees:
            hi = lo + 2 * d + 1
            slices.append((lo, hi))
            lo = hi
        self.degree_slices = tuple(slices)

        f = self.num_features
        h = self.num_heads
        nd = self.num_degrees
        sf_hid = f // 4

        # Radial & spherical attention filters
        self.rf1_1 = nn.Linear(num_rbf, f)
        self.rf1_2 = nn.Linear(f, f)
        self.rf2_1 = nn.Linear(num_rbf, f)
        self.rf2_2 = nn.Linear(f, f)
        self.sf1_1 = nn.Linear(nd, sf_hid)
        self.sf1_2 = nn.Linear(sf_hid, f)
        self.sf2_1 = nn.Linear(nd, sf_hid)
        self.sf2_2 = nn.Linear(sf_hid, f)

        # Multi-head Q/K/V projections (exact so3lr shapes)
        self.Wq1 = nn.Parameter(torch.empty(h, self.d_head1, self.d_head1))
        self.Wk1 = nn.Parameter(torch.empty(h, self.d_head1, self.d_head1))
        self.Wv1 = nn.Parameter(torch.empty(h, self.d_head1, self.d_head1))
        self.Wq2 = nn.Parameter(torch.empty(nd, self.d_head2, self.d_head2))
        self.Wk2 = nn.Parameter(torch.empty(nd, self.d_head2, self.d_head2))

        # Residual MLP 1 (post layer_normalization_1)
        self.res1 = nn.Linear(f, f)
        self.res2 = nn.Linear(f, f)

        # Exchange block (linear mixing of [x, contract(ev)])
        self.exch = nn.Linear(f + nd, f + nd)

        self._reset_qkv()

    def _reset_qkv(self) -> None:
        for p in (self.Wq1, self.Wk1, self.Wv1, self.Wq2, self.Wk2):
            nn.init.normal_(p, std=1.0 / math.sqrt(p.shape[-1]))

    def _contract(self, ev: Tensor) -> Tensor:
        return torch.stack(
            [
                (ev[..., lo:hi] * ev[..., lo:hi]).sum(dim=-1) / math.sqrt(hi - lo)
                for lo, hi in self.degree_slices
            ],
            dim=-1,
        )

    def _degree_repeat(self, a: Tensor) -> Tensor:
        return torch.cat(
            [
                a[:, k : k + 1].expand(-1, hi - lo)
                for k, (lo, hi) in enumerate(self.degree_slices)
            ],
            dim=-1,
        )

    def forward(
        self,
        x: Tensor,
        ev: Tensor,
        rbf_ij: Tensor,
        ylm_ij: Tensor,
        cut: Tensor,
        src: Tensor,
        dst: Tensor,
    ) -> tuple[Tensor, Tensor]:
        n = x.shape[0]
        f = self.num_features
        h = self.num_heads
        nd = self.num_degrees

        # Filters on edges
        dev_inv = self._contract(ev[dst] - ev[src])
        w1 = (
            self.rf1_2(F.silu(self.rf1_1(rbf_ij)))
            + self.sf1_2(F.silu(self.sf1_1(dev_inv)))
        ).view(-1, h, self.d_head1)
        w2 = (
            self.rf2_2(F.silu(self.rf2_1(rbf_ij)))
            + self.sf2_2(F.silu(self.sf2_1(dev_inv)))
        ).view(-1, nd, self.d_head2)

        # Node-level Q, K, V projections + QK RMSNorm (identical to edge-level, faster)
        x1_h = x.view(n, h, self.d_head1)
        x2_h = x.view(n, nd, self.d_head2)
        q1 = rms_norm(torch.einsum("hij,nhj->nhi", self.Wq1, x1_h))
        k1 = rms_norm(torch.einsum("hij,nhj->nhi", self.Wk1, x1_h))
        v1 = torch.einsum("hij,nhj->nhi", self.Wv1, x1_h)
        q2 = rms_norm(torch.einsum("hij,nhj->nhi", self.Wq2, x2_h))
        k2 = rms_norm(torch.einsum("hij,nhj->nhi", self.Wk2, x2_h))

        inv_nbar = 1.0 / self.avg_num_neighbors
        alpha1 = (q1[src] * w1 * k1[dst]).sum(dim=-1) * inv_nbar * cut[:, None]
        alpha2 = (q2[src] * w2 * k2[dst]).sum(dim=-1) * inv_nbar * cut[:, None]

        # Message aggregation
        msg_x = (alpha1[:, :, None] * v1[dst]).reshape(-1, f)
        x = x + scatter_sum(msg_x, src, n)
        ev = ev + scatter_sum(self._degree_repeat(alpha2) * ylm_ij, src, n)

        # Post-attention RMSNorm + Residual MLP 1
        x = rms_norm(x)
        x = x + self.res2(F.silu(self.res1(F.silu(x))))

        # Exchange block
        y = self.exch(torch.cat([x, self._contract(ev)], dim=-1))
        cx, cev = y[:, :f], y[:, f:]
        x = x + cx
        ev = ev + self._degree_repeat(cev) * ev
        return x, ev


class PartialChargesHead(nn.Module):
    """SO3LR ``PartialChargesSparse`` charge-conserving readout from ``x``."""

    def __init__(
        self,
        num_features: int,
        regression_dim: int = 128,
        max_z_bias: int = 100,
    ):
        super().__init__()
        self.elem_bias = nn.Embedding(max_z_bias, 1)
        self.dense1 = nn.Linear(num_features, regression_dim)
        self.dense2 = nn.Linear(regression_dim, 1)

    def forward(
        self,
        x: Tensor,
        z: Tensor,
        monomer: Tensor,
        monomer_charge: Tensor,
    ) -> Tensor:
        q_bias = self.elem_bias(z).squeeze(-1)
        q_nn = self.dense2(F.silu(self.dense1(x))).squeeze(-1)
        x_q = q_nn + q_bias
        q_sum = x_q.new_zeros(monomer_charge.shape).index_add(0, monomer, x_q)
        counts = (
            x_q.new_zeros(monomer_charge.shape)
            .index_add(0, monomer, torch.ones_like(x_q))
            .clamp_min(1.0)
        )
        shift = (monomer_charge.to(x_q.dtype) - q_sum) / counts
        return x_q + shift[monomer]


class SO3LRTrunk(nn.Module):
    def __init__(
        self,
        cutoff: float = 5.0,
        num_layers: int = 3,
        num_features: int = 256,
        num_heads: int = 8,
        degrees: tuple[int, ...] = (1, 1, 2, 2, 3, 3, 4, 4),
        num_rbf: int = 64,
        avg_num_neighbors: float = 22.0,
        energy_regression_dim: int = 128,
        zmax: int = 118,
        gamma: float = BERNSTEIN_GAMMA,
    ):
        super().__init__()
        self.cutoff = float(cutoff)
        self.num_layers = int(num_layers)
        self.num_features = int(num_features)
        self.num_heads = int(num_heads)
        self.degrees = tuple(int(d) for d in degrees)
        self.n_ev = sum(2 * d + 1 for d in self.degrees)
        self.num_rbf = int(num_rbf)
        self.avg_num_neighbors = float(avg_num_neighbors)
        self.energy_regression_dim = int(energy_regression_dim)
        self.zmax = int(zmax)
        self.gamma = float(gamma)

        self.register_buffer(
            "rmin_table",
            torch.zeros(92, 92, dtype=torch.float64),
            persistent=True,
        )
        self.rbf = BernsteinRBF(self.num_rbf, self.gamma)
        self.atom_embed = nn.Embedding(self.zmax + 1, self.num_features)
        self.charge_embed = ChargeSpinEmbed(self.num_features, self.zmax)
        self.spin_embed = ChargeSpinEmbed(self.num_features, self.zmax)
        self.resid_lambdas = nn.Parameter(torch.ones(self.num_layers))
        self.x0_lambdas = nn.Parameter(torch.zeros(self.num_layers))
        self.layers = nn.ModuleList(
            [
                SO3kratesLayer(
                    self.num_features,
                    self.num_heads,
                    self.degrees,
                    self.num_rbf,
                    self.avg_num_neighbors,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.partial_charges = PartialChargesHead(
            self.num_features, self.energy_regression_dim
        )

    def forward(
        self,
        z: Tensor,
        R: Tensor,
        edges: Tensor,
        monomer: Tensor,
        monomer_charge: Tensor,
        num_unpaired_electrons: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute ``(x, ev, q)`` for a batch of monomers.

        Parameters
        ----------
        z : (N,) int tensor
            Atomic numbers.
        R : (N, 3) float tensor
            Atomic positions in Angstrom.
        edges : (2, E) int tensor
            Directed intramonomer edge indices ``(src, dst)`` (``idx_i, idx_j``).
        monomer : (N,) int tensor
            Monomer index ``0..M-1`` of each atom.
        monomer_charge : (M,) float/int tensor
            Formal total charge of each monomer.
        num_unpaired_electrons : (M,) tensor, optional
            Unpaired electrons per monomer (``multiplicity - 1``).  When
            omitted, defaults to the lowest-multiplicity state
            ``(sum_Z - round(Q)) % 2``.
        """
        src, dst = edges[0], edges[1]
        r_ij = R[dst] - R[src]
        r2 = (r_ij * r_ij).sum(dim=-1)
        nonzero = r2 > 0.0
        d_safe = torch.sqrt(torch.where(nonzero, r2, torch.ones_like(r2)))
        d_ij = torch.where(nonzero, d_safe, torch.zeros_like(r2))
        unit_r_ij = torch.where(
            nonzero[:, None],
            r_ij / d_safe[:, None],
            torch.zeros_like(r_ij),
        )

        cut = phys_cutoff(d_ij, self.cutoff)
        d_basis = floor_descriptor_distance(d_ij, z, src, dst, self.rmin_table)
        rbf_ij = self.rbf(d_basis)
        ylm_ij = real_sph_degrees(unit_r_ij, self.degrees)

        if num_unpaired_electrons is None:
            z_sum = monomer.new_zeros(monomer_charge.shape, dtype=torch.long).index_add(
                0, monomer, z
            )
            spin = ((z_sum - monomer_charge.round().long()) & 1).to(R.dtype)
        else:
            spin = num_unpaired_electrons.to(R.dtype)

        e0 = self.atom_embed(z)
        e1 = self.charge_embed(z, monomer_charge.to(e0.dtype), monomer)
        e2 = self.spin_embed(z, spin.to(e0.dtype), monomer)
        x = (e0 + e1 + e2) * (1.0 / math.sqrt(3.0))
        x0 = x
        ev = x.new_zeros((z.shape[0], self.n_ev))

        for n, layer in enumerate(self.layers):
            x = self.resid_lambdas[n] * x + self.x0_lambdas[n] * x0
            x, ev = layer(x, ev, rbf_ij, ylm_ij, cut, src, dst)

        q = self.partial_charges(x, z, monomer, monomer_charge)
        return x, ev, q

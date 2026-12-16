"""Local, conservative Platonic attention (arXiv:2510.03511).

Frames map local columns to world columns. A rotation A in the finite group
permutes h[g] to h[A^-1 g]. Neither the nonlinearities nor the finite average
promise covariance under arbitrary SO(3) rotations.
"""

import math
from itertools import permutations, product

import torch
from torch import Tensor, nn

from .hybrid_trunk import hybrid_cutoff
from .so3lr_backbone import C2, D2, E2, N1, l2_to_cartesian
from .so3lr_trunk import rms_norm
from .trunk import real_sph


def _frames(group: str) -> Tensor:
    """Binary polyhedral unit quaternions modulo the antipodal map."""
    if group not in ("t12", "o24", "i60"):
        raise ValueError(f"unknown Platonic group {group!r}")
    quats = list(permutations((1, 0, 0, 0)))
    quats.extend(product((-0.5, 0.5), repeat=4))
    if group == "o24":
        for a, b in product((-1, 1), repeat=2):
            quats.extend(permutations((a / math.sqrt(2), b / math.sqrt(2), 0, 0)))
    elif group == "i60":
        phi = (1 + math.sqrt(5)) / 2
        for p in permutations(range(4)):
            if sum(i > j for k, i in enumerate(p) for j in p[k + 1 :]) % 2:
                continue
            for a, b, c in product((-0.5, 0.5), repeat=3):
                q = (0, a, b * phi, c / phi)
                quats.append(tuple(q[k] for k in p))
    unique = sorted({q for q in quats if next(v for v in q if v) > 0})
    w, x, y, z = torch.tensor(unique, dtype=torch.float64).unbind(1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        1,
    ).view(-1, 3, 3)


def _projection(g: Tensor) -> Tensor:
    """Map local (Cartesian vector, five SH coordinates) to world real SH."""
    t = l2_to_cartesian(torch.eye(5, dtype=g.dtype, device=g.device))
    t = g[:, None] @ t @ g.mT[:, None]
    out = g.new_zeros((len(g), 8, 8))
    out[:, :3, :3] = N1 * g.mT[:, :, [1, 2, 0]]
    out[:, 3:, 3:] = torch.stack(
        (
            C2 * t[..., 0, 1],
            C2 * t[..., 1, 2],
            3 * D2 * t[..., 2, 2],
            C2 * t[..., 0, 2],
            E2 * (t[..., 0, 0] - t[..., 1, 1]),
        ),
        -1,
    )
    return out.flatten(0, 1) / len(g)


class _FrameBlock(nn.Module):
    """One rotary Q/K pair per frame; keep the wide scalar FFN off edges."""

    def __init__(self, order: int):
        super().__init__()
        self.frequency = nn.Parameter(torch.randn(3))
        self.kernel = nn.Parameter(torch.randn(order) / math.sqrt(order))
        self.qkv = nn.Linear(16, 8)
        self.condition = nn.Linear(128, 16)
        self.update = nn.Sequential(nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 16))
        self.ffn = nn.Sequential(nn.Linear(144, 384), nn.SiLU(), nn.Linear(384, 128))

    def forward(self, s, h, i, j, delta, weight, frames, relative):
        # g^-1 k is unchanged by simultaneous left multiplication of g and k.
        mix = self.kernel[relative] @ h
        v = rms_norm(h + mix + self.condition(s)[:, None])
        # Inside torch.func.grad, 3-D F.linear can specialize the atom count.
        # Use explicit matrix inputs for all per-frame affine maps.
        qkv = self.qkv(v.flatten(0, 1)).view(v.shape[0], v.shape[1], 8)
        qx, qy, kx, ky, value = qkv.split((1, 1, 1, 1, 4), -1)
        angle = delta @ (frames @ self.frequency).T
        cos, sin = angle.cos(), angle.sin()
        a, b = kx[..., 0][j], ky[..., 0][j]
        score = qx[..., 0][i] * (cos * a - sin * b) + qy[..., 0][i] * (
            sin * a + cos * b
        )
        # Sigmoid attention: multiplying *after* scoring removes cutoff and
        # topology-masked edges completely, including their normalization.
        msg = value[j] * (score.sigmoid() * weight[:, None])[..., None]
        agg = torch.zeros_like(value).index_add(0, i, msg)
        update = self.update(torch.cat((v, agg), -1).flatten(0, 1))
        h = h + update.view_as(h)
        s = s + self.ffn(torch.cat((rms_norm(s), h.mean(1)), -1))
        return s, h


class PlatonicTrunk(nn.Module):
    """Three frame-shared graph attention layers with FF4 scalar and SH outputs.

    Parameters
    ----------
    group : str
        Proper rotation group: ``t12``, ``o24`` or ``i60``.
    cutoff : float
        Outer radius in Angstrom; supply all pairs inside this radius.
    """

    num_features = 128
    degrees = (1, 2, 3, 4)

    def __init__(self, group: str = "o24", cutoff: float = 4.5):
        super().__init__()
        if not 0 < cutoff < math.inf:
            raise ValueError("cutoff must be finite and positive")
        self.cutoff = cutoff
        g = _frames(group)
        relative = (g.mT[:, None] @ g).flatten(2) @ g.flatten(1).T
        self.register_buffer("relative", relative.argmax(-1))
        self.register_buffer("frames", g)
        self.register_buffer("projection", _projection(g))
        self.register_buffer("centers", torch.linspace(0, cutoff, 32))
        self.atom_embed = nn.Embedding(119, 128)
        self.lift = nn.Linear(128, 16)
        self.radial = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 5))
        self.blocks = nn.ModuleList(_FrameBlock(len(g)) for _ in range(3))
        self.low = nn.Linear(16, 8, bias=False)
        self.high = nn.Linear(128, 2)
        self.project = nn.Linear(128, 128)

    def init_node_features(
        self,
        z: Tensor,
        monomer=None,
        monomer_charge=None,
        num_unpaired_electrons=None,
        *,
        dtype=None,
        use_charge_embed=False,
    ) -> Tensor:
        """Element-only initialization for the modular force VJP."""
        if use_charge_embed:
            raise ValueError("PlatonicTrunk has no charge embedding")
        return self.atom_embed(z).to(dtype=dtype)

    def forward(
        self,
        z: Tensor,
        R: Tensor,
        edges: Tensor,
        monomer=None,
        monomer_charge=None,
        num_unpaired_electrons=None,
        *,
        x0=None,
        use_charge_embed=False,
        local_q=False,
        compute_q=False,
        edge_gate=None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return frame-averaged features, world-frame l=1..4 and a zero prior."""
        if compute_q or use_charge_embed:
            raise ValueError("PlatonicTrunk has no charge embedding or prior")
        s = self.init_node_features(z) if x0 is None else x0
        frames = self.frames.to(R.dtype)
        h = self.lift(s)[:, None].expand(-1, frames.shape[0], -1)
        i, j = edges
        delta = R[j] - R[i]
        r = delta.square().sum(-1).clamp_min(1e-16).sqrt()
        cut = hybrid_cutoff(r, self.cutoff, self.cutoff)
        if edge_gate is not None:
            cut = cut * edge_gate
        radial = self.radial(torch.exp(-10 * (r[:, None] - self.centers).square()))
        for k, block in enumerate(self.blocks):
            weight = (1 + radial[:, k]) * cut * 0.25
            s, h = block(s, h, i, j, delta, weight, frames, self.relative)
        centered = (h - h.mean(1, keepdim=True)).flatten(0, 1)
        low = self.low(centered).view(s.shape[0], frames.shape[0] * 8)
        low = low @ self.projection.to(R.dtype)
        y = real_sph(delta / r[:, None])
        a, b = ((self.high(s)[j] + radial[:, 3:]) * cut[:, None]).split(1, 1)
        high = s.new_zeros((s.shape[0], 16)).index_add(
            0, i, torch.cat((a * y[:, 8:15], b * y[:, 15:]), 1)
        )
        return (
            self.project(rms_norm(s)),
            torch.cat((low, high), 1),
            s.new_zeros(z.shape),
        )

    def forward_undirected(
        self,
        z: Tensor,
        R: Tensor,
        i_u: Tensor,
        j_u: Tensor,
        monomer=None,
        monomer_charge=None,
        num_unpaired_electrons=None,
        *,
        edge_gate=None,
        **kwargs,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Expand each pair and its topology gate in both directions."""
        edges = torch.stack((torch.cat((i_u, j_u)), torch.cat((j_u, i_u))))
        gate = None if edge_gate is None else edge_gate.repeat(2)
        return self(z, R, edges, edge_gate=gate, **kwargs)

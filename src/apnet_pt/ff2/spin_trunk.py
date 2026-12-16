"""Single-range FF4 trunk with parity-paired spin-0 and spin-1 Gaunt paths."""

import math
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor, nn

from .hybrid_trunk import hybrid_cutoff
from .so3lr_trunk import rms_norm
from .trunk import real_sph


@lru_cache(maxsize=3)
@torch.inference_mode(False)
@torch.enable_grad()
def spin_gaunt(degree: int) -> Tensor:
    """Build fixed real Gaunt coefficients [edge, output, input] on the CPU.

    Integrate products of three real harmonics and the oriented product of
    normalized surface derivatives. The latter is the antisymmetric combination
    of the (+1,-1) and (-1,+1) spin couplings. No local frame is needed.
    Gauss-Legendre in z and periodic trapezoidal quadrature in azimuth integrate
    these spherical polynomials (degree <= 3L) exactly up to roundoff.
    """
    if degree not in (2, 3, 4):
        raise ValueError("expected degree 2, 3 or 4")
    n = (degree + 1) ** 2
    count = 3 * degree + 1
    z, weight = np.polynomial.legendre.leggauss(count)
    phi = np.tile(np.arange(count), count) * (2 * math.pi / count)
    z = np.repeat(z, count)
    rho = np.sqrt(1 - z**2)
    xyz = np.stack((rho * np.cos(phi), rho * np.sin(phi), z), axis=-1)
    points = torch.tensor(xyz, requires_grad=True, device="cpu")
    y = real_sph(points)[:, : n - 1]
    jac = torch.stack(
        [torch.autograd.grad(v, points, retain_graph=True)[0] for v in y.sum(0)], 1
    ).numpy()
    ell = np.floor(np.sqrt(np.arange(1, n)))
    jac /= np.sqrt(ell * (ell + 1))[None, :, None]
    # The triple product with the sphere normal discards both radial derivatives.
    bracket = np.cross(xyz[:, None], jac) @ jac.transpose(0, 2, 1)
    values = np.column_stack(
        (np.full(len(phi), 1 / math.sqrt(4 * math.pi)), y.detach().numpy())
    )
    proj = values.T * (np.repeat(weight, count) * (2 * math.pi / count))
    even = (
        proj @ (values[:, :, None] * values[:, None]).reshape(len(phi), -1)
    ).reshape(n, n, n)
    odd = (proj[1:] @ bracket.reshape(len(phi), -1)).reshape(n - 1, n - 1, n - 1)
    table = np.zeros((n, 2 * n - 1, 2 * n - 1))
    table[:, :n, :n] = even
    table[:, n:, n:] = even[:, 1:, 1:]
    table[1:, n:, 1:n] = odd.transpose(2, 0, 1)
    table[1:, 1:n, n:] = odd.transpose(2, 0, 1)
    table[np.abs(table) < 1e-13] = 0
    return torch.from_numpy(table)


class LocalGauntResidual(nn.Module):
    """One natural-parity L<=2 tensor product after SO3krates attention.

    Lift each neighbor's scalar and l=1,2 outputs into channels, couple them
    to edge harmonics and add the result back to the same irreps. Only even
    Gaunt paths contribute: there is no later block to consume axial features.
    """

    def __init__(self, features: int = 128, channels: int = 16):
        super().__init__()
        self.register_buffer("gaunt", spin_gaunt(2)[:, :9, :9].flatten(1).clone())
        self.lift = nn.Linear(features, 2 * channels)
        self.radial = nn.Linear(32, channels, bias=False)
        self.mix = nn.Linear(channels, features, bias=False)
        self.readout = nn.Linear(channels, 1, bias=False)

    def forward(self, x, ev, rbf, y, cut, i, j, *, undirected=False):
        """Use the backbone's distances, cutoff and optional topology gates."""
        weights = self.radial(rbf) * cut[:, None]
        y = y[:, :8]
        if undirected:
            y = torch.cat((y, torch.cat((-y[:, :3], y[:, 3:]), 1)))
            weights = weights.repeat(2, 1)
            i, j = torch.cat((i, j)), torch.cat((j, i))
        basis = torch.cat((y.new_full((y.size(0), 1), 1 / math.sqrt(4 * math.pi)), y), 1)
        kernel = (basis @ self.gaunt.to(y.dtype)).reshape(-1, 9, 9)
        scalar, scale = self.lift(rms_norm(x)).chunk(2, dim=-1)
        h = torch.cat((scalar[:, None], ev[:, :8, None] * scale[:, None]), dim=1)
        msg = (kernel @ h[j]) * weights[:, None]
        agg = torch.zeros_like(h).index_add(0, i, msg)
        low = ev[:, :8] + self.readout(agg[:, 1:]).squeeze(-1)
        return x + self.mix(agg[:, 0]), torch.cat((low, ev[:, 8:]), 1)


class _SpinBlock(nn.Module):
    """Depthwise edge contraction, dense node mixing and scalar gates."""

    def __init__(self, channels, hidden):
        super().__init__()
        self.radial = nn.Linear(32, channels, bias=False)
        self.mix = nn.Linear(channels, channels, bias=False)
        self.update = nn.Sequential(
            nn.Linear(2 * channels, hidden), nn.SiLU(), nn.Linear(hidden, 2 * channels)
        )

    def forward(self, h, i, j, kernel, radial, cut, attention):
        weights = self.radial(radial) * cut[:, None]
        if attention is not None:
            q, k = attention(h[:, 0]).reshape(-1, 2, 4, h.size(-1) // 4).unbind(1)
            score = (rms_norm(q)[i] * rms_norm(k)[j]).mean(-1, keepdim=True)
            weights = (weights.unflatten(1, (4, -1)) * (1 + score)).flatten(1)
        msg = (kernel @ h[j]) * weights[:, None]
        mixed = self.mix(torch.zeros_like(h).index_add(0, i, msg))
        s = rms_norm(h[:, 0] + mixed[:, 0])
        a = h[:, 1:] + mixed[:, 1:]
        power = a.square().sum(1)
        ds, gate = self.update(torch.cat((s, torch.log1p(power)), -1)).chunk(2, -1)
        return torch.cat(((s + ds)[:, None], a * (1 + gate.tanh()[:, None])), 1)


class SpinTrunk(nn.Module):
    """Three equivariant updates over the full topology graph, no scalar stage.

    ``degree`` caps propagated degrees, not the FF4 output (always 1..4).
    Natural and opposite-parity channels are stored separately. The optional
    four-head scalar Q/K gate modulates the same depthwise products.
    """

    num_features = 128
    degrees = (1, 2, 3, 4)

    def __init__(
        self, degree: int, cutoff: float = 4.5, *, attention: bool = False,
        channels: int = 32, hidden: int = 64,
    ):
        super().__init__()
        if channels <= 0 or hidden <= 0 or (attention and channels % 4):
            raise ValueError("positive widths required; attention needs four equal heads")
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = cutoff
        self.n = (degree + 1) ** 2
        self.width = 2 * self.n - 1
        self.register_buffer("gaunt", spin_gaunt(degree).flatten(1).clone())
        self.register_buffer("centers", torch.linspace(0, cutoff, 32))
        self.register_buffer("ell", torch.arange(self.n).sqrt().long())
        self.atom_embed = nn.Embedding(119, channels)
        self.filters = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32))
        self.angular = nn.Linear(32, degree + 1)
        self.blocks = nn.ModuleList(_SpinBlock(channels, hidden) for _ in range(3))
        self.project = nn.Linear(2 * channels, 128)
        self.readout = nn.Linear(channels, 1, bias=False)
        self.extra = nn.Linear(channels + 32, 4 - degree) if degree < 4 else None
        self.repeats = tuple(2 * l + 1 for l in self.degrees[degree:])
        # Instantiate last so enabling attention preserves every common draw.
        self.attention = nn.ModuleList(
            nn.Linear(channels, 2 * channels, bias=False) if attention else None
            for _ in self.blocks
        )

    def kernel(self, edge: Tensor) -> Tensor:
        """Precontract geometry once per edge, reusing it for all three layers."""
        return (edge @ self.gaunt.to(edge.dtype)).view(-1, self.width, self.width)

    def init_node_features(
        self,
        z,
        monomer=None,
        monomer_charge=None,
        num_unpaired_electrons=None,
        *,
        dtype=None,
        use_charge_embed=False,
    ) -> Tensor:
        """Return fresh element features independent of coordinates."""
        if use_charge_embed:
            raise ValueError("SpinTrunk requires use_charge_embed=False")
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
        """Return invariant and natural-parity FF4 features and a zero prior."""
        if compute_q or use_charge_embed:
            raise ValueError("SpinTrunk has no charge prior or embedding")
        s = self.init_node_features(z) if x0 is None else x0
        i, j = edges
        delta = R[j] - R[i]
        r = delta.square().sum(-1).clamp_min(1e-16).sqrt()
        cut = hybrid_cutoff(r, self.cutoff, self.cutoff)
        if edge_gate is not None:
            cut = cut * edge_gate
        y = real_sph(delta / r[:, None])
        radial = self.filters(torch.exp(-10 * (r[:, None] - self.centers).square()))
        basis = torch.cat(
            (
                r.new_full((r.shape[0], 1), 1 / math.sqrt(4 * math.pi)),
                y[:, : self.n - 1],
            ),
            1,
        )
        edge = basis * (1 + self.angular(radial)[:, self.ell])
        kernel = self.kernel(edge * (4 * math.pi / math.sqrt(self.n)))
        zeros = s.new_zeros((s.shape[0], self.width - 1, s.size(-1)))
        h = torch.cat((s[:, None], zeros), 1)
        for block, att in zip(self.blocks, self.attention):
            h = block(h, i, j, kernel, radial, cut, att)
        inv = torch.cat((h[:, 0], torch.log1p(h[:, 1:].square().sum(1))), 1)
        ev = self.readout(h[:, 1 : self.n]).squeeze(-1)
        if self.extra is not None:
            gates = self.extra(torch.cat((h[j, 0], radial), 1)) * cut[:, None]
            g = torch.cat(
                [
                    v[:, None].expand(-1, d)
                    for v, d in zip(gates.unbind(1), self.repeats)
                ],
                1,
            )
            high = s.new_zeros((s.shape[0], 25 - self.n)).index_add(
                0, i, g * y[:, self.n - 1 :]
            )
            ev = torch.cat((ev, high), 1)
        return self.project(rms_norm(inv)), ev, s.new_zeros(z.shape)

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
        """Expand each pair into the two directed messages."""
        edges = torch.stack((torch.cat((i_u, j_u)), torch.cat((j_u, i_u))))
        gate = None if edge_gate is None else edge_gate.repeat(2)
        return self(z, R, edges, edge_gate=gate, **kwargs)

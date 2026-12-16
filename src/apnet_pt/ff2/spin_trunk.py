"""Single-range FF4 trunk with parity-paired spin-0 and spin-1 Gaunt paths."""

import math
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor, nn

from .hybrid_trunk import hybrid_cutoff
from .so3lr_trunk import rms_norm
from .trunk import EV_SLICES, real_sph


def angular_environment(
    y: Tensor, cut: Tensor, i: Tensor, n_atoms: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute smooth Steinhardt orders and mean Legendre moments in O(edges).

    A small zero-valued neighbor keeps the weighted mean continuous when
    the last edge leaves. Contracting each edge with its center's moment
    via the addition theorem avoids enumerating neighbor pairs.
    """
    degree = cut.new_zeros(n_atoms).index_add(0, i, cut)
    moment = y.new_zeros((n_atoms, 24)).index_add(0, i, cut[:, None] * y)
    moment = moment / (degree[:, None] + 1e-3)
    pair = moment[i] * y
    boo, lae = [], []
    for a, b in EV_SLICES:
        scale = 4 * math.pi / (b - a)
        power = scale * moment[:, a:b].square().sum(-1)
        boo.append((power + 1e-8).sqrt() - 1e-4)
        lae.append(scale * pair[:, a:b].sum(-1))
    return torch.stack(boo, -1), torch.stack(lae, -1), degree


class _AngularAttention(nn.Module):
    """Cutoff-weighted softmax with a null message and gated degree scale."""

    def __init__(self):
        super().__init__()
        self.lae = nn.Linear(4, 4, bias=False)
        self.cpa = nn.Linear(32, 4)

    def forward(self, s, i, score, cut, angles, degree):
        logits = score + self.lae(angles)
        mass = cut[:, None] * (6 * (logits / 6).tanh()).exp()
        norm = mass.new_ones((s.shape[0], 4)).index_add(0, i, mass)
        scale = 1 + self.cpa(s).sigmoid() * degree[:, None]
        return mass * (scale / norm)[i]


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


class _SpinBlock(nn.Module):
    """Depthwise edge contraction, dense node mixing and scalar gates."""

    def __init__(self):
        super().__init__()
        self.radial = nn.Linear(32, 32, bias=False)
        self.mix = nn.Linear(32, 32, bias=False)
        self.update = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))

    def forward(self, h, i, j, kernel, radial, cut, attention, angular, angles, degree):
        weights = self.radial(radial)
        if attention is not None:
            q, k = attention(h[:, 0]).reshape(-1, 2, 4, 8).unbind(1)
            score = (rms_norm(q)[i] * rms_norm(k)[j]).mean(-1)
            if angular is not None:
                gate = angular(h[:, 0], i, score, cut, angles, degree)
                weights = (weights.unflatten(1, (4, 8)) * gate[..., None]).flatten(1)
            else:
                weights = (weights * cut[:, None]).unflatten(1, (4, 8))
                weights = (weights * (1 + score[..., None])).flatten(1)
        else:
            weights = weights * cut[:, None]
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
        self,
        degree: int,
        cutoff: float = 4.5,
        *,
        attention: bool = False,
        angular_attention: bool = False,
    ):
        super().__init__()
        if angular_attention and not attention:
            raise ValueError("angular attention requires four-head attention")
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = cutoff
        self.n = (degree + 1) ** 2
        self.width = 2 * self.n - 1
        self.register_buffer("gaunt", spin_gaunt(degree).flatten(1).clone())
        self.register_buffer("centers", torch.linspace(0, cutoff, 32))
        self.register_buffer("ell", torch.arange(self.n).sqrt().long())
        self.atom_embed = nn.Embedding(119, 32)
        self.filters = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 32))
        self.angular = nn.Linear(32, degree + 1)
        self.blocks = nn.ModuleList(_SpinBlock() for _ in range(3))
        self.project = nn.Linear(64, 128)
        self.readout = nn.Linear(32, 1, bias=False)
        self.extra = nn.Linear(64, 4 - degree) if degree < 4 else None
        self.repeats = tuple(2 * ell + 1 for ell in self.degrees[degree:])
        # Instantiate last so enabling attention preserves every common draw.
        self.attention = nn.ModuleList(
            nn.Linear(32, 64, bias=False) if attention else None for _ in self.blocks
        )
        self.boo = nn.Linear(4, 32, bias=False) if angular_attention else None
        self.angular_gates = nn.ModuleList(
            _AngularAttention() if angular_attention else None for _ in self.blocks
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
        angles = degree = None
        if self.boo is not None:
            # Inside the trunk (not init_node_features) so the compiled
            # coordinate VJP sees the layer-zero geometry dependence.
            orders, angles, degree = angular_environment(y, cut, i, s.shape[0])
            s = s + self.boo(orders)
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
        h = torch.cat((s[:, None], s.new_zeros((s.shape[0], self.width - 1, 32))), 1)
        for block, att, gate in zip(self.blocks, self.attention, self.angular_gates):
            h = block(h, i, j, kernel, radial, cut, att, gate, angles, degree)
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

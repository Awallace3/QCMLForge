"""Persistent undirected bonds coupled to natural-parity atomic harmonics."""

import torch
from torch import Tensor, nn

from .hybrid_trunk import hybrid_cutoff
from .so3lr_trunk import rms_norm
from .trunk import real_sph


def _scatter(n, i, j, left, right):
    out = left.new_zeros((n, *left.shape[1:]))
    return out.index_add(0, i, left).index_add(0, j, right)


def _project(field, i, j, y, reverse):
    """Contract each degree against the axis pointing *out* of each endpoint."""
    p = field[i] * y[..., None] + field[j] * reverse[..., None]
    return torch.cat((p[:, :3].sum(1), p[:, 3:].sum(1)), -1)


def _angles(n, i, j, y, reverse, weights):
    """Exact weighted sums of P1 and P2 (up to harmonic normalization).

    The addition theorem factors the triplet sum through one moment per
    incident atom. Remove the target bond itself at both endpoints.
    """
    moments = _scatter(
        n, i, j, y[..., None] * weights[:, None], reverse[..., None] * weights[:, None]
    )
    squares = y.square()
    self_terms = torch.cat(
        [v.sum(1, keepdim=True) * weights for v in squares.split((3, 5), 1)], 1
    )
    return _project(moments, i, j, y, reverse) - 2 * self_terms


class _HelixLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.incident = nn.Linear(64, 8, bias=False)
        self.bond = nn.Sequential(nn.Linear(240, 128), nn.SiLU(), nn.Linear(128, 64))
        self.qkv = nn.Linear(64, 192, bias=False)
        self.filter = nn.Linear(64, 80)
        self.mix = nn.Linear(16, 16, bias=False)
        self.atom = nn.Sequential(nn.Linear(144, 128), nn.SiLU(), nn.Linear(128, 80))

    def forward(self, x, a, e, i, j, y, reverse, cut):
        n = x.shape[0]
        s = rms_norm(x)
        env = _angles(n, i, j, y, reverse, self.incident(e))
        inp = torch.cat(
            (e, s[i] + s[j], s[i] * s[j], _project(a, i, j, y, reverse), env), -1
        )
        e = e + cut * self.bond(inp)

        # Four directed Q/K gates, with a shared, symmetric bond filter.
        q, k, v = self.qkv(s).chunk(3, -1)
        q, k = (rms_norm(t.unflatten(-1, (4, 16))) for t in (q, k))
        w, g = (self.filter(e) * cut * 0.25).split((64, 16), -1)

        def message(src, dst):
            score = (q[src] * k[dst]).mean(-1, keepdim=True)
            return ((w * v[dst]).unflatten(-1, (4, 16)) * (1 + score)).flatten(1)

        m = _scatter(n, i, j, message(i, j), message(j, i))
        a = a + self.mix(
            _scatter(
                n, i, j, y[..., None] * g[:, None], reverse[..., None] * g[:, None]
            )
        )
        power = torch.log1p(a.square().sum(1))
        dx, gate = self.atom(torch.cat((s, m, power), -1)).split((64, 16), -1)
        return x + dx, a * (1 + gate.tanh()[:, None]), e


class DoubleHelixTrunk(nn.Module):
    """Three atom/bond updates on FF4's cutoff graph, without triplet lists.

    Each bond residual carries a C2 envelope, including the initial state.
    Thus adding a zero-weight pair cannot change a neighbor's angular field.
    ``unified`` exposes bonds to topology/QEq; ``return_bonds`` can expose
    them independently for a pair energy. ``repeat_last`` ties updates 3 and 4.
    """

    num_features = 128
    bond_dim = 64
    degrees = (1, 2, 3, 4)

    def __init__(self, cutoff: float = 4.5, *, unified: bool = False,
                 return_bonds: bool = False, repeat_last: bool = False):
        super().__init__()
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = cutoff
        self.unified = unified
        self.return_bonds = unified or return_bonds
        self.repeat_last = repeat_last
        self.register_buffer("centers", torch.linspace(0, cutoff, 32))
        self.register_buffer(
            "parity", torch.tensor([-1.0] * 3 + [1.0] * 5 + [-1.0] * 7 + [1.0] * 9)
        )
        self.atom_embed = nn.Embedding(119, 64)
        self.init_edge = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 64))
        self.layers = nn.ModuleList(_HelixLayer() for _ in range(3))
        self.project = nn.Linear(80, 128)
        self.readout = nn.Linear(16, 1, bias=False)
        self.high = nn.Linear(64, 2, bias=False)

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
        if use_charge_embed:
            raise ValueError("DoubleHelixTrunk has no charge embedding")
        return self.atom_embed(z).to(dtype=dtype)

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
        x0=None,
        use_charge_embed=False,
        local_q=False,
        compute_q=False,
        edge_gate=None,
    ) -> tuple[Tensor, ...]:
        """Return FF4 scalar, spherical and zero prior features, optionally bonds."""
        if compute_q or use_charge_embed:
            raise ValueError("DoubleHelixTrunk requires downstream charge prediction")
        x = self.init_node_features(z) if x0 is None else x0
        i, j = i_u, j_u
        d = R[j] - R[i]
        r = (d.square().sum(-1) + 1e-30).sqrt()
        cut = hybrid_cutoff(r, self.cutoff, self.cutoff)
        if edge_gate is not None:
            cut = cut * edge_gate
        y = real_sph(d / r[:, None])
        reverse = y * self.parity
        radial = torch.exp(-10 * (r[:, None] - self.centers).square())
        pair = torch.cat((radial, x[i] + x[j], x[i] * x[j]), -1)
        e = self.init_edge(pair) * cut[:, None]
        a = x.new_zeros((x.shape[0], 8, 16))
        for layer in self.layers:
            x, a, e = layer(x, a, e, i, j, y[:, :8], reverse[:, :8], cut[:, None])
        if self.repeat_last:
            x, a, e = self.layers[-1](x, a, e, i, j, y[:, :8], reverse[:, :8], cut[:, None])
        inv = torch.cat((x, torch.log1p(a.square().sum(1))), -1)
        g3, g4 = self.high(e).split(1, -1)
        gate = torch.cat((g3.expand(-1, 7), g4.expand(-1, 9)), -1)
        high = _scatter(x.shape[0], i, j, gate * y[:, 8:], gate * reverse[:, 8:])
        ev = torch.cat((self.readout(a).squeeze(-1), high), -1)
        out = self.project(rms_norm(inv)), ev, x.new_zeros(z.shape)
        return (*out, e) if self.return_bonds else out

    def forward(
        self, z: Tensor, R: Tensor, edges: Tensor, *args, **kwargs
    ) -> tuple[Tensor, ...]:
        """FF4 directed layout: unique pairs followed by their reverses."""
        i, j = edges[:, : edges.shape[1] // 2]
        return self.forward_undirected(z, R, i, j, *args, **kwargs)

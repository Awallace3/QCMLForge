"""Double-Helix atom and bond streams on undirected near pairs."""

import math

import torch
from torch import Tensor, nn


def hybrid_cutoff(r: Tensor, radius: float, outer: float) -> Tensor:
    """Equation (2), B=0.8. Both linear factors use the *outer* radius."""
    # Evaluate in the reversed coordinate to avoid cancellation near zero.
    t = ((radius - r) / (0.2 * radius)).clamp(0, 1)
    return (1 - r / (2 * outer)) * t.pow(3) * (10 + t * (-15 + 6 * t))


def rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Parameter-free RMSNorm along the last axis."""
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)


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
    """Three atom/bond updates on the cutoff graph, without triplet lists.

    Each bond residual carries a C2 envelope, including the initial state.
    Thus adding a zero-weight pair cannot change a neighbor's angular field.
    """

    num_features = 128
    degrees = (1, 2, 3, 4)

    def __init__(self, cutoff: float = 4.5):
        super().__init__()
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = cutoff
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

    def forward(
        self,
        z: Tensor,
        R: Tensor,
        i_u: Tensor,
        j_u: Tensor,
    ) -> tuple[Tensor, Tensor]:
        x = self.atom_embed(z)
        i, j = i_u, j_u
        d = R[j] - R[i]
        r = (d.square().sum(-1) + 1e-30).sqrt()
        cut = hybrid_cutoff(r, self.cutoff, self.cutoff)
        y = real_sph(d / r[:, None])
        reverse = y * self.parity
        radial = torch.exp(-10 * (r[:, None] - self.centers).square())
        pair = torch.cat((radial, x[i] + x[j], x[i] * x[j]), -1)
        e = self.init_edge(pair) * cut[:, None]
        a = x.new_zeros((x.shape[0], 8, 16))
        for layer in self.layers:
            x, a, e = layer(x, a, e, i, j, y[:, :8], reverse[:, :8], cut[:, None])
        inv = torch.cat((x, torch.log1p(a.square().sum(1))), -1)
        g3, g4 = self.high(e).split(1, -1)
        gate = torch.cat((g3.expand(-1, 7), g4.expand(-1, 9)), -1)
        high = _scatter(x.shape[0], i, j, gate * y[:, 8:], gate * reverse[:, 8:])
        ev = torch.cat((self.readout(a).squeeze(-1), high), -1)
        return self.project(rms_norm(inv)), ev

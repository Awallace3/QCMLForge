"""Electronic-state conditioning for a natural-parity double helix."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .hybrid_trunk import hybrid_cutoff
from .so3lr_trunk import rms_norm
from .trunk import real_sph


def _scatter(n, i, j, left, right):
    out = left.new_zeros((n, *left.shape[1:]))
    return out.index_add(0, i, left).index_add(0, j, right)


def _project(field, i, j, y, reverse):
    p = field[i] * y[..., None] + field[j] * reverse[..., None]
    return torch.cat((p[:, :3].sum(1), p[:, 3:].sum(1)), -1)


def _angles(n, i, j, y, reverse, weights):
    """Sum angular moments at both ends, removing the bond's own contribution."""
    moments = _scatter(
        n, i, j, y[..., None] * weights[:, None], reverse[..., None] * weights[:, None]
    )
    self_terms = torch.cat(
        [v.sum(1, keepdim=True) * weights for v in y.square().split((3, 5), 1)], 1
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

    def forward(self, x, a, e, i, j, y, reverse, cut, angular):
        n = x.shape[0]
        s = rms_norm(x)
        env = _angles(n, i, j, y, reverse, self.incident(e))
        axis = _project(a, i, j, y, reverse)
        inp = torch.cat((e, s[i] + s[j], s[i] * s[j], axis, env), -1)
        e = e + cut * self.bond(inp)
        q, k, v = self.qkv(s).chunk(3, -1)
        q, k = (rms_norm(t.unflatten(-1, (4, 16))) for t in (q, k))
        w, g = (self.filter(e) * cut * 0.25).split((64, 16), -1)
        bias = 0 if angular is None else angular(axis).unsqueeze(-1)

        def message(src, dst):
            score = (q[src] * k[dst]).mean(-1, keepdim=True) + bias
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


class _SpinEq(nn.Module):
    """Minimize sum_i (u_i - prior_i)^T W_i^-1 (u_i - prior_i) at fixed totals.

    W is diagonal except in E. Bounding its correlation keeps both the local
    blocks and their sum positive definite. Signed local spins can cancel.
    These latent charges do not replace the downstream physical QEq solve.
    """

    def __init__(self, coupled):
        super().__init__()
        self.prior = nn.Linear(64, 4)
        self.feedback = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64))
        self.cross = nn.Linear(64, 1) if coupled else None

    def forward(self, x, unit, totals):
        s = rms_norm(x)
        q, m, a, b = self.prior(s).unbind(-1)
        a, b = F.softplus(a) + 0.05, F.softplus(b) + 0.05
        c = torch.zeros_like(a)
        if self.cross is not None:
            c = 0.8 * self.cross(s).squeeze(-1).tanh() * (a * b).sqrt()
        sums = totals.new_zeros((len(totals), 5)).index_add(
            0, unit, torch.stack((q, m, a, b, c), -1)
        )
        dq, dm = (totals - sums[:, :2]).unbind(-1)
        aa, bb, cc = sums[:, 2:].unbind(-1)
        det = aa * bb - cc.square()
        u = ((bb * dq - cc * dm) / det)[unit]
        v = ((aa * dm - cc * dq) / det)[unit]
        q, m = q + a * u + c * v, m + c * u + b * v
        return x + self.feedback(torch.stack((q, m, m.square()), -1)), q, m


class _ScalarAttention(nn.Module):
    """Scalar-only four-head pass over existing unique physics pairs."""

    def __init__(self, mode):
        super().__init__()
        self.qkv = nn.Linear(64, 192, bias=False)
        self.mix = nn.Linear(64, 64, bias=False)
        self.radius = nn.Parameter(torch.zeros(4)) if mode == "G" else None
        self.bias = nn.Linear(3, 4, bias=False) if mode == "H" else None
        if self.bias is not None:
            nn.init.zeros_(self.bias.weight)

    def forward(self, x, pos, i, j, charge, spin):
        r = (pos[i] - pos[j]).norm(dim=-1, keepdim=True)
        rc = 11.0 if self.radius is None else 10 + 2 * self.radius.sigmoid()
        t = ((rc - r) / 2).clamp(0, 1)
        w = t**3 * (10 + t * (-15 + 6 * t)) / (1 + r.square())
        q, k, v = self.qkv(rms_norm(x)).unflatten(-1, (3, 4, 16)).unbind(1)
        q, k = rms_norm(q), rms_norm(k)
        bias = 0
        if self.bias is not None:
            bias = self.bias(
                torch.stack(
                    (
                        charge[i] * charge[j],
                        spin[i] * spin[j],
                        spin[i].square() + spin[j].square(),
                    ),
                    -1,
                )
            )

        def message(src, dst):
            gate = 1 + (q[src] * k[dst]).mean(-1) + bias
            return (v[dst] * (w * gate)[..., None]).flatten(1)

        return x + self.mix(_scatter(x.size(0), i, j, message(i, j), message(j, i)))


class FF7Trunk(nn.Module):
    """Three local atom/bond updates with explicit per-unit Q and M−1.

    A broadcasts the electronic state. B/C share the independent constrained
    solve (C adds a training loss externally); D adds a local exchange energy
    in eV; E couples the two constraints. F/G/H are alternative scalar passes,
    I adds initial density moments, J biases the local angular attention.
    """

    num_features = 128
    degrees = (1, 2, 3, 4)
    cutoff = 4.5

    def __init__(self, variant: str, extension: str = "") -> None:
        super().__init__()
        if variant not in tuple("ABCDE") or extension not in ("", *"FGHIJ"):
            raise ValueError("expected FF7 variant A–E and optional extension F–J")
        self.register_buffer("centers", torch.linspace(0, self.cutoff, 32))
        self.register_buffer(
            "parity", torch.tensor([-1.0] * 3 + [1.0] * 5 + [-1.0] * 7 + [1.0] * 9)
        )
        self.atom_embed = nn.Embedding(119, 64)
        self.init_edge = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 64))
        self.layers = nn.ModuleList(_HelixLayer() for _ in range(3))
        self.project = nn.Linear(80, 128)
        self.readout = nn.Linear(16, 1, bias=False)
        self.high = nn.Linear(64, 2, bias=False)
        self.global_state = nn.Linear(2, 64) if variant == "A" else None
        self.eq = None if variant == "A" else _SpinEq(variant == "E")
        if variant == "D":
            self.onsite = nn.Linear(64, 1)
            self.exchange = nn.Linear(64, 1)
        else:
            self.exchange = None
        self.long_range = (
            _ScalarAttention(extension) if extension in ("F", "G", "H") else None
        )
        self.density = nn.Linear(64, 64, bias=False) if extension == "I" else None
        self.angular = nn.Linear(32, 4, bias=False) if extension == "J" else None
        if self.angular is not None:
            nn.init.zeros_(self.angular.weight)

    def forward(
        self,
        z: Tensor,
        pos: Tensor,
        i: Tensor,
        j: Tensor,
        unit: Tensor,
        charge: Tensor,
        unpaired: Tensor,
        ai: Tensor,
        aj: Tensor,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Use unique near pairs i,j and all unique pairs ai,aj, not directed edges."""
        x = self.atom_embed(z)
        totals = torch.stack((charge, unpaired), -1).to(x)
        state = {}
        if self.global_state is not None:
            x = x + rms_norm(self.global_state(totals))[unit]
            count = charge.new_zeros(charge.shape).index_add(
                0, unit, torch.ones_like(unit, dtype=charge.dtype)
            )
            q, m = (totals / count.to(x)[:, None])[unit].unbind(-1)
        d = pos[j] - pos[i]
        r = (d.square().sum(-1) + 1e-30).sqrt()
        cut = hybrid_cutoff(r, self.cutoff, self.cutoff)[:, None]
        y = real_sph(d / r[:, None])
        reverse = y * self.parity
        radial = torch.exp(-10 * (r[:, None] - self.centers).square())
        if self.density is not None:
            weights = radial * cut
            vector = y[:, :3, None] * weights[:, None]
            rho = _scatter(len(x), i, j, weights, weights)
            power = _scatter(len(x), i, j, vector, -vector).square().sum(1)
            x = x + self.density(torch.log1p(torch.cat((rho, power), -1)))
        e = self.init_edge(torch.cat((radial, x[i] + x[j], x[i] * x[j]), -1)) * cut
        a = x.new_zeros((len(x), 8, 16))
        for step, layer in enumerate(self.layers):
            x, a, e = layer(x, a, e, i, j, y[:, :8], reverse[:, :8], cut, self.angular)
            if step == 1:
                if self.eq is not None:
                    x, q, m = self.eq(x, unit, totals)
                    state = {"latent_charge": q, "spin": m}
                if self.long_range is not None:
                    x = self.long_range(x, pos, ai, aj, q, m)
        if self.exchange is not None:
            site = self.onsite(rms_norm(x)).squeeze(-1).tanh() * m.square()
            pair = self.exchange(e).squeeze(-1).tanh() * cut[:, 0] * m[i] * m[j]
            state["spin_atomic_ev"] = site + _scatter(len(x), i, j, pair / 2, pair / 2)
        inv = torch.cat((x, torch.log1p(a.square().sum(1))), -1)
        g3, g4 = self.high(e).split(1, -1)
        gate = torch.cat((g3.expand(-1, 7), g4.expand(-1, 9)), -1)
        high = _scatter(len(x), i, j, gate * y[:, 8:], gate * reverse[:, 8:])
        ev = torch.cat((self.readout(a).squeeze(-1), high), -1)
        return self.project(rms_norm(inv)), ev, state

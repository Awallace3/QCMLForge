"""Short-range AP-Net3 residual in kcal/mol."""

import torch
from torch import Tensor, nn

from .adapter import mlp

COULOMB_KCAL_ANG = 332.0637133  # e^2 / Angstrom in kcal/mol


def switch(x: Tensor, p: int = 6) -> Tensor:
    """Smooth cutoff: 1 at x = 0, 0 (C2) at x >= 1."""
    a, b, c = -(p + 1) * (p + 2) / 2, p * (p + 2), -p * (p + 1) / 2
    s = 1 + a * x**p + b * x ** (p + 1) + c * x ** (p + 2)
    return torch.where(x < 1, s, torch.zeros_like(x))


def fade(r: Tensor, lo: float, hi: float) -> Tensor:
    """Quintic smootherstep: 0 for r <= lo, 1 for r >= hi."""
    t = torch.clamp((r - lo) / (hi - lo), 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def envelope(r: Tensor) -> Tensor:
    """Channel cutoffs in angstrom: electrostatics 5, exchange 4, no induction, dispersion 6."""
    windows = torch.stack(
        [switch(r / 5), switch(r / 4), torch.zeros_like(r), switch(r / 6)], 1
    )
    return windows * (r**-3 * fade(r, 1.0, 1.5))[:, None]


class PairHead(nn.Module):
    """Two symmetric intermolecular message passes and a pair residual."""

    def __init__(self):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, 6.0, 24))
        self.rbf_width = 6.0 / 23
        self.embed = mlp(128 + 6, 64, 64)
        self.vec = nn.Linear(16, 8, bias=False)
        n_pair = 2 * 64 + 24 + 2 * 8 + 4
        self.inter = nn.ModuleList(mlp(n_pair, 64, 64) for _ in range(2))
        self.readout = mlp(n_pair, 64, 4, 3)

    def forward(self, b: dict, h: Tensor, u: Tensor, extras: dict) -> Tensor:
        dt = h.dtype
        R = b["R"].to(dt)
        keep = b["short_pairs"]
        i, j = b["ai"][keep], b["aj"][keep]
        d = R[j] - R[i]
        r = d.norm(dim=-1)
        rhat = d / r.clamp_min(1e-6)[:, None]
        phys = torch.stack(
            [
                extras["q"],
                torch.log(extras["alpha_iso"].clamp_min(1e-6)),
                torch.log(extras["beta"].clamp_min(1e-6)),
                extras["n_act"],
                extras["nu"],
                extras["cn"],
            ],
            1,
        ).to(dt)
        x = self.embed(torch.cat([h, phys], 1))
        vp = self.vec(u)  # (N, 3, n_vec)
        dir_i = torch.einsum("pan,pa->pn", vp[i], rhat)
        dir_j = torch.einsum("pan,pa->pn", vp[j], -rhat)
        q = extras["q"].to(dt)
        cls = torch.asinh(
            torch.stack(
                [
                    COULOMB_KCAL_ANG * q[i] * q[j] / r,
                    extras["exch_pair"][keep].to(dt),
                    extras["disp_pair"][keep].to(dt),
                    extras["ct_pair"][keep].to(dt),
                ],
                1,
            )
        )
        rbf = torch.exp(-(((r[:, None] - self.centers.to(dt)) / self.rbf_width) ** 2))
        env = switch(r / 6.0)[:, None]

        def pair(xx):
            fwd = torch.cat([xx[i], xx[j], rbf, dir_i, dir_j, cls], 1)
            rev = torch.cat([xx[j], xx[i], rbf, dir_j, dir_i, cls], 1)
            return fwd, rev

        for layer in self.inter:
            fwd, rev = pair(x)
            x = x + torch.zeros_like(x).index_add(0, i, layer(fwd) * env).index_add(
                0, j, layer(rev) * env
            )
        fwd, rev = pair(x)
        cutoff = envelope(r)
        e = (self.readout(fwd) + self.readout(rev)) * cutoff
        return (
            e.new_zeros((b["slots"].shape[0], 4))
            .index_add(0, b["pair_dimer"][keep], e)
            .double()
        )

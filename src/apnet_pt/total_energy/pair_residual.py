"""Shared short-range residual for FF5 energy and SAPT supervision."""

import torch
from torch import Tensor, nn

from ..ff1.trunk import GaussianRBF
from ..ff2.physics import transverse_invariants


class PairResidual(nn.Module):
    """Predict additive elst, exch, ind and disp in kcal/mol per unordered pair.

    Only shared (pre-fork) properties enter the network, so the correction is
    identical on the TE and SAPT routes even after the property heads diverge.
    No monomer labels, theory index or fragment-specific features are used.

    With ``angular=True``, the axial hidden state also predicts four
    coefficients per component for the relative transverse dipole and
    quadrupole orientations. The new branch starts at exactly zero.
    Optional ``inner=(start, end)`` in Å switches only that branch on
    smoothly from zero at start to full strength at end.
    ``bond_dim`` enables a zero-initialized correction from invariant
    undirected bond states in the same order as ``i, j``.
    ``edge_dim`` conditions the first hidden layer on symmetric edge inputs.
    ``message`` exchanges projected node features once along the supplied
    edges, applying the same smooth cutoff before neighbor aggregation.
    """

    cutoff = 4.5
    switch_on = 3.8

    def __init__(
        self, n_feat: int, *, angular: bool = False,
        inner: tuple[float, float] | None = None,
        bond_dim: int = 0,
        edge_dim: int = 0,
        message: bool = False,
    ) -> None:
        super().__init__()
        if inner is not None:
            if not angular:
                raise ValueError("inner switch requires angular=True")
            if len(inner) != 2 or not 0 <= inner[0] < inner[1] <= self.switch_on:
                raise ValueError("inner switch must satisfy 0 <= start < end <= 3.8 Å")
        self.inner = inner
        self.project = nn.Linear(n_feat, 32)
        self.rbf = GaussianRBF(16, self.cutoff)
        self.net = nn.Sequential(
            nn.Linear(2 * (32 + 3) + 16, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.angular = nn.Linear(64, 4 * 4) if angular else None
        if self.angular is not None:
            nn.init.zeros_(self.angular.weight)
            nn.init.zeros_(self.angular.bias)
        self.bond = None
        if bond_dim:
            self.bond = nn.Sequential(nn.Linear(bond_dim, 64), nn.SiLU(), nn.Linear(64, 4))
            nn.init.zeros_(self.bond[-1].weight)
            nn.init.zeros_(self.bond[-1].bias)
        self.edge = nn.Linear(edge_dim, 64, bias=False) if edge_dim else None
        self.message = (
            nn.Sequential(nn.Linear(32 + 16, 32), nn.SiLU(), nn.Linear(32, 32))
            if message else None
        )

    def forward(
        self,
        pos: Tensor,
        h: Tensor,
        q: Tensor,
        mu: Tensor,
        th: Tensor,
        i: Tensor,
        j: Tensor,
        bond: Tensor | None = None,
        edge: Tensor | None = None,
    ) -> Tensor:
        """Return one four-vector per near pair, with positions in Å."""
        diff = pos[j] - pos[i]
        r = diff.norm(dim=-1)
        unit = (diff / r.clamp_min(1e-8)[:, None]).to(h.dtype)
        radial = self.rbf(r.to(h.dtype))
        # Evaluate from the zero end to avoid cancellation close to cutoff.
        t = ((self.cutoff - r) / (self.cutoff - self.switch_on)).clamp(0, 1)
        switch = t.pow(3) * (10 + t * (6 * t - 15))
        projected = self.project(h)
        if self.message is not None:
            env = switch.to(h.dtype)[:, None]
            to_i = self.message(torch.cat((projected[j], radial), -1)) * env
            to_j = self.message(torch.cat((projected[i], radial), -1)) * env
            projected = projected.index_add(0, i, to_i).index_add(0, j, to_j)
        nodes = torch.cat((projected, q.to(h.dtype)[:, None]), dim=-1)

        def endpoint(index: Tensor, axis: Tensor) -> Tensor:
            dip = (mu[index].to(h.dtype) * axis).sum(-1, keepdim=True)
            quad = (th[index].to(h.dtype) * axis[:, None, :]).sum(-1)
            axial = (quad * axis).sum(-1, keepdim=True)
            return torch.cat((nodes[index], dip, axial), dim=-1)

        a, b = endpoint(i, unit), endpoint(j, -unit)
        # Squared differences avoid the cusp of |a-b| in force training.
        inputs = torch.cat((a + b, (a - b).square(), radial), -1)
        if self.edge is not None:
            if edge is None:
                raise ValueError("missing pair-aligned edge features")
            hidden = self.net[1:-1](self.net[0](inputs) + self.edge(edge))
            delta = self.net[-1](hidden)
        elif self.angular is None:
            delta = self.net(inputs)
        else:
            hidden = self.net[:-1](inputs)
            delta = self.net[-1](hidden)
        if self.bond is not None:
            if bond is None:
                raise ValueError("missing pair-aligned bond features")
            delta = delta + self.bond(bond)
        if self.angular is None:
            return delta * switch.to(h.dtype)[:, None]
        dip, quad = mu.to(h.dtype), th.to(h.dtype)
        omega = transverse_invariants(unit, dip[i], quad[i], dip[j], quad[j])
        # Bound the contractions smoothly for large ionic multipoles.
        coeff = self.angular(hidden).reshape(-1, 4, 4)
        twist = (coeff * omega.tanh()[:, None, :]).sum(-1)
        if self.inner is not None:
            start, end = self.inner
            u = ((r - start) / (end - start)).clamp(0, 1)
            gate = u.pow(3) * (10 + u * (6 * u - 15))
            twist = twist * gate.to(h.dtype)[:, None]
        return (delta + twist) * switch.to(h.dtype)[:, None]

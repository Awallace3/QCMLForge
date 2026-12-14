"""Local scalar/vector tensor products followed by longer-range scalar messages.

Based on Picha et al., arXiv:2612.01844v1 §2. The FF4 interface additionally
needs a local spherical feature per degree, not just atom-wise scalars.
"""

import math

import torch
from torch import Tensor, nn

from .so3lr_trunk import real_sph_degrees, rms_norm


def hybrid_cutoff(r: Tensor, radius: float, outer: float) -> Tensor:
    """Equation (2), B=0.8. Both linear factors use the *outer* radius."""
    # Evaluate in the reversed coordinate to avoid cancellation near zero.
    t = ((radius - r) / (0.2 * radius)).clamp(0, 1)
    return (1 - r / (2 * outer)) * t.pow(3) * (10 + t * (-15 + 6 * t))


class HybridTrunk(nn.Module):
    """PEANUT-style trunk with a 128-scalar, l=1..4 FF4 output interface.

    Supply all edges within ``cutoff`` in Angstrom. Only element embeddings
    are used; charge equilibration is performed downstream by FF4.
    ``depthwise=True`` ties output and input channel indices in the four
    local paths (Liang et al., arXiv:2607.01408v2, Eq. 34). The angular
    contractions remain Cartesian; there are no nonzero spin sectors.
    ``group_size`` allows dense mixing within contiguous blocks of this
    many channels, from 1 (depthwise) to 32 (dense, default).
    """

    num_features = 128
    degrees = (1, 2, 3, 4)

    def __init__(
        self,
        short: float = 3.0,
        cutoff: float = 4.5,
        *,
        depthwise: bool = False,
        group_size: int | None = None,
    ):
        super().__init__()
        if not 0 < short < cutoff:
            raise ValueError("expected 0 < short < cutoff")
        self.short = short
        self.cutoff = cutoff
        if group_size is None:
            group_size = 1 if depthwise else 32
        if type(group_size) is not int or group_size <= 0 or 32 % group_size:
            raise ValueError("group_size must be a positive divisor of 32")
        if depthwise and group_size != 1:
            raise ValueError("depthwise=True requires group_size=1")
        self.depthwise = group_size == 1
        self.path_fan_in = group_size
        self.atom_embed = nn.Embedding(119, 32)
        self.register_buffer("centers", torch.linspace(0, cutoff, 32))
        self.radial = nn.Sequential(
            nn.Linear(32, 64, bias=False),
            nn.SiLU(),
            nn.Linear(64, 64, bias=False),
            nn.SiLU(),
            nn.Linear(64, 4 * 32 * self.path_fan_in, bias=False),
        )
        for layer in self.radial:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=1 / math.sqrt(layer.in_features))
        self.squash = nn.Linear(2 * 32 * 32, 32, bias=False)
        self.scalar = nn.ModuleList(
            nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 32))
            for _ in range(2)
        )
        self.project = nn.Linear(32, self.num_features)
        self.angular = nn.Linear(64, 4)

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
        """Return the geometry-independent embedding for FF4's split VJP."""
        if use_charge_embed:
            raise ValueError("HybridTrunk requires use_charge_embed=False")
        return self.atom_embed(z).to(dtype=dtype)

    def _local(
        self,
        s: Tensor,
        i: Tensor,
        j: Tensor,
        u: Tensor,
        rbf: Tensor,
        c: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Cartesian form of the four parity-allowed 0e/1o TP paths."""
        v = s.new_zeros((s.size(0), 32, 3))
        # Share the radial weights over both residual steps. Unit vectors
        # absorb the l=1 component/CG normalization up to constant scales.
        w = self.radial(rbf) * (c[:, None] / math.sqrt(2 * self.path_fan_in))
        size = self.path_fan_in
        groups = 32 // size
        shape = (groups, size, size) if 1 < size < 32 else (32, size)
        ss, vs, sv, vv = w.view(-1, 4, *shape).unbind(1)
        for _ in range(2):
            sj, vj = s[j, :, None], v[j]
            dot = vj @ u[:, :, None]
            if self.depthwise:
                ds = ss * sj + vs * dot
                dv = (sv * sj) * u[:, None, :] + vv * vj
            elif size < 32:
                sj = sj.unflatten(1, (groups, size))
                dot = dot.unflatten(1, (groups, size))
                vj = vj.unflatten(1, (groups, size))
                ds = (ss @ sj + vs @ dot).flatten(1, 2)
                dv = ((sv @ sj) * u[:, None, None, :] + vv @ vj).flatten(1, 2)
            else:
                ds = ss @ sj + vs @ dot
                dv = (sv @ sj) * u[:, None, :] + vv @ vj
            s = s.index_add(0, i, ds.squeeze(-1))
            v = v.index_add(0, i, dv)

        # FF4 adapter side output: local invariant gates times real Y_lm.
        gates = self.angular(torch.cat((s[j], rbf), -1)) * c[:, None]
        g = torch.cat(
            [
                gates[:, k : k + 1].expand(-1, 2 * l + 1)
                for k, l in enumerate(self.degrees)
            ],
            -1,
        )
        ev = s.new_zeros((s.size(0), 24)).index_add(
            0, i, g * real_sph_degrees(u, self.degrees)
        )
        gram = torch.cat(
            (s[:, :, None] * s[:, None, :], v @ v.transpose(1, 2) / math.sqrt(3)), 1
        )
        return self.squash(gram.flatten(1)), ev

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
        """Return invariant features, spherical features and an unused zero prior."""
        if compute_q or use_charge_embed:
            raise ValueError("HybridTrunk has no SO3LR charge head or charge embedding")
        s = self.init_node_features(z) if x0 is None else x0
        i, j = edges
        delta = R[j] - R[i]
        r = delta.square().sum(-1).clamp_min(1e-16).sqrt()
        rbf = torch.exp(-10 * (r[:, None] - self.centers).square())
        cs = hybrid_cutoff(r, self.short, self.cutoff)
        cl = hybrid_cutoff(r, self.cutoff, self.cutoff)
        if edge_gate is not None:
            cs, cl = cs * edge_gate, cl * edge_gate
        # Eager: prune before the dense TP. Compiled: avoid a data-dependent
        # edge count; the compact support gives the identical mathematical sum.
        short = slice(None) if torch.compiler.is_compiling() else r < self.short
        u = delta[short] / r[short, None]
        h, ev = self._local(s, i[short], j[short], u, rbf[short], cs[short])
        for layer in self.scalar:
            messages = layer(torch.cat((h[j], rbf), -1)) * cl[:, None]
            h = h.index_add(0, i, messages)
        return self.project(rms_norm(h)), ev, h.new_zeros(z.shape)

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
        """Expand each unordered FF4 pair to the two message directions."""
        edges = torch.stack((torch.cat((i_u, j_u)), torch.cat((j_u, i_u))))
        gate = None if edge_gate is None else edge_gate.repeat(2)
        return self(z, R, edges, edge_gate=gate, **kwargs)

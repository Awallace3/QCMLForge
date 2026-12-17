"""Node-factorized solid-harmonic attention (E2Former, arXiv:2501.19216).

Natural parity, l <= 2. Use Cartesian intertwiners instead of rotating into
SO(2) frames: no pole singularities and no custom force backward. Only scalar
attention, weighted gathers and the high-degree readout live on the edges.
"""

import math

import torch
from torch import Tensor, nn

from .so3lr_trunk import real_sph_degrees, rms_norm


def _coefficients() -> tuple[Tensor, Tensor, Tensor]:
    """Real CG maps and the folded Racah transform, built once in float64."""
    eye = torch.eye(3, dtype=torch.double)
    x, y, z = eye
    # Orthonormal symmetric traceless matrices in real_sph's m=-2..2 order.
    stf = torch.stack(
        [
            (x.outer(y) + y.outer(x)) / math.sqrt(2),
            (y.outer(z) + z.outer(y)) / math.sqrt(2),
            (3 * z.outer(z) - eye) / math.sqrt(6),
            (x.outer(z) + z.outer(x)) / math.sqrt(2),
            (x.outer(x) - y.outer(y)) / math.sqrt(2),
        ]
    )
    # K(d) = I + P(d) + Q(d,d) on (scalar, vector, STF).
    op = eye.new_zeros(8, 9, 9)
    op[:3, 0, 1:4] = op[:3, 1:4, 0] = eye
    op[:3, 4:, 1:4] = stf.transpose(0, 1)
    op[:3, 1:4, 4:] = stf.permute(1, 2, 0)
    op[3:, 1:4, 1:4] = stf
    op[3:, 4:, 0] = torch.eye(5)

    # Q(j-i,j-i)'s mixed term acts on j*s and M=j outer v. Recouple
    # [v x [j x i]_2]_1 to [[j x v]_k x i]_1, k=0,1,2. With Cartesian
    # projectors the coefficients are 2(2*2+1){1 1 k; 1 1 2}. The axial
    # intermediate (k=1) is essential even for natural-parity outputs.
    identity = torch.eye(9, dtype=eye.dtype).reshape(3, 3, 3, 3)
    trace = torch.einsum("ab,cd->abcd", eye, eye) / 3
    axial = (identity - identity.transpose(0, 1)) / 2
    projectors = torch.stack((trace, axial, identity - trace - axial))
    six_j = eye.new_tensor([1 / 3, 1 / 6, 1 / 30])
    racah = torch.einsum("k,kabcd->bacd", 10 * six_j, projectors)
    cross = eye.new_zeros(3, 9, 12)
    cross[:, 1:4, 3:] = racah.flatten(2)
    cross[:, 4:, :3] = 2 * stf.transpose(0, 1)
    return stf, op.flatten(1), cross.flatten(1)


class _Attention(nn.Module):
    """Four scalar Q/K heads with eight depthwise tensor value channels."""

    def __init__(self, first: bool):
        super().__init__()
        self.qk = nn.Linear(128, 64, bias=False)
        self.bias = nn.Linear(32, 4)
        self.value = nn.Linear(128, 40)
        self.mix = None if first else nn.Linear(8, 8, bias=False)
        self.update = nn.Sequential(nn.Linear(176, 320), nn.SiLU(), nn.Linear(320, 144))

    def forward(self, s, a, i, j, radial, cut, operators):
        norm = rms_norm(s)
        q, k = self.qk(norm).reshape(-1, 2, 4, 8).unbind(1)
        logits = (q[i] * k[j]).sum(-1) / math.sqrt(8) + self.bias(radial)
        # Bounded softmax with a unit null neighbor, so removing the last
        # edge at cutoff also preserves all three derivatives.
        weight = cut[:, None] * torch.exp(4 * torch.tanh(logits / 4))
        denom = s.new_ones((s.shape[0], 4)).index_add(0, i, weight)
        alpha = weight / denom[i]
        scalar, tensor = self.value(norm).split((32, 8), -1)
        msg = scalar[j].unflatten(-1, (4, 8)) * alpha[:, :, None]
        pooled = torch.zeros_like(scalar).index_add(0, i, msg.flatten(1))
        h = torch.cat((tensor[:, None], a if self.mix is None else self.mix(a)), 1)
        out = E2FormerTrunk.aggregate(h, i, j, alpha, operators)
        a = a + out[:, 1:]
        power = torch.log1p(a.square().sum(1))
        ds, gate = self.update(torch.cat((norm, pooled, out[:, 0], power), 1)).split(
            (128, 16), 1
        )
        g1, g2 = (1 + gate.tanh()[:, None]).chunk(2, -1)
        return s + ds, torch.cat((a[:, :3] * g1, a[:, 3:] * g2), 1)


class _RoleRouter(nn.Module):
    """Soft light/polar role embeddings from species and radial context.

    A weak H/C prior is overridable by local chemistry. FF4 does not supply
    site charges before the trunk, so ionic environments must be inferred;
    neither fragment labels nor downstream charges enter the router.
    """

    def __init__(self):
        super().__init__()
        self.neighbor = nn.Linear(128, 32, bias=False)
        self.score = nn.Sequential(nn.Linear(160, 32), nn.SiLU(), nn.Linear(32, 1))
        self.roles = nn.Parameter(torch.empty(2, 128))
        nn.init.normal_(self.roles, std=0.1)

    def forward(self, s, z, i, j, weights):
        neighbor = self.neighbor(s)
        context = torch.zeros_like(neighbor).index_add(0, i, neighbor[j] * weights)
        logits = self.score(torch.cat((s, context), 1))
        light = ((z == 1) | (z == 6)).to(s.dtype)[:, None]
        polar = torch.sigmoid(logits + 1 - 2 * light)
        return s + (1 - polar) * self.roles[0] + polar * self.roles[1]


class E2FormerTrunk(nn.Module):
    """Three node-centric attention layers with the FF4 feature interface."""

    num_features = 128
    degrees = (1, 2, 3, 4)

    def __init__(self, cutoff: float = 4.5, *, role: bool = False):
        super().__init__()
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        self.cutoff = cutoff
        stf, op, cross = _coefficients()
        self.register_buffer("stf", stf)
        self.register_buffer("op", op)
        self.register_buffer("cross", cross)
        self.register_buffer("centers", torch.linspace(0, cutoff, 32))
        self.atom_embed = nn.Embedding(119, 128)
        self.blocks = nn.ModuleList(_Attention(layer == 0) for layer in range(3))
        self.project = nn.Linear(136, 128)
        self.readout = nn.Linear(8, 1, bias=False)
        self.extra = nn.Linear(128, 2)
        self.radial_gate = nn.Linear(32, 2, bias=False)
        # Keep all shared parameter draws and base checkpoint keys identical.
        self.router = _RoleRouter() if role else None

    def operators(self, r: Tensor) -> tuple[Tensor, Tensor]:
        """Pack node polynomials once for all layers, never per edge."""
        rr = (r[:, :, None] * r[:, None]).flatten(1)
        quad = rr @ self.stf.to(r.dtype).flatten(1).T
        op = self.op.to(r.dtype)
        p = (r @ op[:3]).unflatten(1, (9, 9))
        q = (quad @ op[3:]).unflatten(1, (9, 9))
        cross = (r @ self.cross.to(r.dtype)).unflatten(1, (9, 12))
        return p + q, torch.cat((q - p, -cross), 2)

    @staticmethod
    def aggregate(
        h: Tensor, i: Tensor, j: Tensor, alpha: Tensor, operators: tuple[Tensor, Tensor]
    ) -> Tensor:
        """Exactly sum alpha_ij K(r_j-r_i) h_j via two node contractions."""
        send, receive = operators
        # P's scalar->vector subblock equals r.
        r = send[:, 1:4, 0]
        moments = torch.cat(
            (
                r[:, :, None] * h[:, :1],
                (r[:, :, None, None] * h[:, None, 1:4]).flatten(1, 2),
            ),
            1,
        )
        values = torch.cat((h, moments, send @ h), 1)
        weighted = values[j].unflatten(-1, (4, 2)) * alpha[:, None, :, None]
        summed = torch.zeros_like(values).index_add(0, i, weighted.flatten(2))
        return summed[:, :9] + summed[:, 21:] + receive @ summed[:, :21]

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
        """Element-only initialization; FF4 owns charge equilibration."""
        if use_charge_embed:
            raise ValueError("E2FormerTrunk requires use_charge_embed=False")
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
        """Use both edge directions; positions and cutoff are in Angstrom."""
        if compute_q or use_charge_embed:
            raise ValueError("E2FormerTrunk has no charge prior or embedding")
        s = self.init_node_features(z) if x0 is None else x0
        i, j = edges
        delta = R[j] - R[i]
        d = delta.square().sum(-1).clamp_min(1e-16).sqrt()
        t = ((self.cutoff - d) / (0.2 * self.cutoff)).clamp(0, 1)
        cut = t.pow(4) * (35 + t * (-84 + t * (70 - 20 * t)))
        if edge_gate is not None:
            cut = cut * edge_gate
        radial = torch.exp(-10 * (d[:, None] - self.centers).square())
        if self.router is not None:
            s = self.router(s, z, i, j, radial * cut[:, None])
        # A common origin cancels exactly, including on inter-monomer edges.
        operators = self.operators((R - R.mean(0)) * (2 / self.cutoff))
        a = s.new_zeros((s.shape[0], 8, 8))
        for block in self.blocks:
            s, a = block(s, a, i, j, radial, cut, operators)
        inv = torch.cat((s, torch.log1p(a.square().sum(1))), 1)
        low = self.readout(a).squeeze(-1)
        # Cartesian xyz -> real m=-1,0,1 order yzx.
        low = torch.cat((low[:, 1:3], low[:, :1], low[:, 3:]), 1)
        y = real_sph_degrees(delta / d[:, None], (3, 4))
        g = (self.extra(s)[j] + self.radial_gate(radial)) * cut[:, None]
        high = torch.cat((g[:, :1] * y[:, :7], g[:, 1:] * y[:, 7:]), 1)
        high = s.new_zeros((s.shape[0], 16)).index_add(0, i, high)
        return (
            self.project(rms_norm(inv)),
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
        """Expand unique pairs and their optional differentiable gates."""
        edges = torch.stack((torch.cat((i_u, j_u)), torch.cat((j_u, i_u))))
        gate = None if edge_gate is None else edge_gate.repeat(2)
        return self(z, R, edges, edge_gate=gate, **kwargs)

"""Shared intramonomer PaiNN parameter heads and an FF-3 dispersion readout."""
import torch
from torch import nn
from torch.nn.functional import softplus

from .AtomModels.ap2_atom_model import DistanceLayer
from .ff1 import elements
from .ff1.physics import dispersion_pairs
from .ff1.trunk import ANG2BOHR
from .ff1.model import H2KCAL


def mlp(n, w, k):
    return nn.Sequential(nn.Linear(n, w), nn.SiLU(), nn.Linear(w, k))


class CompactHeads(nn.Module):
    """One scalar/vector message pass; directed intramonomer edge harmonics
    are assembled by the energy evaluator from the invariant edge weights."""
    def __init__(self, width, n_rbf=8, cutoff=5.):
        super().__init__()
        w = self.width = width
        self.cutoff = cutoff
        self.embed = nn.Embedding(119, w)
        self.distance = DistanceLayer(n_rbf, cutoff)
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(phi=mlp(w, w, 3*w), filt=nn.Linear(n_rbf, 3*w),
                               U=nn.Linear(w, w, bias=False), V=nn.Linear(w, w, bias=False),
                               upd=mlp(2*w, w, 3*w), norm=nn.LayerNorm(w))) for _ in range(3)])
        self.node = nn.ModuleDict({k: mlp(w, w, len(scales)) for k, scales in
                                   self.node_scales.items()})
        self.edge = nn.ModuleDict({k: mlp(2*w+n_rbf, w, n)
                                   for k, n in dict(mom=2, exch=3, ind=3).items()})
        with torch.no_grad():
            for k, scales in self.node_scales.items():
                final = self.node[k][-1]
                final.weight.mul_(final.weight.new_tensor(scales)[:, None])
                final.bias.zero_()
            for k, head in self.edge.items():
                head[-1].weight.mul_(.01 if k == "ind" else 0.)
                head[-1].bias.zero_()

    node_scales = dict(mom=[0.], cloud=[.01, 0.], exch=[0., 0.],
                       ind=[.01, 0., 0.], ct=[.01, 0.], disp=[.01, .01])

    def forward(self, z, R, edge_index):
        h = self.embed(z.long())
        v = h.new_zeros((len(h), 3, self.width))
        i, j = edge_index
        vec = R.to(h)[i] - R.to(h)[j]
        d = vec.norm(dim=-1)
        unit = vec / d.clamp_min(1e-12)[:, None]
        x = (d / self.cutoff).clamp(max=1)
        cut = (1 - 28*x**6 + 48*x**7 - 21*x**8)[:, None]
        rbf = self.distance(d)
        for b in self.blocks:
            ds, dv, dr = (b.phi(h)[i] * b.filt(rbf) * cut).chunk(3, dim=-1)
            h = h.index_add(0, j, ds)
            v = v.index_add(0, j, v[i]*dv[:, None] + unit[:, :, None]*dr[:, None])
            u, t = b.U(v), b.V(v)
            vv, sv, ss = b.upd(torch.cat([h, (t.square().sum(1)+1e-8).sqrt()], -1)).chunk(3, -1)
            v = v + vv[:, None]*u
            h = b.norm(h + sv*(u*t).sum(1) + ss)
        pair = torch.cat([h[i], h[j], rbf], -1)
        return ({k: head(h) for k, head in self.node.items()},
                {k: head(pair)*cut for k, head in self.edge.items()})


class SharedFF3Dispersion(nn.Module):
    """Element-anchored alpha/eta variant; no shell or second atom encoder.
    Input pair distances in angstrom, output negative pair energies in kcal/mol."""
    def __init__(self):
        super().__init__()
        for k in ("alpha_free", "eta_free", "r42"):
            self.register_buffer(k, torch.tensor(elements.table(k), dtype=torch.float64))
        self.raw = nn.Parameter(torch.tensor([.4, 4.4, 1.], dtype=torch.float64).expm1().log())

    def forward(self, delta, z, r_ang, i, j):
        af, ef, r42 = self.alpha_free[z], self.eta_free[z], self.r42[z]
        da, de = (2.*torch.tanh(delta/2.)).unbind(-1)
        a, eta = af*da.exp(), ef*de.exp()
        a1, a2, s8 = softplus(self.raw).unbind()
        pair, _ = dispersion_pairs(r_ang*ANG2BOHR, a[i], a[j], eta[i], eta[j],
                                   r42[i], r42[j], af[i], af[j], a1, a2+.5, s8)
        return pair*H2KCAL

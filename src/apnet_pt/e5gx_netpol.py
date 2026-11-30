"""FF-3 shell response for a force field that supplies its own permanent moments
and exchange wall. No second charge model, encoder or exchange energy."""
import math

import torch
from torch import nn
from torch.nn.functional import softplus

from .e5gx_compact import SharedFF3Dispersion
from .ff1 import elements
from .ff1.model import EPS_ALPHA, EPS_EL, FF1Model, H2KCAL, default_element_init, phi_tau
from .ff1.trunk import ANG2BOHR
from .ff2 import physics
from .ff2.kernels import safe_unit
from .ff2.model import A_POL_FIELD_MAX, A_POL_FIELD_MIN, FF2Model


class ShellNetPol(SharedFF3Dispersion):
    """Inputs: Å, atomic-unit moments, corrected atom charges, kcal/mol wall.
    Reuses FF-3's Aufbau alpha/eta, direct field, variational dipole solve,
    wall-bounded donor/acceptor CT and BJ pair kernels."""
    physics_dtype = torch.float64
    element_alpha_eta = False
    gammas = FF1Model.gammas
    alpha_eta = FF2Model.alpha_eta

    def __init__(self):
        super().__init__()
        for k in ("z_act", "z_sub", "z_val", "alpha_core", "d_alpha_sub",
                  "d_alpha_val", "eta_cat"):
            self.register_buffer(k, torch.tensor(elements.table(k), dtype=torch.float64))
        init = default_element_init()
        for k in ("D", "C", "B"):
            self.register_buffer(k, torch.tensor(init[k], dtype=torch.float64))
        self.gamma_raw = nn.Parameter(torch.zeros(elements.MAX_Z + 1, 2, dtype=torch.float64))
        self.direct_raw = nn.Parameter(torch.tensor(
            math.log((.70-A_POL_FIELD_MIN)/(A_POL_FIELD_MAX-.70)), dtype=torch.float64))

    def forward(self, batch, q, mu, th, response, donor, wall):
        z, i, j = batch["z"], batch["ai"], batch["aj"]
        # E5g-x owns the conserved charge. Smooth positivity only for the
        # response population proxy (not the charge used in either energy).
        n = phi_tau(self.z_act[z] - q)
        zs, zv = self.z_sub[z], self.z_val[z]
        nv = torch.where(zs > 0, phi_tau(n-zs)-phi_tau(-zs), n)
        da, de = response.unbind(-1)
        a, eta = self.alpha_eta(z, (n-nv)/zs.clamp_min(1.), nv/zv,
                                .7*torch.tanh(da/.7), .5*torch.tanh(de/.5))
        R = batch["R"].double()*ANG2BOHR
        r, u = safe_unit(R[j]-R[i])
        g = (z-q).square()/((z-q).square()+EPS_EL**2)
        S = (g*(a+EPS_ALPHA).sqrt())[:, None, None]*torch.eye(3, device=z.device, dtype=a.dtype)
        beta = physics.beta_pol(a)
        direct = A_POL_FIELD_MIN + (A_POL_FIELD_MAX-A_POL_FIELD_MIN)*self.direct_raw.sigmoid()
        bf = beta*(direct/physics.A_POL)**(1./3.)
        rec, src = torch.cat((i, j)), torch.cat((j, i))
        field_pair = physics.permanent_field_net(torch.cat((r, r)), torch.cat((-u, u)),
                                                 bf[rec], bf[src], q[src], mu[src], th[src])
        field = torch.zeros_like(R).index_add(0, rec, field_pair)
        pol, dip = physics.polarization(R, S, beta, field, batch)
        d, c, b = donor.unbind(-1)
        D = g*self.D[z]*(1.5*torch.tanh(d/1.5)).exp()
        C = g*self.C[z]*(1.5*torch.tanh(c/1.5)).exp()
        B = self.B[z]*(.8+.2*b.sigmoid())
        ct = physics.charge_transfer_pairs(r, wall/H2KCAL, z[i].double(), z[j].double(),
                                           D[i]*C[j]+D[j]*C[i], B[i], B[j])
        a1, a2, s8 = softplus(self.raw).unbind()
        disp, _ = physics.dispersion_pairs(r, a[i], a[j], eta[i], eta[j], self.r42[z[i]],
                                           self.r42[z[j]], self.alpha_free[z[i]],
                                           self.alpha_free[z[j]], a1, .5+a2, s8)
        return pol*H2KCAL, ct*H2KCAL, disp*H2KCAL, dip, field

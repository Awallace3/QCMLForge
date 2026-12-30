"""The frozen polarizable model underneath the AP-Net3 correction."""

import math

import torch
from torch import Tensor, nn

from . import physics
from .adapter import ANG2BOHR, EPS_U, SO3LRFeatureTrunk, mlp
from .charges import monomer_populations
from .kernels import safe_unit

H2KCAL = 627.5095
SIGMA_MIN = 0.05
EPS_EL = 1e-2
TAU_AUF = 1e-2
EPS_N = 1e-6
PSI_L_SPLIT = 20.0  # psi takes the direct power difference above this L
EPS_ALPHA = 1e-12
BETA_DEF_BOUND = 0.7  # |log(beta_def/beta)| from the per-atom head
SCALAR_HEADS = {
    "beta": 0.5,
    "A": 1.5,
    "B": 0.4,
    "alpha": 0.7,
    "eta": 0.5,
    "D": 1.5,
    "C": 1.5,
    "eta_B": 4.0,
}
VECTOR_HEADS = {"pre": 0.35, "B": 0.30, "ex": 0.35, "D": 0.35, "C": 0.35}
TENSOR_HEADS = {"pre": 0.35, "B": 0.30, "ex": 0.35, "D": 0.35, "C": 0.35, "alpha": 0.35}
GUESS_NAMES = ("beta", "A", "B", "D", "C")


def phi_tau(u: Tensor, tau: float = TAU_AUF) -> Tensor:
    return 0.5 * (u + torch.sqrt(u * u + tau * tau))


def psi(x: Tensor, gamma: Tensor, eps: float = EPS_N) -> Tensor:
    """(x^2 + eps^2)^(gamma/2) - eps^gamma: autograd-safe x^gamma, psi(0) = 0.

    Near 0 it is eps^g expm1(L), L = (g/2) log1p(x^2/eps^2): no cancellation,
    exactly 0 at x = 0.  expm1(L) alone overflows float32 once L > 88 (gamma
    ~ 6 at x ~ 1, reachable by the element prefit) while eps^g stays finite,
    so above PSI_L_SPLIT the difference of powers is taken directly; there
    the cancellation is at most e^-PSI_L_SPLIT relative.  Each branch sees
    only its own clamped L, so neither feeds inf into the other's gradient.
    """
    L = 0.5 * gamma * torch.log1p((x / eps) ** 2)
    small = eps**gamma * torch.expm1(L.clamp(max=PSI_L_SPLIT))
    large = torch.exp(0.5 * gamma * torch.log(x * x + eps * eps)) - eps**gamma
    return torch.where(L <= PSI_L_SPLIT, small, large)


def _softplus_inv(y: float) -> float:
    return math.log(math.expm1(y))


A_POL_FIELD_MIN = 0.15
A_POL_FIELD_MAX = 2.50
QEQ_N_FLOOR = 0.05


def norm_cap(x: Tensor, rho: Tensor, dims: tuple[int, ...]) -> Tensor:
    """FF-1's ``norm_cap`` with a per-head bound ``rho`` on the last axis."""
    n = torch.sqrt((x * x).sum(dims, keepdim=True) + EPS_U**2)
    return x * (rho * torch.tanh(n / rho) / n)


class FrozenBase(nn.Module):
    """FF-3 D: Tauri charge prior, covalent flux and net-field induction."""

    def __init__(self):
        super().__init__()
        self.trunk = SO3LRFeatureTrunk().float()
        self.guess = nn.Embedding(55, 5, dtype=torch.float32)
        self.beta_def_guess = nn.Embedding(55, 1, dtype=torch.float32)
        self.edge_head = mlp(272, 128, 1).float()
        self.charge_head = mlp(128, 128, 3).float()
        self.prop_head = mlp(132, 128, 8).float()
        self.beta_def_head = mlp(132, 128, 1).float()
        self.vec_readout = nn.Linear(16, 6, bias=False, dtype=torch.float32)
        self.ten_readout = nn.Linear(16, 7, bias=False, dtype=torch.float32)
        self.gamma_raw = nn.Parameter(torch.zeros(55, 2, dtype=torch.float32))
        self.disp_raw = nn.Parameter(torch.zeros(3, dtype=torch.float64))
        self.a_pol_field_raw = nn.Parameter(torch.zeros((), dtype=torch.float64))
        for name in (
            "n_core",
            "z_act",
            "z_sub",
            "z_val",
            "beta_core",
            "alpha_core",
            "d_alpha_sub",
            "d_alpha_val",
            "alpha_free",
            "eta_free",
            "eta_cat",
            "r42",
            "r_cov",
            "log_beta0",
            "log_A0",
            "log_B0",
            "log_D0",
            "log_C0",
        ):
            self.register_buffer(name, torch.zeros(55, dtype=torch.float64))
        for name, limits in (
            ("scalar_bound", SCALAR_HEADS),
            ("vector_bound", VECTOR_HEADS),
            ("tensor_bound", TENSOR_HEADS),
        ):
            self.register_buffer(
                name,
                torch.tensor(list(limits.values()), dtype=torch.float64),
                persistent=False,
            )

    def forward(self, batch: dict, x: Tensor, ev: Tensor, prior: Tensor):
        z, R = batch["z"], batch["R"]
        h, u, Q, geo = self.trunk(z, R.float(), batch["edges"], x, ev)
        at = self._charges(batch, z, h, geo, prior)
        at.update(self._properties(z, h, u, Q, at))
        R_b = R * ANG2BOHR
        pr = self._pairs(batch, R_b, at)
        pol = physics.polarization(
            R_b, at["sqrt_alpha"], at["beta_pol"], pr["field"], batch
        )
        terms = torch.stack([pr["elst"], pr["exch"], pr["ct"], pr["disp"]], 1)
        sums = R.new_zeros((len(pol), 4)).index_add(0, batch["pair_dimer"], terms)
        elst, exch, ct, disp = sums.unbind(1)
        pred = torch.stack([elst, exch, ct + pol, disp], 1) * H2KCAL
        for key in ("exch", "ct", "disp"):
            at[key + "_pair"] = pr[key] * H2KCAL
        return pred, h, u, at

    def gammas(self) -> tuple[Tensor, Tensor]:
        """(gamma_sub, gamma_val) per element; 1.0 and 1.85 at init."""
        g = 0.5 + torch.nn.functional.softplus(
            self.gamma_raw
            + torch.tensor(
                [_softplus_inv(0.5), _softplus_inv(1.35)],
                dtype=self.gamma_raw.dtype,
                device=self.gamma_raw.device,
            )
        )
        return g[:, 0], g[:, 1]

    def dispersion_globals(self) -> dict:
        sp = torch.nn.functional.softplus(self.disp_raw)
        return {"a1": sp[0], "a2": 0.5 + sp[1], "s8": sp[2]}

    def _charges(self, batch, z, h, geo, prior):
        pd = torch.float64
        src, dst = batch["edges"]
        mon = batch["monomer"]
        q_mon = batch["monomer_charge"].to(pd)
        zact = self.z_act[z]
        raw_g = (
            self.edge_head(torch.cat([h[src], h[dst], geo["rbf"]], dim=1))
            .squeeze(-1)
            .to(pd)
        )
        # Conservative residual charge flow, confined to covalent components.
        n_start = (zact - prior.double()).clamp_min(QEQ_N_FLOOR)
        mask = geo["fc"].double() * batch["edge_same_frag"]
        deg = torch.zeros_like(zact).index_add(0, src, mask).clamp_min(1.0)
        cap = torch.minimum(n_start[src], n_start[dst])
        scale = torch.minimum(1.0 / deg[src], 1.0 / deg[dst])
        flow = 0.20 * mask * torch.tanh(raw_g) * cap * scale
        n_bond = (
            n_start
            - torch.zeros_like(zact).index_add(0, src, flow)
            + torch.zeros_like(zact).index_add(0, dst, flow)
        )
        raw = self.charge_head(h).to(pd)
        nu = 0.15 * torch.tanh(raw[:, 0] / 0.15)
        s_pos = SIGMA_MIN + torch.nn.functional.softplus(raw[:, 1])
        s_neg = SIGMA_MIN + torch.nn.functional.softplus(raw[:, 2])
        target = q_mon.new_zeros(q_mon.shape).index_add(0, mon, zact) - q_mon
        n0 = n_bond * torch.exp(nu)
        n_act, _, _ = monomer_populations(n0, s_pos, s_neg, mon, target)
        cn = torch.zeros_like(zact).index_add(0, src, geo["fc"].to(pd))
        return {"q": zact - n_act, "n_act": n_act, "nu": nu, "cn": cn}

    def _properties(self, z, h, u, Q, atoms):
        pd = torch.float64
        q, n_act, cn = atoms["q"].to(pd), atoms["n_act"].to(pd), atoms["cn"].to(pd)
        zs, zv = self.z_sub[z].to(pd), self.z_val[z].to(pd)
        n_val = torch.where(zs > 0, phi_tau(n_act - zs) - phi_tau(-zs), n_act)
        n_sub = n_act - n_val
        f_sub, f_val = n_sub / zs.clamp_min(1.0), n_val / zv
        n_tot = self.n_core[z].to(pd) + n_act
        g_el = n_tot**2 / (n_tot**2 + EPS_EL**2)
        feats = torch.cat([h, torch.stack([q, n_sub, n_val, cn], 1).to(h.dtype)], 1)
        raw = self.prop_head(feats).to(pd)
        sb = self.scalar_bound.to(pd)
        delta = dict(zip(SCALAR_HEADS, (sb * torch.tanh(raw / sb)).unbind(1)))
        gz = dict(zip(GUESS_NAMES, self.guess(z).to(pd).unbind(1)))
        vec = self.vec_readout(u).to(pd)  # (N, 3, 1 + n_vector_heads)
        ten = self.ten_readout(Q).to(pd)  # (N, 3, 3, 1 + n_tensor_heads)
        mu = g_el[:, None] * vec[:, :, 0]
        th = g_el[:, None, None] * ten[..., 0]
        vecs = norm_cap(vec[:, :, 1:], self.vector_bound.to(pd), (1,))
        tens = norm_cap(ten[..., 1:], self.tensor_bound.to(pd), (1, 2))
        alpha_iso, eta = self.alpha_eta(z, f_sub, f_val, delta["alpha"], delta["eta"])
        sqrt_alpha = (g_el * torch.sqrt(alpha_iso + EPS_ALPHA))[:, None, None]
        sqrt_alpha = sqrt_alpha * torch.eye(3, dtype=pd, device=z.device)

        def amp(name):
            return torch.exp(
                getattr(self, f"log_{name}0")[z].to(pd) + gz[name] + delta[name]
            )

        beta = amp("beta")
        raw_def = self.beta_def_head(feats).to(pd)[:, 0]
        d_def = BETA_DEF_BOUND * torch.tanh(raw_def / BETA_DEF_BOUND)
        beta_def = beta * torch.exp(self.beta_def_guess(z).to(pd)[:, 0] + d_def)
        return {
            "mu": mu,
            "th": th,
            "alpha_iso": alpha_iso,
            "sqrt_alpha": sqrt_alpha,
            "beta_pol": physics.beta_pol(alpha_iso),
            "eta": eta,
            "beta": beta,
            "A": g_el * amp("A"),
            "B": amp("B"),
            "D": g_el * amp("D"),
            "C": amp("C"),
            "eta_B": 0.8 + 0.2 * torch.sigmoid(delta["eta_B"]),
            "vecs": vecs,
            "tens": tens,
            "beta_def": beta_def,
        }

    def alpha_eta(
        self, z: Tensor, f_sub: Tensor, f_val: Tensor, d_alpha: Tensor, d_eta: Tensor
    ) -> tuple[Tensor, Tensor]:
        pd = torch.float64
        g_sub, g_val = self.gammas()
        alpha_iso = (
            self.alpha_core[z].to(pd)
            + self.d_alpha_sub[z].to(pd) * psi(f_sub, g_sub[z].to(pd))
            + self.d_alpha_val[z].to(pd) * psi(f_val, g_val[z].to(pd))
        ) * torch.exp(d_alpha)
        ft = torch.tanh(f_val / 2.0) / math.tanh(0.5)
        e_cat, e_free = self.eta_cat[z].to(pd), self.eta_free[z].to(pd)
        return alpha_iso, e_cat * (e_free / e_cat) ** ft * torch.exp(d_eta)

    def _side(self, idx, zf, at):
        z, pd = zf.long()[idx], zf.dtype
        return {
            "z": zf[idx],
            "nc": self.n_core[z].to(pd),
            "bc": self.beta_core[z].to(pd),
            "n": at["n_act"][idx].to(pd),
            "b": at["beta"][idx],
            "q": at["q"][idx].to(pd),
            "M": at["mu"][idx],
            "T": at["th"][idx],
            "bs": at["beta_def"][idx],
        }

    def _pairs(self, batch, R_b, at):
        pd = torch.float64
        z = batch["z"].long()
        zf = z.to(pd)
        i, j = batch["ai"], batch["aj"]
        r, rhat = safe_unit(R_b[j] - R_b[i])
        si, sj = self._side(i, zf, at), self._side(j, zf, at)
        elst = physics.elst_pairs(r, rhat, si, sj)
        # heads: vector (pre, B, ex, D, C), tensor (pre, B, ex, D, C, alpha)
        vecs, tens = at["vecs"], at["tens"]
        vi, vj, ti, tj = vecs[i], vecs[j], tens[i], tens[j]
        rq = rhat[:, :, None, None] * rhat[:, None, :, None]
        quad_i, quad_j = (ti[..., :5] * rq).sum((1, 2)), (tj[..., :5] * rq).sum((1, 2))
        lin_i = (vi * rhat[:, :, None]).sum(1)
        lin_j = (vj * rhat[:, :, None]).sum(1)
        xi_i, xi_j = lin_i + quad_i, quad_j - lin_j  # (P, 5)
        pre_i, b_i, _, d_i, c_i = xi_i.unbind(1)
        pre_j, b_j, _, d_j, c_j = xi_j.unbind(1)
        B_ij = at["B"][i] * torch.exp(b_i)
        B_ji = at["B"][j] * torch.exp(b_j)
        exch = physics.exchange_pairs(
            r, at["A"][i], at["A"][j], B_ij, B_ji, pre_i, pre_j
        )
        gamma_sum = at["D"][i] * torch.exp(d_i) * at["C"][j] * torch.exp(c_j) + at["D"][
            j
        ] * torch.exp(d_j) * at["C"][i] * torch.exp(c_i)
        ct = physics.charge_transfer_pairs(
            r,
            exch,
            zf[i],
            zf[j],
            gamma_sum,
            at["eta_B"][i] * B_ij,
            at["eta_B"][j] * B_ji,
            eps_ct=1e-30,
        )
        dg = self.dispersion_globals()
        disp, _ = physics.dispersion_pairs(
            r,
            at["alpha_iso"][i],
            at["alpha_iso"][j],
            at["eta"][i],
            at["eta"][j],
            self.r42[z[i]].to(pd),
            self.r42[z[j]].to(pd),
            self.alpha_free[z[i]].to(pd),
            self.alpha_free[z[j]].to(pd),
            dg["a1"].to(pd),
            dg["a2"].to(pd),
            dg["s8"].to(pd),
        )
        # permanent fields: probes (i, j) <- sources (j, i), both in one call
        probe, source = torch.cat([i, j]), torch.cat([j, i])
        r2, rh2 = torch.cat([r, r]), torch.cat([-rhat, rhat])
        a = A_POL_FIELD_MIN + (A_POL_FIELD_MAX - A_POL_FIELD_MIN) * torch.sigmoid(
            self.a_pol_field_raw
        )
        bp = at["beta_pol"] * (a / physics.A_POL) ** (1.0 / 3.0)
        f = physics.permanent_field_net(
            r2,
            rh2,
            bp[probe],
            bp[source],
            at["q"][source],
            at["mu"][source],
            at["th"][source],
        )
        field = R_b.new_zeros(R_b.shape).index_add(0, probe, f)
        return {"elst": elst, "exch": exch, "ct": ct, "disp": disp, "field": field}

"""Shared continuous FF6-DH physics and total-energy projections."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import elements, physics
from . import kernels as K
from ._heads import (
    A_POL_FIELD_MAX,
    A_POL_FIELD_MIN,
    BETA_DEF_BOUND,
    BOHR2ANG,
    DEFAULT_MSG_WEIGHTS,
    DEFAULT_SCREEN_CT,
    DEFAULT_SCREEN_ELST,
    DEFAULT_SCREEN_EXCH,
    DEFAULT_SCREEN_POL,
    EPS_ALPHA,
    EPS_EL,
    EV_PER_KCAL,
    GUESS_NAMES,
    H2KCAL,
    SCALAR_HEADS,
    TENSOR_HEADS,
    VECTOR_HEADS,
    ElementShift,
    _logit,
    _softplus_inv,
    default_element_init,
    per_structure,
    phi_tau,
    psi,
    smooth_switch,
    zbl_switched_pairs,
)
from .atm import AtomicATM, SiteATM
from .layers import (
    ANG2BOHR,
    EPS_R,
    Adapter,
    GlobalQEqLayer,
    PairResidual,
    TopologyHead,
    ev_cartesian,
    f_cut,
    mlp,
)
from .layers import (
    norm_cap as vec_norm_cap,
)
from .trunk import DoubleHelixTrunk


class Energy(nn.Module):
    r_cut_topo = 4.5
    point_x = 26.0
    kernel_mode = "table2d"

    def __init__(self, groups):
        super().__init__()
        self.so3lr_trunk = DoubleHelixTrunk()
        self.topo_head = TopologyHead()
        self.adapter = Adapter(r_cut=4.5, adapter=True)
        self.qeq = GlobalQEqLayer()
        trunk_dtype = torch.float32
        n_feat, n_chan = 128, 16
        # Frozen tables and learned corrections use the checkpoint's mixed precision.
        for name in elements.TABLE_NAMES:
            self.register_buffer(
                name, torch.tensor(elements.table(name), dtype=torch.float64)
            )
        init = default_element_init()
        for name in GUESS_NAMES:
            self.register_buffer(
                f"log_{name}0",
                torch.tensor(init[name], dtype=torch.float64).log(),
            )
        for name, table in (
            ("scalar_bound", SCALAR_HEADS),
            ("vector_bound", VECTOR_HEADS),
            ("tensor_bound", TENSOR_HEADS),
        ):
            self.register_buffer(
                name,
                torch.tensor(list(table.values()), dtype=torch.float64),
                persistent=False,
            )

        self.guess = nn.Embedding(elements.MAX_Z + 1, len(GUESS_NAMES))
        nn.init.zeros_(self.guess.weight)
        self.gamma_raw = nn.Parameter(torch.zeros(elements.MAX_Z + 1, 2))
        self.prop_head = mlp(n_feat + 4, n_feat, len(SCALAR_HEADS), 2).to(trunk_dtype)
        self.vec_readout = nn.Linear(n_chan, 1 + len(VECTOR_HEADS), bias=False).to(
            trunk_dtype
        )
        self.ten_readout = nn.Linear(n_chan, 1 + len(TENSOR_HEADS), bias=False).to(
            trunk_dtype
        )
        nn.init.zeros_(self.prop_head[-1].weight)
        nn.init.zeros_(self.prop_head[-1].bias)
        with torch.no_grad():
            self.vec_readout.weight.mul_(0.1)
            self.ten_readout.weight.mul_(0.1)
        self.beta_def_guess = nn.Embedding(elements.MAX_Z + 1, 1)
        nn.init.zeros_(self.beta_def_guess.weight)
        self.beta_def_head = mlp(n_feat + 4, n_feat, 1, 2).to(trunk_dtype)
        nn.init.zeros_(self.beta_def_head[-1].weight)
        nn.init.zeros_(self.beta_def_head[-1].bias)
        # Retain the dormant shell and transverse parameters for strict E49
        # loading; neither correction is enabled in this architecture.
        self.sr_vec_readout = nn.Linear(n_chan, 1, bias=False).to(trunk_dtype)
        self.sr_ten_readout = nn.Linear(n_chan, 1, bias=False).to(trunk_dtype)
        nn.init.zeros_(self.sr_vec_readout.weight)
        nn.init.zeros_(self.sr_ten_readout.weight)

        self.kappa_ex_raw = nn.Parameter(torch.zeros(4))
        self.kappa_ct_raw = nn.Parameter(torch.zeros(4))
        self.disp_raw = nn.Parameter(
            torch.tensor(
                [_softplus_inv(0.4), _softplus_inv(4.9 - 0.5), _softplus_inv(1.0)],
                dtype=torch.float64,
            )
        )
        p0 = (0.7 - A_POL_FIELD_MIN) / (A_POL_FIELD_MAX - A_POL_FIELD_MIN)
        self.a_pol_field_raw = nn.Parameter(
            torch.tensor(math.log(p0 / (1.0 - p0)), dtype=torch.float64)
        )

        def _init_screen_logits(vals: tuple[float, float, float]) -> Tensor:
            p0, p1, p2 = vals
            return torch.tensor(
                [_logit(p0), _logit(p1), _logit(p2)], dtype=torch.float64
            )

        self.w_msg_logits = nn.Parameter(
            torch.tensor([_logit(p) for p in DEFAULT_MSG_WEIGHTS], dtype=torch.float64)
        )
        self.screen_exch_logits = nn.Parameter(_init_screen_logits(DEFAULT_SCREEN_EXCH))
        self.screen_ct_logits = nn.Parameter(_init_screen_logits(DEFAULT_SCREEN_CT))
        self.screen_pol_logits = nn.Parameter(_init_screen_logits(DEFAULT_SCREEN_POL))
        self.screen_elst_logits = nn.Parameter(_init_screen_logits(DEFAULT_SCREEN_ELST))

        self.phi = mlp(257, 128, len(groups), 3)
        nn.init.zeros_(self.phi[-1].weight)
        nn.init.zeros_(self.phi[-1].bias)
        self.shift = ElementShift(groups)
        self.pair_residual = PairResidual(n_feat)
        self.many_body = SiteATM(AtomicATM(beta=1.2, cutoff=10.0))

    @property
    def trunk_dtype(self) -> torch.dtype:
        """Working precision of the network and physics, set by the weights."""
        return self.so3lr_trunk.atom_embed.weight.dtype

    physics_dtype = trunk_dtype

    def _msg_weights_vec(self, dtype: torch.dtype) -> Tensor:
        w3 = torch.sigmoid(self.w_msg_logits.to(dtype))
        return torch.cat([w3, w3.new_zeros(1)], dim=0)

    def gammas(self) -> tuple[Tensor, Tensor]:
        g = 0.5 + F.softplus(
            self.gamma_raw
            + torch.tensor(
                [_softplus_inv(0.5), _softplus_inv(1.35)],
                dtype=self.gamma_raw.dtype,
                device=self.gamma_raw.device,
            )
        )
        return g[:, 0], g[:, 1]

    def dispersion_globals(self) -> dict[str, Tensor]:
        sp = F.softplus(self.disp_raw)
        return {"a1": sp[0], "a2": 0.5 + sp[1], "s8": sp[2]}

    def pol_field_scale(self) -> Tensor | float:
        a = (
            A_POL_FIELD_MIN
            + (A_POL_FIELD_MAX - A_POL_FIELD_MIN) * torch.sigmoid(self.a_pol_field_raw)
        ).to(self.physics_dtype)
        return (a / physics.A_POL) ** (1.0 / 3.0)

    def _alpha_eta(
        self,
        z: Tensor,
        f_sub: Tensor,
        f_val: Tensor,
        d_alpha: Tensor,
        d_eta: Tensor,
    ) -> tuple[Tensor, Tensor]:
        pd = self.physics_dtype
        g_sub, g_val = self.gammas()
        alpha_iso = (
            self.alpha_core[z].to(pd)
            + self.d_alpha_sub[z].to(pd) * psi(f_sub, g_sub[z].to(pd))
            + self.d_alpha_val[z].to(pd) * psi(f_val, g_val[z].to(pd))
        ) * torch.exp(d_alpha)
        ft = torch.tanh(f_val / 2.0) / math.tanh(0.5)
        e_cat, e_free = self.eta_cat[z].to(pd), self.eta_free[z].to(pd)
        return alpha_iso, e_cat * (e_free / e_cat) ** ft * torch.exp(d_eta)

    def _properties(
        self,
        z: Tensor,
        h: Tensor,
        u: Tensor,
        Q_ten: Tensor,
        q: Tensor,
        cn: Tensor,
        prop_head: Callable[[Tensor], Tensor] | None = None,
    ) -> dict[str, Tensor]:
        pd = self.physics_dtype
        zact = self.z_act[z].to(pd)
        # Exact identity z - n_core - n_act == q required by Slater elst cusp
        n_act = zact - q.to(pd)
        # Smooth positive filling for Aufbau polarizability & damping factor
        n_act_pos = phi_tau(n_act, tau=1e-3)
        zs, zv = self.z_sub[z].to(pd), self.z_val[z].to(pd)
        n_val = torch.where(zs > 0, phi_tau(n_act_pos - zs) - phi_tau(-zs), n_act_pos)
        n_sub = n_act_pos - n_val
        f_sub, f_val = n_sub / zs.clamp_min(1.0), n_val / zv
        n_tot = phi_tau(self.n_core[z].to(pd) + n_act, tau=1e-3)
        g_el = n_tot**2 / (n_tot**2 + EPS_EL**2)

        feats = torch.cat(
            [h, torch.stack([q.to(pd), n_sub, n_val, cn], 1).to(h.dtype)], 1
        )
        raw = (self.prop_head if prop_head is None else prop_head)(feats).to(pd)
        sb = self.scalar_bound.to(pd)
        delta = dict(zip(SCALAR_HEADS, (sb * torch.tanh(raw / sb)).unbind(1)))
        gz = dict(zip(GUESS_NAMES, self.guess(z).to(pd).unbind(1)))
        vec = self.vec_readout(u).to(pd)
        ten = self.ten_readout(Q_ten).to(pd)
        mu = g_el[:, None] * vec[:, :, 0]
        th = g_el[:, None, None] * ten[..., 0]
        vecs = vec_norm_cap(vec[:, :, 1:], self.vector_bound.to(pd), (1,))
        tens = vec_norm_cap(ten[..., 1:], self.tensor_bound.to(pd), (1, 2))
        alpha_iso, eta = self._alpha_eta(z, f_sub, f_val, delta["alpha"], delta["eta"])
        sqrt_alpha = g_el * torch.sqrt(alpha_iso + EPS_ALPHA)

        def amp(name: str) -> Tensor:
            return torch.exp(
                getattr(self, f"log_{name}0")[z].to(pd) + gz[name] + delta[name]
            )

        beta = amp("beta")
        raw_def = self.beta_def_head(feats).to(pd)[:, 0]
        d_def = BETA_DEF_BOUND * torch.tanh(raw_def / BETA_DEF_BOUND)
        beta_def = beta * torch.exp(self.beta_def_guess(z).to(pd)[:, 0] + d_def)

        return {
            "q": q.to(pd),
            "n_act": n_act,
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

    @staticmethod
    def _beta_min(side: dict[str, Tensor]) -> Tensor:
        return torch.minimum(torch.minimum(side["b"], side["bc"]), side["bs"])

    def _block_topo_adapter_props(
        self,
        z: Tensor,
        R_td: Tensor,
        x: Tensor,
        ev: Tensor,
        mon: Tensor,
        q_mon: Tensor,
        i: Tensor,
        j: Tensor,
        near_idx: Tensor,
        prop_head: Callable[[Tensor], Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, dict, Tensor]:
        td, pd = self.trunk_dtype, self.physics_dtype
        U_ev, T_ev = ev_cartesian(ev, self.so3lr_trunk.degrees)
        w_msg_vec = self._msg_weights_vec(td)
        i_n, j_n = i[near_idx], j[near_idx]
        d_u = R_td[j_n] - R_td[i_n]
        r2_u = (d_u * d_u).sum(-1)
        r_u = torch.sqrt(r2_u + 1e-30)
        rt_len_u = torch.sqrt(r2_u + EPS_R**2)
        rt_u = d_u / rt_len_u[:, None]
        _, topo_probs_near = self.topo_head(
            x,
            ev,
            R_td,
            i_n,
            j_n,
            U=U_ev,
            T=T_ev,
            rt_len=rt_len_u,
            rt=rt_u,
        )
        fc_u = f_cut(r_u, self.r_cut_topo)
        rbf_u = self.adapter.rbf(rt_len_u)
        ew_u = fc_u * (topo_probs_near * w_msg_vec[None, :]).sum(-1)

        h, u, Q_ten = self.adapter.project(x, ev, U=U_ev, T=T_ev)
        for layer in self.adapter.layers:
            h, u, Q_ten = layer(h, u, Q_ten, i_n, j_n, rt_u, rbf_u, ew_u)
        ew_pd = ew_u.to(pd)
        cn = (
            torch.zeros(z.shape[0], dtype=pd, device=z.device)
            .index_add(0, i_n, ew_pd)
            .index_add(0, j_n, ew_pd)
        )
        g_cov = fc_u * (topo_probs_near[:, 0] ** 2)
        q, _, _ = self.qeq(
            z,
            h,
            mon,
            q_mon,
            edge_i=i_n,
            edge_j=j_n,
            edge_rbf=rbf_u,
            edge_gate=g_cov,
        )
        at = self._properties(z, h, u, Q_ten, q, cn, prop_head)

        return h, q, at, topo_probs_near

    def _block_elst(
        self,
        r_b: Tensor,
        rhat: Tensor,
        z: Tensor,
        zf: Tensor,
        i: Tensor,
        j: Tensor,
        at: dict,
    ) -> Tensor:
        # Route both endpoints through a common view so float32 gradients
        # accumulate in the same order as the E49 shell readout.
        mu, th = at["mu"].view_as(at["mu"]), at["th"].view_as(at["th"])

        def side(idx):
            return {
                "z": zf[idx],
                "nc": self.n_core[z[idx]].to(r_b),
                "bc": self.beta_core[z[idx]].to(r_b),
                "n": at["n_act"][idx],
                "b": at["beta"][idx],
                "q": at["q"][idx],
                "M": mu[idx],
                "T": th[idx],
                "bs": at["beta_def"][idx],
            }

        si, sj = side(i), side(j)
        elst_fn = physics.elst_pairs_single
        if torch.compiler.is_compiling():
            elst_p = elst_fn(r_b, rhat, si, sj, mode=self.kernel_mode)
        else:
            elst_p = physics.by_range(
                elst_fn,
                r_b * torch.minimum(self._beta_min(si), self._beta_min(sj)),
                self.point_x,
                self.kernel_mode,
                r_b,
                rhat,
                si,
                sj,
            )
        return elst_p

    def _block_sr(
        self,
        r_b: Tensor,
        rhat: Tensor,
        r_ang: Tensor,
        z: Tensor,
        zf: Tensor,
        i: Tensor,
        j: Tensor,
        s_exch: Tensor,
        s_ct: Tensor,
        at: dict,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        pd = self.physics_dtype
        A, B, D, C = at["A"], at["B"], at["D"], at["C"]
        eta_B, vecs, tens = at["eta_B"], at["vecs"], at["tens"]
        alpha_iso, eta = at["alpha_iso"], at["eta"]
        n_pairs = i.shape[0]
        vi, vj, ti, tj = vecs[i], vecs[j], tens[i], tens[j]
        rq = rhat[:, :, None, None] * rhat[:, None, :, None]
        quad_i = (ti[..., :5] * rq).sum((1, 2))
        quad_j = (tj[..., :5] * rq).sum((1, 2))
        lin_i = (vi * rhat[:, :, None]).sum(1)
        lin_j = (vj * rhat[:, :, None]).sum(1)
        xi_i, xi_j = lin_i + quad_i, quad_j - lin_j
        pre_i, b_i, d_i, c_i = xi_i[:, 0], xi_i[:, 1], xi_i[:, 3], xi_i[:, 4]
        pre_j, b_j, d_j, c_j = xi_j[:, 0], xi_j[:, 1], xi_j[:, 3], xi_j[:, 4]
        B_ij = B[i] * torch.exp(b_i)
        B_ji = B[j] * torch.exp(b_j)

        omega = r_b.new_zeros((n_pairs, 4))
        exch_raw = physics.exchange_pairs(
            r_b,
            rhat,
            A[i],
            A[j],
            B_ij,
            B_ji,
            pre_i,
            pre_j,
            omega,
            torch.tanh(self.kappa_ex_raw).to(pd),
            None,
        )

        exch_p = exch_raw * s_exch
        gamma_sum = D[i] * torch.exp(d_i) * C[j] * torch.exp(c_j) + D[j] * torch.exp(
            d_j
        ) * C[i] * torch.exp(c_i)
        ct_raw = physics.charge_transfer_pairs(
            r_b,
            exch_raw,
            zf[i],
            zf[j],
            gamma_sum,
            eta_B[i] * B_ij,
            eta_B[j] * B_ji,
            eps_ct=1e-15,
        )
        ct_p = ct_raw * s_ct
        dg = self.dispersion_globals()
        disp_p, _ = physics.dispersion_pairs(
            r_b,
            alpha_iso[i],
            alpha_iso[j],
            eta[i],
            eta[j],
            self.r42[z[i]].to(pd),
            self.r42[z[j]].to(pd),
            self.alpha_free[z[i]].to(pd),
            self.alpha_free[z[j]].to(pd),
            dg["a1"].to(pd),
            dg["a2"].to(pd),
            dg["s8"].to(pd),
            s_cut=None,
        )
        nlh_p_kcal = zbl_switched_pairs(r_ang, z[i], z[j])
        return exch_p, ct_p, disp_p, nlh_p_kcal

    def _block_pol_field(
        self,
        r_b: Tensor,
        rhat: Tensor,
        i: Tensor,
        j: Tensor,
        g_pol: Tensor,
        beta_pol: Tensor,
        q: Tensor,
        mu: Tensor,
        th: Tensor,
    ) -> Tensor:
        c_dir = self.pol_field_scale()
        bp_f = beta_pol * c_dir
        bp_i, bp_j = bp_f[i], bp_f[j]
        args = (r_b, rhat, bp_i, bp_j, q[i], mu[i], th[i], q[j], mu[j], th[j])
        f_pair = physics.by_range(
            physics.permanent_field_net_pair,
            r_b * torch.minimum(bp_i, bp_j),
            self.point_x,
            self.kernel_mode,
            *args,
        )
        return f_pair * g_pol[:, None, None]

    def _pair_terms(self, batch, xyz, at, probs):
        i, j, z = batch["ai"], batch["aj"], batch["z"]
        idx = batch["near"]
        r, unit = K.safe_unit(xyz[j] - xyz[i])
        ang = r * BOHR2ANG
        switch = smooth_switch(ang[idx])
        zf = z.to(xyz)

        def screen(logits):
            w = torch.sigmoid(logits.to(xyz))
            weights = torch.cat((w, w.new_ones(1)))
            near = 1.0 + switch * ((probs * weights).sum(-1) - 1.0)
            return xyz.new_ones(len(i)).index_put((idx,), near)

        elst = self._block_elst(r, unit, z, zf, i, j, at) * screen(
            self.screen_elst_logits
        )
        exch, ct, disp, repulsion = self._block_sr(
            r,
            unit,
            ang,
            z,
            zf,
            i,
            j,
            screen(self.screen_exch_logits),
            screen(self.screen_ct_logits),
            at,
        )
        fields = self._block_pol_field(
            r,
            unit,
            i,
            j,
            screen(self.screen_pol_logits),
            at["beta_pol"],
            at["q"],
            at["mu"],
            at["th"],
        )
        return torch.stack((elst, exch, ct, disp), 1) * H2KCAL, repulsion, fields

    @staticmethod
    def _polarize(layout, xyz, at, fields, i, j, second):
        field = (
            torch.zeros_like(xyz)
            .index_add(0, i, fields[:, 0])
            .index_add(0, j, fields[:, 1])
        )
        return (
            physics.polarization(
                xyz,
                at["sqrt_alpha"],
                at["beta_pol"],
                field,
                layout,
                exact_2nd_order=second,
            )
            * H2KCAL
        )

    def _atm(self, batch, xyz, at):
        dg = self.dispersion_globals()
        energy = self.many_body(
            xyz,
            at["alpha_iso"],
            at["eta"],
            batch,
            r42=self.r42.to(xyz),
            alpha_free=self.alpha_free.to(xyz),
            a1=dg["a1"].to(xyz),
            a2=dg["a2"].to(xyz),
        )
        return energy.double() * (H2KCAL * EV_PER_KCAL)

    def _sites(self, batch: dict, sapt_head=None) -> tuple:
        """Predict sites once, with their screened pair terms and fields."""
        z, R = batch["z"], batch["R"]
        i, j, idx = batch["ai"], batch["aj"], batch["near"]
        atoms = batch["atom_dimer"]
        pos = R.to(self.trunk_dtype)
        x, ev = self.so3lr_trunk(z, pos, i[idx], j[idx])
        h, q, at, probs = self._block_topo_adapter_props(
            z, pos, x, ev, atoms, batch["charge"], i, j, idx, sapt_head
        )
        xyz = R.to(self.physics_dtype) * ANG2BOHR
        return x, h, q, at, xyz, *self._pair_terms(batch, xyz, at, probs)

    def forward(self, batch: dict, *, sapt_head=None, second: bool = False) -> Tensor:
        """Return residual eV or direct SAPT components in kcal/mol."""
        z, R = batch["z"], batch["R"]
        i, j, idx = batch["ai"], batch["aj"], batch["near"]
        atoms, pairs = batch["atom_dimer"], batch["pol_dimer"]
        x, h, q, at, xyz, terms, repulsion, fields = self._sites(batch, sapt_head)
        pol = self._polarize(batch, xyz, at, fields, i, j, second)
        if sapt_head is None:
            atm = self._atm(batch, xyz, at)
        corr = self.pair_residual(R, h, q, at["mu"], at["th"], i[idx], j[idx])
        zeros = xyz.new_zeros((batch["n"], 4))
        if sapt_head is not None:
            # Keep AB properties fixed; remove intra-fragment polarization
            # with a second solve on the independent monomer slot layout.
            b = batch["is_b"]
            cross = (b[i] != b[j])[:, None]
            mono = self._polarize(
                batch["monomers"], xyz, at, fields * (~cross)[:, :, None], i, j, second
            )
            pol = pol - (mono[0::2] + mono[1::2])
            terms = terms * cross
            corr = corr * cross[idx]
        correction = zeros.index_add(0, pairs[idx], corr)
        elst, exch, ct, disp = zeros.index_add(0, pairs, terms).unbind(1)
        ind = pol + ct
        if sapt_head is not None:
            return torch.stack((elst, exch, ind, disp), 1) + correction

        nlh = torch.zeros_like(pol).index_add(0, pairs, repulsion)
        energy = (elst + exch + ind + disp + nlh).double() * EV_PER_KCAL
        energy = energy + atm + correction.double().sum(1) * EV_PER_KCAL
        group = batch["group_idx"][atoms]
        features = torch.cat((x, h, q.to(x)[:, None]), dim=-1)
        phi = self.phi(features).gather(1, group[:, None])[:, 0]
        return (
            energy
            + per_structure(batch, phi)
            + per_structure(batch, self.shift.shift[group, z])
        )

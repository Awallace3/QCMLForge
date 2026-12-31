"""Equivariant adapter, topology screening, bond charge flow and pair corrections."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import elements

ANG2BOHR = 1.0 / 0.52917721092
EPS_R = 1e-4 / ANG2BOHR  # 1e-4 bohr, in Angstrom
EPS_U = 1e-8


def f_cut(r: Tensor, r_cut: float) -> Tensor:
    """Quartic C^3 cutoff (1 - r^2/r_c^2)^4 for r < r_c, else 0."""
    s = (1.0 - (r / r_cut) ** 2).clamp_min(0.0)
    return s**4


def eps_norm(x: Tensor, dims, eps: float = EPS_U) -> Tensor:
    return torch.sqrt((x * x).sum(dims) + eps**2)


def norm_cap(x: Tensor, rho: float | Tensor, dims) -> Tensor:
    """O(3)-equivariant analytic norm bound G_rho over ``dims``.

    Evaluates ``tanh(z)/z`` via its even Horner Taylor series for ``z^2 < 0.04``
    so 1st and 2nd derivatives in float32 remain exact near ``|x| = 0`` without
    catastrophic cancellation.
    """
    r2 = (x * x).sum(dims, keepdim=True)
    z2 = r2 / (rho * rho)
    small = z2 < 0.04
    z2s = torch.where(small, z2, torch.zeros_like(z2))
    taylor = 1.0 + z2s * (
        -1.0 / 3.0
        + z2s
        * (
            2.0 / 15.0
            + z2s * (-17.0 / 315.0 + z2s * (62.0 / 2835.0 - z2s * (1382.0 / 155925.0)))
        )
    )
    zs = torch.sqrt(torch.where(small, torch.ones_like(z2), z2))
    closed = torch.tanh(zs) / zs
    return x * torch.where(small, taylor, closed)


def sym0(a: Tensor) -> Tensor:
    """Symmetric traceless part over dims (1, 2) of (N, 3, 3, ...)."""
    s = 0.5 * (a + a.transpose(1, 2))
    tr = torch.diagonal(s, dim1=1, dim2=2).sum(-1)
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    eye = eye.reshape(1, 3, 3, *([1] * (a.dim() - 3)))
    return s - tr.unsqueeze(1).unsqueeze(1) / 3.0 * eye


def mlp(n_in: int, n_hidden: int, n_out: int, n_layers: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = n_in
    for _ in range(n_layers - 1):
        layers += [nn.Linear(width, n_hidden), nn.SiLU()]
        width = n_hidden
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


class GaussianRBF(nn.Module):
    def __init__(self, n_rbf: int, r_cut: float):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, r_cut, n_rbf))
        self.width = r_cut / n_rbf

    def forward(self, r: Tensor) -> Tensor:
        return torch.exp(-(((r[:, None] - self.centers) / self.width) ** 2))


class EquivariantLayer(nn.Module):
    """One message-passing update of (h, u, Q) (Eq. 3)."""

    def __init__(self, n_feat: int, n_chan: int, n_rbf: int, rho: float):
        super().__init__()
        F, C = n_feat, n_chan
        self.C, self.rho = C, rho
        self.message = mlp(2 * F + n_rbf + 10 * C, F, F, 2)
        self.phi = nn.Linear(F, F + 6 * C)
        self.psi_h = mlp(F + 4 * C, F, F, 2)
        self.w_uq = nn.Linear(C, C, bias=False)
        self.w_qlin = nn.Linear(C, C, bias=False)
        self.w_q2 = nn.Parameter(torch.zeros(C))
        self.w_q1 = nn.Linear(C, C, bias=False)
        self.w_q2v = nn.Linear(C, C, bias=False)

    @staticmethod
    def self_invariants(
        u: Tensor,
        Q: Tensor,
        *,
        nu: Tensor | None = None,
        nq: Tensor | None = None,
    ) -> Tensor:
        if nu is None:
            nu = eps_norm(u, (1,))
        if nq is None:
            nq = eps_norm(Q, (1, 2))
        uqu = torch.einsum("nac,nabc,nbc->nc", u, Q, u)
        q2 = torch.einsum("nabc,nbdc->nadc", Q, Q)
        q3 = torch.einsum("nabc,nbac->nc", q2, Q)
        return torch.cat([nu, nq, uqu, q3], dim=1)

    def forward(self, h, u, Q, i_u, j_u, rt_u, rbf_u, fc_u):
        """Exact deduplicated forward for undirected edge pairs ``(i_u, j_u)``
        representing directed edges ``[i_u, j_u] + [j_u, i_u]`` with
        ``rt_ij = +rt_u`` and ``rt_ji = -rt_u``.

        Evaluates all symmetric invariants (``uu``, ``qq``, ``r^T Q r``,
        ``sym0(rt rt^T)``, ``rbf``) once per undirected edge and factors all
        node-level projections to ``N`` atoms.
        """
        n = h.shape[0]
        F_dim = h.shape[1]
        C = self.C
        n_rbf = rbf_u.shape[1]
        nu = eps_norm(u, (1,))
        nq = eps_norm(Q, (1, 2))
        u_i, u_j = u[i_u], u[j_u]
        Q_i, Q_j = Q[i_u], Q[j_u]

        # Undirected edge invariants (computed ONCE on E_u edges)
        ui_r = (u_i * rt_u[:, :, None]).sum(1)
        uj_r = (u_j * rt_u[:, :, None]).sum(1)
        uu = (u_i * u_j).sum(1)
        qr_i = (Q_i * rt_u[:, None, :, None]).sum(2)
        qr_j = (Q_j * rt_u[:, None, :, None]).sum(2)
        qi_rr = (qr_i * rt_u[:, :, None]).sum(1)
        qj_rr = (qr_j * rt_u[:, :, None]).sum(1)
        qq = (Q_i * Q_j).sum((1, 2))

        lin0 = self.message[0]
        W = lin0.weight
        r_end = 2 * F_dim + n_rbf
        e0 = r_end + 4 * C
        # Node-level projections (N atoms vs 2*E_u edges)
        W_src = torch.cat(
            [
                W[:, :F_dim],
                W[:, r_end : r_end + C],
                W[:, r_end + 2 * C : r_end + 3 * C],
            ],
            dim=1,
        )
        W_dst = torch.cat(
            [
                W[:, F_dim : 2 * F_dim],
                W[:, r_end + C : r_end + 2 * C],
                W[:, r_end + 3 * C : r_end + 4 * C],
            ],
            dim=1,
        )
        node_feat = torch.cat([h, nu, nq], dim=1)
        p_src = torch.nn.functional.linear(node_feat, W_src, lin0.bias)
        p_dst = torch.nn.functional.linear(node_feat, W_dst)

        # Symmetric edge features [rbf, ui.uk, Qi:Qk] projected ONCE on E_u edges
        W_sym = torch.cat(
            [
                W[:, 2 * F_dim : r_end],
                W[:, e0 + 2 * C : e0 + 3 * C],
                W[:, e0 + 5 * C : e0 + 6 * C],
            ],
            dim=1,
        )
        p_sym = torch.nn.functional.linear(torch.cat([rbf_u, uu, qq], dim=1), W_sym)

        # Direction-dependent edge features [ui.rt, uk.rt, r^T Qi r, r^T Qk r] (64 cols)
        W_asym = torch.cat(
            [W[:, e0 : e0 + 2 * C], W[:, e0 + 3 * C : e0 + 5 * C]], dim=1
        )
        asym_ij = torch.cat([ui_r, uj_r, qi_rr, qj_rr], dim=1)
        asym_ji = torch.cat([-uj_r, -ui_r, qj_rr, qi_rr], dim=1)
        p_asym_ij, p_asym_ji = torch.nn.functional.linear(
            torch.cat([asym_ij, asym_ji], dim=0), W_asym
        ).chunk(2, dim=0)

        m0 = torch.cat(
            [
                p_sym + p_asym_ij + p_src[i_u] + p_dst[j_u],
                p_sym + p_asym_ji + p_src[j_u] + p_dst[i_u],
            ],
            dim=0,
        )
        m = self.message[2](torch.nn.functional.silu(m0))
        phi = (
            self.phi(torch.nn.functional.silu(m))
            * torch.cat([fc_u, fc_u], dim=0)[:, None]
        )
        phi_ij, phi_ji = phi.chunk(2, dim=0)

        ph_ij, pu_ij, pq_ij = (
            phi_ij[:, : -6 * C],
            phi_ij[:, -6 * C : -3 * C],
            phi_ij[:, -3 * C :],
        )
        ph_ji, pu_ji, pq_ji = (
            phi_ji[:, : -6 * C],
            phi_ji[:, -6 * C : -3 * C],
            phi_ji[:, -3 * C :],
        )

        dh = h.new_zeros((n, F_dim)).index_add(0, i_u, ph_ij).index_add(
            0, j_u, ph_ji
        ) + self.psi_h(torch.cat([h, self.self_invariants(u, Q, nu=nu, nq=nq)], dim=1))

        # Bidirectional vector & tensor updates reusing rt_u, rr_u, qr_j, -qr_i
        du_ij = (
            pu_ij[:, None, :C] * rt_u[:, :, None]
            + pu_ij[:, None, C : 2 * C] * u_j
            + pu_ij[:, None, 2 * C :] * qr_j
        )
        du_ji = (
            -pu_ji[:, None, :C] * rt_u[:, :, None]
            + pu_ji[:, None, C : 2 * C] * u_i
            - pu_ji[:, None, 2 * C :] * qr_i
        )
        du = u.new_zeros(u.shape).index_add(0, i_u, du_ij).index_add(
            0, j_u, du_ji
        ) + self.w_uq(torch.einsum("nabc,nbc->nac", Q, u))

        rr_u = sym0(rt_u[:, :, None] * rt_u[:, None, :])
        ur_ij = sym0(u_j[:, :, None, :] * rt_u[:, None, :, None])
        ur_ji = sym0(-u_i[:, :, None, :] * rt_u[:, None, :, None])
        dq_ij = (
            pq_ij[:, None, None, :C] * rr_u[..., None]
            + pq_ij[:, None, None, C : 2 * C] * ur_ij
            + pq_ij[:, None, None, 2 * C :] * Q_j
        )
        dq_ji = (
            pq_ji[:, None, None, :C] * rr_u[..., None]
            + pq_ji[:, None, None, C : 2 * C] * ur_ji
            + pq_ji[:, None, None, 2 * C :] * Q_i
        )
        a, b = self.w_q1(u), self.w_q2v(u)
        dq = (
            Q.new_zeros(Q.shape).index_add(0, i_u, dq_ij).index_add(0, j_u, dq_ji)
            + self.w_qlin(Q)
            + self.w_q2 * sym0(torch.einsum("nabc,nbdc->nadc", Q, Q))
            + sym0(a[:, :, None, :] * b[:, None, :, :])
        )
        u_out = norm_cap(u + du, self.rho, (1,))
        Q_out = norm_cap(Q + dq, self.rho, (1, 2))
        return h + dh, u_out, Q_out


N1 = math.sqrt(3 / (4 * math.pi))
C2 = 0.5 * math.sqrt(15 / math.pi)
D2 = 0.25 * math.sqrt(5 / math.pi)
E2 = 0.25 * math.sqrt(15 / math.pi)


def degree_blocks(degrees=(1, 2, 3, 4)) -> list[tuple[int, int, int]]:
    """``(l, start, stop)`` of each block of an ``ev`` row."""
    out, lo = [], 0
    for deg in degrees:
        out.append((deg, lo, lo + 2 * deg + 1))
        lo += 2 * deg + 1
    return out


def l1_to_cartesian(e: Tensor) -> Tensor:
    """(..., 3) l = 1 coefficients (m = -1, 0, 1) -> (..., 3) Cartesian."""
    return torch.stack([e[..., 2], e[..., 0], e[..., 1]], -1) / N1


def l2_to_cartesian(e: Tensor) -> Tensor:
    """(..., 5) l = 2 coefficients (m = -2..2) -> (..., 3, 3) traceless
    symmetric tensor ``T`` with ``e = Y_2(T)`` for ``T = sym0(r r^T)``."""
    xy, yz, xz = e[..., 0] / C2, e[..., 1] / C2, e[..., 3] / C2
    zz = e[..., 2] / (3 * D2)
    dxy = e[..., 4] / E2
    xx, yy = 0.5 * (dxy - zz), -0.5 * (dxy + zz)
    return torch.stack(
        [
            torch.stack([xx, xy, xz], -1),
            torch.stack([xy, yy, yz], -1),
            torch.stack([xz, yz, zz], -1),
        ],
        -2,
    )


def ev_invariants(ev: Tensor, degrees=(1, 2, 3, 4)) -> Tensor:
    """(N, n_ev) -> (N, len(degrees)): ``|e|^2 / sqrt(2l + 1)`` per block."""
    return torch.stack(
        [
            (ev[:, a:b] * ev[:, a:b]).sum(-1) / math.sqrt(b - a)
            for _, a, b in degree_blocks(degrees)
        ],
        -1,
    )


def ev_cartesian(ev: Tensor, degrees=(1, 2, 3, 4)) -> tuple[Tensor, Tensor]:
    """``(U (N, 3, K1), T (N, 3, 3, K2))``: every l = 1 block as a Cartesian
    vector and every l = 2 block as a traceless tensor (K1, K2 copies)."""
    blocks = degree_blocks(degrees)
    U = [l1_to_cartesian(ev[:, a:b]) for deg, a, b in blocks if deg == 1]
    T = [l2_to_cartesian(ev[:, a:b]) for deg, a, b in blocks if deg == 2]
    return torch.stack(U, -1), torch.stack(T, -1)


class Adapter(nn.Module):
    def __init__(
        self,
        n_feat: int = 128,
        n_chan: int = 16,
        n_rbf: int = 16,
        r_cut: float = 5.0,
        rho_tr: float = 4.0,
        adapter: bool = False,
        x_dim: int = 128,
        degrees=(1, 2, 3, 4),
    ):
        super().__init__()
        self.n_feat, self.n_chan, self.r_cut, self.rho = n_feat, n_chan, r_cut, rho_tr
        self.degrees = tuple(int(d) for d in degrees)
        self.n_ev = sum(2 * d + 1 for d in self.degrees)
        self.k1 = sum(d == 1 for d in self.degrees)
        self.k2 = sum(d == 2 for d in self.degrees)
        if not (self.k1 and self.k2):
            raise ValueError(
                f"degrees {degrees} need at least one l = 1 and l = 2 block"
            )
        self.adapter = bool(adapter)
        self.rbf = GaussianRBF(n_rbf, r_cut)
        self.h_map = nn.Linear(x_dim + len(self.degrees), n_feat)
        self.u_gate = mlp(x_dim, n_feat, n_chan * self.k1, 2)
        self.q_gate = mlp(x_dim, n_feat, n_chan * self.k2, 2)
        self.layers = nn.ModuleList(
            [EquivariantLayer(n_feat, n_chan, n_rbf, rho_tr)] if self.adapter else []
        )

    def project(
        self,
        x: Tensor,
        ev: Tensor,
        *,
        U: Tensor | None = None,
        T: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Project ``(h, u, Q)`` from the cached features."""
        n, C = x.shape[0], self.n_chan
        h = self.h_map(torch.cat([x, ev_invariants(ev, self.degrees)], 1))
        if U is None or T is None:
            U, T = ev_cartesian(ev, self.degrees)
        gu = self.u_gate(x).view(n, C, self.k1)
        gq = self.q_gate(x).view(n, C, self.k2)
        u = torch.einsum("nak,nck->nac", U, gu)
        Q = torch.einsum("nabk,nck->nabc", T, gq)
        return h, norm_cap(u, self.rho, (1,)), norm_cap(Q, self.rho, (1, 2))


TOPO_CLASSES = ("1-2", "1-3", "1-4", "1-5+/inter")


class TopologyHead(nn.Module):
    """Smooth, strictly O(3)-invariant and i<->j symmetric bounded-logit edge
    topology classifier predicting ``(1-2, 1-3, 1-4, 1-5+/inter)``."""

    def __init__(
        self,
        x_dim: int = 128,
        degrees: tuple[int, ...] = (1, 2, 3, 4),
        n_rbf: int = 16,
        r_cut: float = 4.5,
        hidden: int = 128,
        logit_cap: float = 6.0,
    ):
        super().__init__()
        self.x_dim = int(x_dim)
        self.degrees = tuple(int(d) for d in degrees)
        self.blocks = degree_blocks(self.degrees)
        self.k1 = sum(d == 1 for d in self.degrees)
        self.k2 = sum(d == 2 for d in self.degrees)
        self.r_cut = float(r_cut)
        self.logit_cap = float(logit_cap)
        self.rbf = GaussianRBF(n_rbf, self.r_cut)
        # Angular invariants: 1 dot per degree block + 2 per l=1 + 1 per l=2
        n_ang = len(self.blocks) + 2 * self.k1 + self.k2
        n_in = 2 * self.x_dim + n_rbf + n_ang
        self.net = mlp(n_in, hidden, len(TOPO_CLASSES), n_layers=3)

    def forward(
        self,
        x: Tensor,
        ev: Tensor,
        R: Tensor,
        src: Tensor,
        dst: Tensor,
        *,
        U: Tensor | None = None,
        T: Tensor | None = None,
        rt_len: Tensor | None = None,
        rt: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(logits (E, 4), probs (E, 4))`` for pairs ``(src, dst)``."""
        dt = x.dtype
        if not torch.compiler.is_compiling() and src.numel() == 0:
            empty = x.new_zeros((0, len(TOPO_CLASSES)))
            return empty, empty
        if rt_len is None or rt is None:
            d = R.to(dt)[dst] - R.to(dt)[src]
            r2 = (d * d).sum(-1)
            rt_len = torch.sqrt(r2 + EPS_R**2)
            rt = d / rt_len[:, None]
        else:
            rt_len = rt_len.to(dt)
            rt = rt.to(dt)
        rbf = self.rbf(rt_len)

        ev_t = ev.to(dt)
        ang_parts = [
            torch.tanh(
                (ev_t[src, a:b] * ev_t[dst, a:b]).sum(-1) / (4.0 * math.sqrt(b - a))
            )[:, None]
            for _, a, b in self.blocks
        ]
        if U is None or T is None:
            U, T = ev_cartesian(ev_t, self.degrees)
        else:
            U, T = U.to(dt), T.to(dt)
        ui, uj = U[src], U[dst]
        u_diff_r = ((ui - uj) * rt[:, :, None]).sum(1)
        u_prod_r = ((ui * rt[:, :, None]).sum(1)) * ((uj * rt[:, :, None]).sum(1))
        ang_parts.append(torch.tanh(u_diff_r / 4.0))
        ang_parts.append(torch.tanh(u_prod_r / 4.0))
        t_sum = T[src] + T[dst]
        t_rr = ((t_sum * rt[:, :, None, None]).sum(1) * rt[:, :, None]).sum(1)
        ang_parts.append(torch.tanh(t_rr / 4.0))

        # Factor linear projection of (x[src] + x[dst]) to node level (N vs E)
        lin0 = self.net[0]
        W = lin0.weight
        px = F.linear(x, W[:, : self.x_dim])
        rest = torch.cat([x[src] * x[dst], rbf, *ang_parts], dim=-1)
        h0 = F.linear(rest, W[:, self.x_dim :], lin0.bias) + px[src] + px[dst]
        raw = self.net[1:](h0)
        cap = self.logit_cap
        logits = cap * torch.tanh(raw / cap)
        probs = torch.softmax(logits, dim=-1)
        return logits, probs


class GlobalQEqLayer(nn.Module):
    """Antisymmetric bond flow followed by signed global charge equilibration."""

    def __init__(self):
        super().__init__()
        n_feat = self.n_feat = 128
        max_z = elements.MAX_Z
        eta_dim = 2
        self.flow_cap = 1.5
        self.signed_eta_tau = 0.02
        self.eta_log_cap = 4.6
        self.chi0 = nn.Embedding(max_z + 1, 1)
        self.eta0 = nn.Embedding(max_z + 1, eta_dim)
        nn.init.zeros_(self.chi0.weight)
        nn.init.zeros_(self.eta0.weight)
        self.chi_mlp = mlp(n_feat, n_feat, 1, n_layers=2)
        self.eta_mlp = mlp(n_feat, n_feat, eta_dim, n_layers=2)
        for head in (self.chi_mlp[-1], self.eta_mlp[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.flow_mlp: nn.Module | None = mlp(2 * n_feat + 16, n_feat, 1, n_layers=2)
        nn.init.zeros_(self.flow_mlp[-1].weight)
        nn.init.zeros_(self.flow_mlp[-1].bias)

    def _compute_bond_flow(
        self,
        n_atoms: int,
        h: Tensor,
        edge_i: Tensor | None,
        edge_j: Tensor | None,
        edge_rbf: Tensor | None,
        edge_gate: Tensor | None,
    ) -> Tensor:
        assert self.flow_mlp is not None
        if edge_i is None or edge_j is None or edge_rbf is None or edge_gate is None:
            return torch.zeros(n_atoms, dtype=torch.float64, device=h.device)
        if not torch.compiler.is_compiling() and edge_i.numel() == 0:
            return torch.zeros(n_atoms, dtype=torch.float64, device=h.device)
        lin0 = self.flow_mlp[0]
        W = lin0.weight
        nf = self.n_feat
        pa = F.linear(h, W[:, :nf])
        pb = F.linear(h, W[:, nf : 2 * nf])
        pr = F.linear(edge_rbf, W[:, 2 * nf :], lin0.bias)
        h_ij = pa[edge_i] + pb[edge_j] + pr
        h_ji = pa[edge_j] + pb[edge_i] + pr
        f_ij = self.flow_mlp[1:](h_ij).squeeze(-1).double()
        f_ji = self.flow_mlp[1:](h_ji).squeeze(-1).double()
        cap = self.flow_cap
        phi_ij = edge_gate.double() * (cap * torch.tanh((f_ij - f_ji) / cap))
        return (
            phi_ij.new_zeros(n_atoms)
            .index_add(0, edge_i, phi_ij)
            .index_add(0, edge_j, -phi_ij)
        )

    def _equilibrate_signed(
        self,
        q_unc: Tensor,
        eta_pos: Tensor,
        eta_neg: Tensor,
        unit: Tensor,
        unit_charge: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        n_units = unit_charge.shape[0]
        sum_qunc = q_unc.new_zeros(n_units).index_add(0, unit, q_unc)
        dQ = unit_charge.double() - sum_qunc
        sig = torch.sigmoid(dQ / self.signed_eta_tau)
        inv_pos = 1.0 / eta_pos
        inv_neg = 1.0 / eta_neg
        c_pos = inv_pos.new_zeros(n_units).index_add(0, unit, inv_pos)
        c_neg = inv_neg.new_zeros(n_units).index_add(0, unit, inv_neg)
        c_eff_u = (sig * c_pos + (1.0 - sig) * c_neg).clamp_min(1e-30)
        sig_a = sig[unit]
        inv_eff = sig_a * inv_pos + (1.0 - sig_a) * inv_neg
        lam = dQ / c_eff_u
        q = q_unc + lam[unit] * inv_eff
        chi = -eta_pos * q_unc
        eta_pair = torch.stack([eta_pos, eta_neg], dim=-1)
        return q, chi, eta_pair

    def forward(
        self,
        z: Tensor,
        h: Tensor,
        unit: Tensor,
        unit_charge: Tensor,
        *,
        edge_i: Tensor | None = None,
        edge_j: Tensor | None = None,
        edge_rbf: Tensor | None = None,
        edge_gate: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        z_idx = z.clamp(0, self.chi0.num_embeddings - 1)
        dchi = self.chi_mlp(h).squeeze(-1).double()
        raw_eta = self.eta0(z_idx).double() + self.eta_mlp(h).double()
        cap = self.eta_log_cap
        eta_full = torch.exp(cap * torch.tanh(raw_eta / cap))
        q_flow = self._compute_bond_flow(
            z.shape[0], h, edge_i, edge_j, edge_rbf, edge_gate
        )
        q_formal = self.chi0(z_idx).squeeze(-1).double() + dchi
        q_unc = q_flow + q_formal
        return self._equilibrate_signed(
            q_unc, eta_full[:, 0], eta_full[:, 1], unit, unit_charge
        )


class PairResidual(nn.Module):
    """Predict additive elst, exch, ind and disp in kcal/mol per unordered pair.

    Only shared (pre-fork) properties enter the network, so the correction is
    identical on the TE and SAPT routes even after the property heads diverge.
    No monomer labels, theory index or fragment-specific features are used.
    """

    cutoff = 4.5
    switch_on = 3.8

    def __init__(self, n_feat: int) -> None:
        super().__init__()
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

    def forward(
        self,
        pos: Tensor,
        h: Tensor,
        q: Tensor,
        mu: Tensor,
        th: Tensor,
        i: Tensor,
        j: Tensor,
    ) -> Tensor:
        """Return one four-vector per near pair, with positions in Å."""
        diff = pos[j] - pos[i]
        r = diff.norm(dim=-1)
        unit = (diff / r.clamp_min(1e-8)[:, None]).to(h.dtype)
        nodes = torch.cat((self.project(h), q.to(h.dtype)[:, None]), dim=-1)

        def endpoint(index: Tensor, axis: Tensor) -> Tensor:
            dip = (mu[index].to(h.dtype) * axis).sum(-1, keepdim=True)
            quad = (th[index].to(h.dtype) * axis[:, None, :]).sum(-1)
            axial = (quad * axis).sum(-1, keepdim=True)
            return torch.cat((nodes[index], dip, axial), dim=-1)

        a, b = endpoint(i, unit), endpoint(j, -unit)
        # Squared differences avoid the cusp of |a-b| in force training.
        inputs = torch.cat((a + b, (a - b).square(), self.rbf(r.to(h.dtype))), -1)
        # Evaluate from the zero end to avoid cancellation close to cutoff.
        t = ((self.cutoff - r) / (self.cutoff - self.switch_on)).clamp(0, 1)
        switch = t.pow(3) * (10 + t * (6 * t - 15))
        return self.net(inputs) * switch.to(h.dtype)[:, None]

"""Strict l <= 2 O(3)-equivariant monomer trunk (proposal Eqs. 1-3).

Per-atom state ``(h, u, Q)``: ``h`` (N, F) scalars, ``u`` (N, 3, C) polar
vectors and ``Q`` (N, 3, 3, C) traceless symmetric tensors.  Messages run over
intramonomer edges ``(i, k)`` with the smoothed distance
``r~ = sqrt(r^2 + eps_R^2)``, the quartic C^3 cutoff ``(1 - r^2/r_c^2)^4`` and
SiLU MLPs of invariants only, so every update is exactly O(3)-equivariant
(parity -1 for ``u``, +1 for ``Q``).  Each layer caps every vector/tensor
channel with ``G_rho(X) = rho tanh(|X|_eps / rho) X / |X|_eps``.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

ANG2BOHR = 1.0 / 0.52917721092
EPS_R = 1e-4 / ANG2BOHR  # 1e-4 bohr, in Angstrom
EPS_U = 1e-8


def f_cut(r: Tensor, r_cut: float) -> Tensor:
    """Quartic C^3 cutoff (1 - r^2/r_c^2)^4 for r < r_c, else 0."""
    s = (1.0 - (r / r_cut) ** 2).clamp_min(0.0)
    return s**4


def eps_norm(x: Tensor, dims, eps: float = EPS_U) -> Tensor:
    return torch.sqrt((x * x).sum(dims) + eps**2)


def norm_cap(x: Tensor, rho: float, dims) -> Tensor:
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
        + z2s * (
            2.0 / 15.0
            + z2s * (
                -17.0 / 315.0
                + z2s * (62.0 / 2835.0 - z2s * (1382.0 / 155925.0))
            )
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


def scatter_sum(src: Tensor, index: Tensor, n: int) -> Tensor:
    out = src.new_zeros((n, *src.shape[1:]))
    return out.index_add(0, index, src)


class GaussianRBF(nn.Module):
    def __init__(self, n_rbf: int, r_cut: float):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, r_cut, n_rbf))
        self.width = r_cut / n_rbf

    def forward(self, r: Tensor) -> Tensor:
        return torch.exp(-(((r[:, None] - self.centers) / self.width) ** 2))


class FF1Layer(nn.Module):
    """One message-passing update of (h, u, Q) (Eq. 3).

    ``cap_increment`` (static, default False) caps the update instead of the
    state, ``u + G_rho(du)``: a zero update is then an exact identity and
    ``|u|`` grows by at most ``rho`` per such layer (FF-3 identity layers).
    """

    cap_increment: bool = False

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

    @staticmethod
    def edge_invariants(
        ui: Tensor,
        uk: Tensor,
        Qi: Tensor,
        Qk: Tensor,
        rt: Tensor,
        *,
        nu_i: Tensor | None = None,
        nu_k: Tensor | None = None,
        nq_i: Tensor | None = None,
        nq_k: Tensor | None = None,
    ) -> Tensor:
        """(E, 10C) invariants of the endpoint states along ``rt``."""
        return torch.cat([
            eps_norm(ui, (1,)) if nu_i is None else nu_i,
            eps_norm(uk, (1,)) if nu_k is None else nu_k,
            eps_norm(Qi, (1, 2)) if nq_i is None else nq_i,
            eps_norm(Qk, (1, 2)) if nq_k is None else nq_k,
            torch.einsum("eac,ea->ec", ui, rt), torch.einsum("eac,ea->ec", uk, rt),
            (ui * uk).sum(1),
            torch.einsum("ea,eabc,eb->ec", rt, Qi, rt),
            torch.einsum("ea,eabc,eb->ec", rt, Qk, rt),
            (Qi * Qk).sum((1, 2)),
        ], dim=1)

    def update_uq(self, u, Q, uk, Qk, rt, pu, pq, src, n, *, qr: Tensor | None = None):
        """Capped ``(u, Q)`` after the edge messages ``pu``/``pq`` and the
        on-site couplings (the increments capped with ``cap_increment``)."""
        C = self.C
        if qr is None:
            qr = torch.einsum("eabc,eb->eac", Qk, rt)
        du_e = (pu[:, None, :C] * rt[:, :, None] + pu[:, None, C:2 * C] * uk
                + pu[:, None, 2 * C:] * qr)
        rr = sym0(rt[:, :, None] * rt[:, None, :])
        ur = sym0(uk[:, :, None, :] * rt[:, None, :, None])
        dq_e = (pq[:, None, None, :C] * rr[..., None] + pq[:, None, None, C:2 * C] * ur
                + pq[:, None, None, 2 * C:] * Qk)
        du = scatter_sum(du_e, src, n) + self.w_uq(torch.einsum("nabc,nbc->nac", Q, u))
        a, b = self.w_q1(u), self.w_q2v(u)
        dq = (scatter_sum(dq_e, src, n) + self.w_qlin(Q)
              + self.w_q2 * sym0(torch.einsum("nabc,nbdc->nadc", Q, Q))
              + sym0(a[:, :, None, :] * b[:, None, :, :]))
        if self.cap_increment:
            return (u + norm_cap(du, self.rho, (1,)),
                    Q + norm_cap(dq, self.rho, (1, 2)))
        return norm_cap(u + du, self.rho, (1,)), norm_cap(Q + dq, self.rho, (1, 2))

    def forward(self, h, u, Q, src, dst, rt, rbf, fc, split_linear: bool = True):
        """The message MLP's first layer is always node-factored (ff4-full
        32939870); ``split_linear`` is accepted for callers and ignored."""
        n = h.shape[0]
        F_dim = h.shape[1]
        C = self.C
        n_rbf = rbf.shape[1]
        nu = eps_norm(u, (1,))
        nq = eps_norm(Q, (1, 2))
        ui, uk, Qi, Qk = u[src], u[dst], Q[src], Q[dst]

        # Compute Qk @ rt once and reuse for both edge invariants and update_uq
        qr_k = torch.einsum("eabc,eb->eac", Qk, rt)
        edge_inv_6c = torch.cat([
            (ui * rt[:, :, None]).sum(1),
            (uk * rt[:, :, None]).sum(1),
            (ui * uk).sum(1),
            torch.einsum("ea,eabc,eb->ec", rt, Qi, rt),
            (qr_k * rt[:, :, None]).sum(1),
            (Qi * Qk).sum((1, 2)),
        ], dim=1)

        # Factor the first linear layer of self.message into node-level (N)
        # projections for [h, nu, nq] and a 3.8x smaller edge-level GEMM for
        # [rbf, edge_inv_6c], mathematically identical to linear(cat(...)).
        lin0 = self.message[0]
        W = lin0.weight
        r_end = 2 * F_dim + n_rbf
        W_src = torch.cat([W[:, :F_dim], W[:, r_end : r_end + C], W[:, r_end + 2 * C : r_end + 3 * C]], dim=1)
        W_dst = torch.cat([W[:, F_dim : 2 * F_dim], W[:, r_end + C : r_end + 2 * C], W[:, r_end + 3 * C : r_end + 4 * C]], dim=1)
        W_edge = torch.cat([W[:, 2 * F_dim : r_end], W[:, r_end + 4 * C :]], dim=1)
        node_feat = torch.cat([h, nu, nq], dim=1)
        p_src = torch.nn.functional.linear(node_feat, W_src, lin0.bias)
        p_dst = torch.nn.functional.linear(node_feat, W_dst)
        m0 = (
            torch.nn.functional.linear(torch.cat([rbf, edge_inv_6c], dim=1), W_edge)
            + p_src[src]
            + p_dst[dst]
        )
        m = self.message[2](torch.nn.functional.silu(m0))

        phi = self.phi(torch.nn.functional.silu(m)) * fc[:, None]
        ph, pu, pq = phi[:, :-6 * C], phi[:, -6 * C:-3 * C], phi[:, -3 * C:]
        dh = scatter_sum(ph, src, n) + self.psi_h(
            torch.cat([h, self.self_invariants(u, Q, nu=nu, nq=nq)], dim=1))
        u, Q = self.update_uq(u, Q, uk, Qk, rt, pu, pq, src, n, qr=qr_k)
        return h + dh, u, Q

    def forward_undirected(self, h, u, Q, i_u, j_u, rt_u, rbf_u, fc_u):
        """Exact deduplicated forward for undirected edge pairs ``(i_u, j_u)``
        representing directed edges ``[i_u, j_u] + [j_u, i_u]`` with
        ``rt_ij = +rt_u`` and ``rt_ji = -rt_u``.

        Evaluates all symmetric invariants (``uu``, ``qq``, ``r^T Q r``,
        ``sym0(rt rt^T)``, ``rbf``) once per undirected edge and factors all
        node-level projections to ``N`` atoms, matching :meth:`forward`
        identically.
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
        W_src = torch.cat([W[:, :F_dim], W[:, r_end : r_end + C], W[:, r_end + 2 * C : r_end + 3 * C]], dim=1)
        W_dst = torch.cat([W[:, F_dim : 2 * F_dim], W[:, r_end + C : r_end + 2 * C], W[:, r_end + 3 * C : r_end + 4 * C]], dim=1)
        node_feat = torch.cat([h, nu, nq], dim=1)
        p_src = torch.nn.functional.linear(node_feat, W_src, lin0.bias)
        p_dst = torch.nn.functional.linear(node_feat, W_dst)

        # Symmetric edge features [rbf, ui.uk, Qi:Qk] projected ONCE on E_u edges
        W_sym = torch.cat([W[:, 2 * F_dim : r_end], W[:, e0 + 2 * C : e0 + 3 * C], W[:, e0 + 5 * C : e0 + 6 * C]], dim=1)
        p_sym = torch.nn.functional.linear(torch.cat([rbf_u, uu, qq], dim=1), W_sym)

        # Direction-dependent edge features [ui.rt, uk.rt, r^T Qi r, r^T Qk r] (64 cols)
        W_asym = torch.cat([W[:, e0 : e0 + 2 * C], W[:, e0 + 3 * C : e0 + 5 * C]], dim=1)
        asym_ij = torch.cat([ui_r, uj_r, qi_rr, qj_rr], dim=1)
        asym_ji = torch.cat([-uj_r, -ui_r, qj_rr, qi_rr], dim=1)
        p_asym_ij, p_asym_ji = torch.nn.functional.linear(
            torch.cat([asym_ij, asym_ji], dim=0), W_asym
        ).chunk(2, dim=0)

        m0 = torch.cat([
            p_sym + p_asym_ij + p_src[i_u] + p_dst[j_u],
            p_sym + p_asym_ji + p_src[j_u] + p_dst[i_u],
        ], dim=0)
        m = self.message[2](torch.nn.functional.silu(m0))
        phi = self.phi(torch.nn.functional.silu(m)) * torch.cat([fc_u, fc_u], dim=0)[:, None]
        phi_ij, phi_ji = phi.chunk(2, dim=0)

        ph_ij, pu_ij, pq_ij = phi_ij[:, :-6 * C], phi_ij[:, -6 * C : -3 * C], phi_ij[:, -3 * C :]
        ph_ji, pu_ji, pq_ji = phi_ji[:, :-6 * C], phi_ji[:, -6 * C : -3 * C], phi_ji[:, -3 * C :]

        dh = (
            h.new_zeros((n, F_dim))
            .index_add(0, i_u, ph_ij)
            .index_add(0, j_u, ph_ji)
            + self.psi_h(torch.cat([h, self.self_invariants(u, Q, nu=nu, nq=nq)], dim=1))
        )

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
        du = (
            u.new_zeros(u.shape)
            .index_add(0, i_u, du_ij)
            .index_add(0, j_u, du_ji)
            + self.w_uq(torch.einsum("nabc,nbc->nac", Q, u))
        )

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
            Q.new_zeros(Q.shape)
            .index_add(0, i_u, dq_ij)
            .index_add(0, j_u, dq_ji)
            + self.w_qlin(Q)
            + self.w_q2 * sym0(torch.einsum("nabc,nbdc->nadc", Q, Q))
            + sym0(a[:, :, None, :] * b[:, None, :, :])
        )
        if self.cap_increment:
            u_out = u + norm_cap(du, self.rho, (1,))
            Q_out = Q + norm_cap(dq, self.rho, (1, 2))
        else:
            u_out = norm_cap(u + du, self.rho, (1,))
            Q_out = norm_cap(Q + dq, self.rho, (1, 2))
        return h + dh, u_out, Q_out


class FF1MonomerTrunk(nn.Module):
    """Equivariant l <= 2 monomer trunk over intramonomer edges.

    Parameters
    ----------
    n_feat, n_chan : int
        Scalar width F and number of vector/tensor channels C.
    n_layers, n_rbf : int
        Message-passing layers T and radial basis size.
    r_cut : float
        Intramonomer cutoff (Angstrom), 5.0 by default.
    rho_tr : float
        Per-layer channel norm cap.
    """

    def __init__(self, n_feat: int = 128, n_chan: int = 16, n_layers: int = 3,
                 n_rbf: int = 16, r_cut: float = 5.0, rho_tr: float = 4.0,
                 max_z: int = 55):
        super().__init__()
        self.n_feat, self.n_chan, self.r_cut = n_feat, n_chan, r_cut
        self.embed = nn.Embedding(max_z, n_feat)
        self.rbf = GaussianRBF(n_rbf, r_cut)
        self.layers = nn.ModuleList(
            FF1Layer(n_feat, n_chan, n_rbf, rho_tr) for _ in range(n_layers))

    @staticmethod
    def edge_geometry(R: Tensor, edges: Tensor):
        """(r, r~, unit vector r~_ik) for edges (i, k) with R in Angstrom."""
        src, dst = edges
        d = R[dst] - R[src]
        r2 = (d * d).sum(-1)
        rt = torch.sqrt(r2 + EPS_R**2)
        return torch.sqrt(r2 + 1e-30), rt, d / rt[:, None]

    def forward(self, z: Tensor, R: Tensor, edges: Tensor):
        """(h, u, Q, edge geometry) for atoms ``z`` at ``R`` (Angstrom)."""
        src, dst = edges
        r, rt_len, rt = self.edge_geometry(R, edges)
        fc = f_cut(r, self.r_cut)
        rbf = self.rbf(rt_len)
        n = z.shape[0]
        h = self.embed(z)
        u = h.new_zeros((n, 3, self.n_chan))
        Q = h.new_zeros((n, 3, 3, self.n_chan))
        for layer in self.layers:
            h, u, Q = layer(h, u, Q, src, dst, rt, rbf, fc)
        return h, u, Q, {"r": r, "rt": rt, "fc": fc, "rbf": rbf}

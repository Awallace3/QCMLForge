"""Project Tauri features to scalar, vector and traceless tensor channels."""

import math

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
    """O(3)-equivariant analytic norm bound G_rho over ``dims``."""
    n = eps_norm(x, dims, EPS_U)
    scale = rho * torch.tanh(n / rho) / n
    for d in sorted(d % x.dim() for d in dims):
        scale = scale.unsqueeze(d)
    return x * scale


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


class AdapterLayer(nn.Module):
    """One message-passing update of scalar, vector and tensor states."""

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
    def self_invariants(u: Tensor, Q: Tensor) -> Tensor:
        nu = eps_norm(u, (1,))
        nq = eps_norm(Q, (1, 2))
        uqu = torch.einsum("nac,nabc,nbc->nc", u, Q, u)
        q2 = torch.einsum("nabc,nbdc->nadc", Q, Q)
        q3 = torch.einsum("nabc,nbac->nc", q2, Q)
        return torch.cat([nu, nq, uqu, q3], dim=1)

    @staticmethod
    def edge_invariants(
        ui: Tensor, uk: Tensor, Qi: Tensor, Qk: Tensor, rt: Tensor
    ) -> Tensor:
        """(E, 10C) invariants of the endpoint states along ``rt``."""
        return torch.cat(
            [
                eps_norm(ui, (1,)),
                eps_norm(uk, (1,)),
                eps_norm(Qi, (1, 2)),
                eps_norm(Qk, (1, 2)),
                torch.einsum("eac,ea->ec", ui, rt),
                torch.einsum("eac,ea->ec", uk, rt),
                (ui * uk).sum(1),
                torch.einsum("ea,eabc,eb->ec", rt, Qi, rt),
                torch.einsum("ea,eabc,eb->ec", rt, Qk, rt),
                (Qi * Qk).sum((1, 2)),
            ],
            dim=1,
        )

    def update_uq(self, u, Q, uk, Qk, rt, pu, pq, src, n):
        """Cap ``(u, Q)`` after edge messages and on-site couplings."""
        C = self.C
        qr = torch.einsum("eabc,eb->eac", Qk, rt)
        du_e = (
            pu[:, None, :C] * rt[:, :, None]
            + pu[:, None, C : 2 * C] * uk
            + pu[:, None, 2 * C :] * qr
        )
        rr = sym0(rt[:, :, None] * rt[:, None, :])
        ur = sym0(uk[:, :, None, :] * rt[:, None, :, None])
        dq_e = (
            pq[:, None, None, :C] * rr[..., None]
            + pq[:, None, None, C : 2 * C] * ur
            + pq[:, None, None, 2 * C :] * Qk
        )
        du = scatter_sum(du_e, src, n) + self.w_uq(torch.einsum("nabc,nbc->nac", Q, u))
        a, b = self.w_q1(u), self.w_q2v(u)
        dq = (
            scatter_sum(dq_e, src, n)
            + self.w_qlin(Q)
            + self.w_q2 * sym0(torch.einsum("nabc,nbdc->nadc", Q, Q))
            + sym0(a[:, :, None, :] * b[:, None, :, :])
        )
        return norm_cap(u + du, self.rho, (1,)), norm_cap(Q + dq, self.rho, (1, 2))

    def forward(self, h, u, Q, src, dst, rt, rbf, fc):
        n = h.shape[0]
        ui, uk, Qi, Qk = u[src], u[dst], Q[src], Q[dst]
        inv = self.edge_invariants(ui, uk, Qi, Qk, rt)
        m = self.message(torch.cat([h[src], h[dst], rbf, inv], dim=1))
        phi = self.phi(torch.nn.functional.silu(m)) * fc[:, None]
        C = self.C
        ph, pu, pq = phi[:, : -6 * C], phi[:, -6 * C : -3 * C], phi[:, -3 * C :]
        dh = scatter_sum(ph, src, n) + self.psi_h(
            torch.cat([h, self.self_invariants(u, Q)], dim=1)
        )
        u, Q = self.update_uq(u, Q, uk, Qk, rt, pu, pq, src, n)
        return h + dh, u, Q


N1 = math.sqrt(3 / (4 * math.pi))
C2 = 0.5 * math.sqrt(15 / math.pi)
D2 = 0.25 * math.sqrt(5 / math.pi)
E2 = 0.25 * math.sqrt(15 / math.pi)
TL_DEGREES = (1, 1, 2, 2, 3, 3, 4, 4)
TL_X_DIM = 256
BACKBONES = ("tl-linear", "tl-adapter")
FEATURE_KEYS = ("so3lr_x", "so3lr_ev")


def degree_blocks(degrees=TL_DEGREES) -> list[tuple[int, int, int]]:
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


def ev_invariants(ev: Tensor, degrees=TL_DEGREES) -> Tensor:
    """(N, n_ev) -> (N, len(degrees)): ``|e|^2 / sqrt(2l + 1)`` per block."""
    return torch.stack(
        [
            (ev[:, a:b] * ev[:, a:b]).sum(-1) / math.sqrt(b - a)
            for _, a, b in degree_blocks(degrees)
        ],
        -1,
    )


def ev_cartesian(ev: Tensor, degrees=TL_DEGREES) -> tuple[Tensor, Tensor]:
    """``(U (N, 3, K1), T (N, 3, 3, K2))``: every l = 1 block as a Cartesian
    vector and every l = 2 block as a traceless tensor (K1, K2 copies)."""
    blocks = degree_blocks(degrees)
    U = [l1_to_cartesian(ev[:, a:b]) for deg, a, b in blocks if deg == 1]
    T = [l2_to_cartesian(ev[:, a:b]) for deg, a, b in blocks if deg == 2]
    return torch.stack(U, -1), torch.stack(T, -1)


class SO3LRFeatureTrunk(nn.Module):
    def __init__(
        self,
        n_feat: int = 128,
        n_chan: int = 16,
        n_rbf: int = 16,
        r_cut: float = 5.0,
        rho_tr: float = 4.0,
        x_dim: int = TL_X_DIM,
        degrees=TL_DEGREES,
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
        self.rbf = GaussianRBF(n_rbf, r_cut)
        self.h_map = nn.Linear(x_dim + len(self.degrees), n_feat)
        self.u_gate = mlp(x_dim, n_feat, n_chan * self.k1, 2)
        self.q_gate = mlp(x_dim, n_feat, n_chan * self.k2, 2)
        self.layers = nn.ModuleList([AdapterLayer(n_feat, n_chan, n_rbf, rho_tr)])

    @staticmethod
    def edge_geometry(R: Tensor, edges: Tensor):
        """(r, r~, unit vector r~_ik) for edges (i, k) with R in Angstrom."""
        src, dst = edges
        d = R[dst] - R[src]
        r2 = (d * d).sum(-1)
        rt = torch.sqrt(r2 + EPS_R**2)
        return torch.sqrt(r2 + 1e-30), rt, d / rt[:, None]

    def project(self, x: Tensor, ev: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Projected ``(h, u, Q)`` from the features."""
        n, C = x.shape[0], self.n_chan
        h = self.h_map(torch.cat([x, ev_invariants(ev, self.degrees)], 1))
        U, T = ev_cartesian(ev, self.degrees)
        gu = self.u_gate(x).view(n, C, self.k1)
        gq = self.q_gate(x).view(n, C, self.k2)
        u = torch.einsum("nak,nck->nac", U, gu)
        Q = torch.einsum("nabk,nck->nabc", T, gq)
        return h, norm_cap(u, self.rho, (1,)), norm_cap(Q, self.rho, (1, 2))

    def forward(self, z: Tensor, R: Tensor, edges: Tensor, x: Tensor, ev: Tensor):
        """(h, u, Q, edge geometry); ``x``/``ev`` are the features of
        the atoms ``z`` at ``R`` (Angstrom), in the same atom order."""
        src, dst = edges
        r, rt_len, rt = self.edge_geometry(R, edges)
        fc = f_cut(r, self.r_cut)
        rbf = self.rbf(rt_len)
        dt = R.dtype
        h, u, Q = self.project(x.to(dt), ev.to(dt))
        for layer in self.layers:
            h, u, Q = layer(h, u, Q, src, dst, rt, rbf, fc)
        return h, u, Q, {"r": r, "rt": rt, "fc": fc, "rbf": rbf}

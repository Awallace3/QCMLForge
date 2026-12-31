"""Screened multipoles, short-range terms and variational polarization."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from . import kernels as K

A_POL = 0.385
C_POL = (48.0 * A_POL) ** (1.0 / 3.0)
EPS_POL = 1e-6
C_CT, C_NUC, R_CAP, ALPHA_CAP = 0.80, 0.25, 0.20, 0.35


# --- exchange ----------------------------------------------------------------


def overlap_decay(x: Tensor, y: Tensor) -> Tensor:
    """P_ov(x, y) exp(-x): exact two-center 1s^2 overlap prefactor times decay.

    ``P_ov = (1 + x) sinh(y)/y + x^2 (y cosh y - sinh y)/y^3``, evaluated by
    its even Taylor series in y for |y| < 1 (so it is smooth at y = 0).
    Requires x >= |y| (true when both exponents are positive).
    """
    # Avoid Tensor.abs() because PyTorch's abs_backward specializes the dynamic
    # pair length under torch.func.grad + aot_autograd; overlap_decay is even in y.
    ya = torch.where(y >= 0.0, y, -y)
    small = ya < 1.0
    y2 = torch.where(small, y * y, torch.zeros_like(y))
    s1 = torch.zeros_like(y)
    s2 = torch.zeros_like(y)
    for n in range(9, -1, -1):
        f = 1.0 / math.factorial(2 * n + 1)
        s1 = s1 * y2 + f
        s2 = s2 * y2 + f / (2 * n + 3)
    series = ((1.0 + x) * s1 + x * x * s2) * torch.exp(-x)
    ys = torch.where(small, torch.ones_like(ya), ya)
    ep, em = torch.exp(ys - x), torch.exp(-ys - x)
    sh, ch = 0.5 * (ep - em), 0.5 * (ep + em)
    closed = (1.0 + x) * sh / ys + x * x * (ys * ch - sh) / ys**3
    return torch.where(small, series, closed)


def exchange_pairs(
    r, rhat, A_i, A_j, B_ij, B_ji, pre_i, pre_j, omega, kappa, s_cut=None
):
    """E_exch per pair (E_h) >= 0 (Eq. 12)."""
    bbar = 0.5 * (B_ij + B_ji)
    delta = 0.5 * (B_ij - B_ji)
    ang = pre_i + pre_j + (omega * kappa).sum(-1)
    e = A_i * A_j / bbar**3 * torch.exp(ang) * overlap_decay(bbar * r, delta * r)
    return e if s_cut is None else e * s_cut


# --- charge transfer ---------------------------------------------------------


def charge_transfer_pairs(
    r, e_exch, z_i, z_j, gamma_sum, Bct_ij, Bct_ji, eps_ct: float = 1e-30, s_cut=None
):
    """Wall-bounded donor-acceptor CT per pair (E_h) <= 0 (Eq. 16)."""
    bbar = 0.5 * (Bct_ij + Bct_ji)
    delta = 0.5 * (Bct_ij - Bct_ji)
    e_t = gamma_sum / bbar**3 * overlap_decay(bbar * r, delta * r)
    if s_cut is not None:
        e_t = e_t * s_cut
    wall = C_CT * e_exch + C_NUC * z_i * z_j / torch.sqrt(r * r + R_CAP**2) * torch.exp(
        -ALPHA_CAP * r
    )
    m = e_t + wall + eps_ct
    den = ((e_t / m) ** 4 + (wall / m) ** 4 + (eps_ct / m) ** 4) ** 0.25
    return -e_t * (wall / m) / den


# --- dispersion --------------------------------------------------------------


def dispersion_pairs(
    r,
    a_i,
    a_j,
    eta_i,
    eta_j,
    r42_i,
    r42_j,
    af_i,
    af_j,
    a1,
    a2,
    s8,
    eps_q=1e-6,
    eps_c6=1e-12,
    s_cut=None,
):
    """(E_disp per pair (E_h) <= 0, C6_ij) with BJ damping (Eqs. 17-19)."""
    c6 = a_i * a_j * 2.0 * eta_i * eta_j / (eta_i + eta_j)
    ratio = (a_i + eps_q) * (a_j + eps_q) / ((af_i + eps_q) * (af_j + eps_q))
    c8 = 3.0 * c6 * r42_i * r42_j * ratio ** (1.0 / 3.0)
    r0 = a1 * torch.sqrt((c8 + eps_c6) / (c6 + eps_c6)) + a2
    e = -(c6 / (r**6 + r0**6) + s8 * c8 / (r**8 + r0**8))
    return (e if s_cut is None else e * s_cut), c6


# --- polarization ------------------------------------------------------------


def beta_pol(alpha_iso: Tensor) -> Tensor:
    return C_POL * (alpha_iso + EPS_POL) ** (-1.0 / 3.0)


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1)


def _mat_vec(T: Tensor, v: Tensor) -> Tensor:
    """T @ v over the last two / last axis with broadcasting."""
    return (T * v[..., None, :]).sum(-1)


MODES = ("table2d", "point")


def _two(bi: Tensor, bj: Tensor, r: Tensor, specs, mode: str) -> Tensor:
    if mode == "point":
        return K.point(r, torch.broadcast_shapes(bi.shape, bj.shape, r.shape), specs)
    if mode == "table2d":
        return K.two_center_table2d(bi, bj, r, specs)


def _one(b: Tensor, r: Tensor, specs, mode: str) -> Tensor:
    if mode == "point":
        return K.point(r, torch.broadcast_shapes(b.shape, r.shape), specs)
    return K.one_center_table(b, r, specs)


def _take(x, idx: Tensor):
    return {k: v[idx] for k, v in x.items()} if isinstance(x, dict) else x[idx]


def by_range(fn, x_min: Tensor, point_x, mode: str, *args):
    """``fn(*args, mode=mode)`` per pair, with pairs whose smallest Slater
    argument ``x_min = beta_min R`` exceeds ``point_x`` evaluated in the
    point-multipole limit (``fn(..., mode="point")``) instead.

    Every ``args`` entry is a per-pair tensor (or a dict of them) indexed on
    axis 0.  ``point_x=None`` runs every pair damped (exact).  The split is a
    data-dependent gather, so the cost of the damped kernels scales with the
    number of near pairs."""
    if mode not in MODES:
        raise ValueError(f"kernel mode {mode!r} not in {MODES}")
    if point_x is None or torch.compiler.is_compiling():
        return fn(*args, mode=mode)
    far = x_min > point_x
    near_i = torch.nonzero(~far).squeeze(-1)
    far_i = torch.nonzero(far).squeeze(-1)
    a = fn(*[_take(v, near_i) for v in args], mode=mode)
    b = fn(*[_take(v, far_i) for v in args], mode="point")
    out = a.new_zeros((x_min.shape[0],) + a.shape[1:])
    return out.index_put((near_i,), a).index_put((far_i,), b)


def elst_pairs_single(
    r: Tensor, rhat: Tensor, i: dict, j: dict, mode: str = "table2d"
) -> Tensor:
    """Single-shell Coulomb energy (hartree) including the deformation moments."""
    rc = r[:, None]
    tc = _two(
        torch.stack([i["b"], i["bc"], i["b"], i["bc"]], 1),
        torch.stack([j["b"], j["b"], j["bc"], j["bc"]], 1),
        rc,
        K.BAR1,
        mode,
    )[..., 0]
    oc = _one(torch.stack([j["b"], i["b"], j["bc"], i["bc"]], 1), rc, K.BAR1, mode)[
        ..., 0
    ]
    bar = (
        -i["z"] * (j["nc"] * oc[:, 2] + j["n"] * oc[:, 0])
        - j["z"] * (i["nc"] * oc[:, 3] + i["n"] * oc[:, 1])
        + i["nc"] * j["nc"] * tc[:, 3]
        + i["nc"] * j["n"] * tc[:, 1]
        + i["n"] * j["nc"] * tc[:, 2]
        + i["n"] * j["n"] * tc[:, 0]
    )
    energy = i["q"] * j["q"] / r - bar

    def two(key):
        return torch.stack([i[key], j[key]], 1)

    bi0, bj0 = i["bs"], j["bs"]
    Mi, Mj = i["M"], j["M"]
    Ti, Tj = i["T"], j["T"]

    # charges of one side (axis 1: i, j) vs the other side's single shell
    shell_b = torch.stack([bj0, bi0], 1)  # (P, 2)
    shell_M = torch.stack([Mj, Mi], 1)  # (P, 2, 3)
    shell_T = torch.stack([Tj, Ti], 1)  # (P, 2, 3, 3)
    clouds = torch.stack([two("bc"), two("b")], 2)  # (P, 2, 2)
    cloud = _two(
        clouds, shell_b[:, :, None], r[:, None, None], K.CHARGE_SHELL, mode
    )  # (P, 2, 2c, 2)
    nuc = _one(shell_b, r[:, None], K.CHARGE_SHELL, mode)  # (P, 2, 2)
    k = (
        two("z")[:, :, None] * nuc
        - two("nc")[:, :, None] * cloud[:, :, 0]
        - two("n")[:, :, None] * cloud[:, :, 1]
    )
    rh = rhat[:, None, :]
    u = _dot(shell_M, rh)  # (P, 2)
    t = _dot(_mat_vec(shell_T, rh), rh)
    sign = torch.tensor([-1.0, 1.0], dtype=r.dtype, device=r.device)
    energy = energy + (sign * k[..., 0] * u + k[..., 1] * t).sum(1)

    # single-shell multipole-multipole (1 x 1 instead of 2 x 2)
    a = _two(bi0, bj0, r, K.MM, mode)  # (P, 7)
    a53, a33, a74, a54, a95, a75, a55 = a.unbind(-1)
    ui, uj = _dot(Mi, rhat), _dot(Mj, rhat)
    Ri, Rj = _mat_vec(Ti, rhat), _mat_vec(Tj, rhat)
    ti, tj = _dot(Ri, rhat), _dot(Rj, rhat)
    mm = (
        -(3.0 * a53 * ui * uj - a33 * _dot(Mi, Mj))
        + (5.0 * a74 * ui * tj - 2.0 * a54 * _dot(Mi, Rj))
        - (5.0 * a74 * uj * ti - 2.0 * a54 * _dot(Mj, Ri))
        + (
            35.0 / 3.0 * a95 * ti * tj
            - 20.0 / 3.0 * a75 * _dot(Ri, Rj)
            + 2.0 / 3.0 * a55 * (Ti * Tj).sum((-1, -2))
        )
    )
    return energy + mm


def permanent_field_net_pair(
    r: Tensor,
    rhat: Tensor,
    beta_i: Tensor,
    beta_j: Tensor,
    qi: Tensor,
    mui: Tensor,
    thi: Tensor,
    qj: Tensor,
    muj: Tensor,
    thj: Tensor,
    mode: str = "table2d",
) -> Tensor:
    """Symmetric pair evaluation of :func:`permanent_field_net` for both
    directions ``(i <- j, j <- i)`` sharing one symmetric two-center kernel call.

    ``rhat`` points from ``i`` to ``j``. Returns shape ``(P, 2, 3)`` where
    ``[:, 0]`` is the field on ``i`` due to ``j`` (source-to-probe ``-rhat``)
    and ``[:, 1]`` is the field on ``j`` due to ``i`` (source-to-probe ``+rhat``).
    """
    a = _two(beta_i, beta_j, r, K.FIELD_SPECS, mode)
    a32, a53, a33, a74, a54 = a.unbind(-1)

    ur_j = _dot(muj, rhat)
    th_r_j = _mat_vec(thj, rhat)
    tr_j = _dot(th_r_j, rhat)
    f_on_i = (
        (-a32 * qj + 3.0 * a53 * ur_j - 5.0 * a74 * tr_j)[:, None] * rhat
        - a33[:, None] * muj
        + 2.0 * a54[:, None] * th_r_j
    )

    ur_i = _dot(mui, rhat)
    th_r_i = _mat_vec(thi, rhat)
    tr_i = _dot(th_r_i, rhat)
    f_on_j = (
        (a32 * qi + 3.0 * a53 * ur_i + 5.0 * a74 * tr_i)[:, None] * rhat
        - a33[:, None] * mui
        - 2.0 * a54[:, None] * th_r_i
    )
    return torch.stack([f_on_i, f_on_j], dim=1)


def _scale_vec(sqrt_alpha: Tensor, v: Tensor) -> Tensor:
    """Apply ``sqrt_alpha @ v`` supporting both isotropic ``(N,)`` and tensor ``(N, 3, 3)``."""
    if sqrt_alpha.ndim == 1:
        return sqrt_alpha[:, None] * v
    return _mat_vec(sqrt_alpha, v)


def polarization_system(
    sqrt_alpha: Tensor, rhat: Tensor, l33: Tensor, l53: Tensor, rhs: Tensor, b: dict
) -> tuple[Tensor, Tensor]:
    """The dense whitened system ``A = I + K`` (n, 3m, 3m) and its right-hand
    side (n, 3m, 1) on the slot layout, from the per-pair dipole kernels
    ``l33``, ``l53`` and per-atom ``rhs = S F`` (all detached here)."""
    k, l, d = b["pol_k"], b["pol_l"], b["pol_dimer"]
    lk, ll, local, adim = b["pol_lk"], b["pol_ll"], b["atom_local"], b["atom_dimer"]
    n, m = b["slots"].shape
    rh_d = rhat.detach()
    if sqrt_alpha.ndim == 1:
        s_kl = (sqrt_alpha[k].detach() * sqrt_alpha[l].detach())[:, None, None]
        eye3 = torch.eye(3, dtype=rh_d.dtype, device=rh_d.device)
        Kkl = s_kl * (
            l33.detach()[:, None, None] * eye3
            - 3.0 * l53.detach()[:, None, None] * rh_d[:, :, None] * rh_d[:, None, :]
        )
    else:
        S_k, S_l = sqrt_alpha[k].detach(), sqrt_alpha[l].detach()
        sk, sl = _mat_vec(S_k, rh_d), _mat_vec(S_l, rh_d)
        SS = (S_k[..., :, :, None] * S_l[..., None, :, :]).sum(-2)
        Kkl = (
            l33.detach()[:, None, None] * SS
            - 3.0 * l53.detach()[:, None, None] * sk[:, :, None] * sl[:, None, :]
        )
    blocks = rhs.new_zeros((n, m, m, 3, 3))
    blocks = blocks.index_put((d, lk, ll), Kkl).index_put(
        (d, ll, lk), Kkl.transpose(1, 2)
    )
    A = blocks.permute(0, 1, 3, 2, 4).reshape(n, 3 * m, 3 * m)
    A = A + torch.eye(3 * m, dtype=A.dtype, device=A.device)
    rhs_dense = rhs.new_zeros((n, m, 3)).index_put((adim, local), rhs.detach())
    return A, rhs_dense.reshape(n, 3 * m, 1)


def solve_spd_cholesky(
    A: Tensor,
    rhs: Tensor,
    jitters: tuple[float, ...] = (1e-4, 1e-2, 1e-1),
) -> tuple[Tensor, Tensor | None, Tensor, int]:
    """Solve ``A w = rhs`` for a batch of symmetric matrices ``A`` (n, d, d)
    using Cholesky with an explicit SPD guard on ``cholesky_ex``'s ``info``.

    Under ``torch.compile`` the fast path runs without host synchronization.
    In eager mode, any matrix with ``info != 0`` retries with escalating
    diagonal jitter and finally falls back to regularized LU (``linalg.solve``),
    preventing silent NaN propagation.

    Returns ``(w, L_or_none, A_effective, n_fallback)`` where ``L_or_none`` is
    a valid Cholesky factor for every batch element when all systems factored
    cleanly (possibly after jitter), or ``None`` if LU fallback was required.
    """
    L, info = torch.linalg.cholesky_ex(A)
    if torch.compiler.is_compiling():
        return torch.cholesky_solve(rhs, L), L, A, 0
    bad = info != 0
    if not bool(bad.any()):
        return torch.cholesky_solve(rhs, L), L, A, 0

    n_fb = int(bad.sum().item())
    A_eff = A.clone()
    L_eff = L.clone()
    w = torch.empty_like(rhs)
    ok = ~bad
    if bool(ok.any()):
        w[ok] = torch.cholesky_solve(rhs[ok], L[ok])

    eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    rem = bad.clone()
    for jit in jitters:
        if not bool(rem.any()):
            break
        A_try = A[rem] + jit * eye
        L_try, info_try = torch.linalg.cholesky_ex(A_try)
        fixed = info_try == 0
        if bool(fixed.any()):
            rem_idx = torch.nonzero(rem).squeeze(-1)
            fix_idx = rem_idx[fixed]
            A_eff[fix_idx] = A_try[fixed]
            L_eff[fix_idx] = L_try[fixed]
            w[fix_idx] = torch.cholesky_solve(rhs[fix_idx], L_try[fixed])
            rem[fix_idx] = False

    if bool(rem.any()):
        A_lu = A[rem] + jitters[-1] * eye
        A_eff[rem] = A_lu
        w[rem] = torch.linalg.solve(A_lu, rhs[rem])
        return w, None, A_eff, n_fb
    return w, L_eff, A_eff, n_fb


def polarization(
    R_b: Tensor,
    sqrt_alpha: Tensor,
    beta_p: Tensor,
    field: Tensor,
    b: dict,
    exact_2nd_order: bool = False,
) -> Tensor:
    """Variational Gordon1-whitened polarization per dimer (E_h, <= 0).

    Solves ``(I + K) w = S F`` per dimer on the dense slot layout
    (``batching.dimer_layout``) with ``K_kl = S_k T_kl S_l`` and evaluates
    ``U = 1/2 |w|^2 + sum_{k<l} p_k T_kl p_l - p . F`` with ``p = S w*`` and
    ``w*`` held fixed (envelope theorem: exact forces and parameter
    gradients), so the dense matrix is never differentiated.
    ``exact_2nd_order``: substitute the IFT-exact ``w_ift`` into ``U`` so
    both 1st-order forces ``-dU/dR`` AND 2nd-order mixed force-loss gradients
    ``d(-dU/dR)/dtheta`` are exact to machine precision without ever
    differentiating through ``cholesky_ex``.
    Returns energy per structure in hartree.
    """
    k, l, d = b["pol_k"], b["pol_l"], b["pol_dimer"]
    local, adim = b["atom_local"], b["atom_dimer"]
    n, m = b["slots"].shape
    r, rhat = K.safe_unit(R_b[k] - R_b[l])
    lam = by_range(
        lambda bk, bl, rr, mode: _two(bk, bl, rr, K.DIPOLE_T, mode),
        r * torch.minimum(beta_p[k], beta_p[l]),
        26.0,
        "table2d",
        beta_p[k],
        beta_p[l],
        r,
    )
    l33, l53 = lam[:, 0], lam[:, 1]
    rhs = _scale_vec(sqrt_alpha, field)  # (N, 3)
    L_chol: Tensor | None = None
    A_eff: Tensor | None = None
    with torch.no_grad():
        A, rhs_dense = polarization_system(sqrt_alpha, rhat, l33, l53, rhs, b)
        w_dense, L_chol, A_eff, _ = solve_spd_cholesky(A, rhs_dense)
        w_star = w_dense.reshape(n, m, 3)[adim, local]  # (N, 3)

    if exact_2nd_order:
        # Exact IFT surrogate w_ift = w* + A^{-1} d(rhs - K w*_stop):
        #   - value == w* identically;
        #   - 1st derivative dw_ift/d(R, theta) == dw*/d(R, theta) exactly;
        #   - since dU/dw(w*) = 0 and d/dtheta[dU/dw(w_ift)] = 0 identically,
        #     U(w_ift) yields exact 1st-order forces AND exact 2nd-order
        #     d(-dU/dR)/dtheta without differentiating through Cholesky.
        p_star = _scale_vec(sqrt_alpha, w_star)
        pk0, pl0 = p_star[k], p_star[l]
        tp_k = l33[:, None] * pl0 - 3.0 * l53[:, None] * _dot(pl0, rhat)[:, None] * rhat
        tp_l = l33[:, None] * pk0 - 3.0 * l53[:, None] * _dot(pk0, rhat)[:, None] * rhat
        tp = R_b.new_zeros(R_b.shape).index_add(0, k, tp_k).index_add(0, l, tp_l)
        r_grad = rhs - _scale_vec(sqrt_alpha, tp)
        delta_r = r_grad - r_grad.detach()
        delta_dense = (
            rhs.new_zeros((n, m, 3))
            .index_put((adim, local), delta_r)
            .reshape(n, 3 * m, 1)
        )
        if L_chol is not None:
            dw_dense = torch.cholesky_solve(delta_dense, L_chol)
        else:
            dw_dense = torch.linalg.solve(A_eff, delta_dense)
        dw = dw_dense.reshape(n, m, 3)[adim, local]
        w_star = w_star + dw
    w_e = w_star
    p = _scale_vec(sqrt_alpha, w_e)
    per_atom = 0.5 * _dot(w_e, w_e) - _dot(p, field)
    pk, pl = p[k], p[l]
    per_pair = l33 * _dot(pk, pl) - 3.0 * l53 * _dot(pk, rhat) * _dot(pl, rhat)
    energy = R_b.new_zeros(n).index_add(0, adim, per_atom).index_add(0, d, per_pair)

    return energy

"""Intermolecular terms and the dense dimer polarization solve."""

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
    ya = y.abs()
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


def exchange_pairs(r, A_i, A_j, B_ij, B_ji, pre_i, pre_j):
    """E_exch per pair (E_h) >= 0 (Eq. 12)."""
    bbar = 0.5 * (B_ij + B_ji)
    delta = 0.5 * (B_ij - B_ji)
    ang = pre_i + pre_j
    e = A_i * A_j / bbar**3 * torch.exp(ang) * overlap_decay(bbar * r, delta * r)
    return e


# --- charge transfer ---------------------------------------------------------


def charge_transfer_pairs(
    r, e_exch, z_i, z_j, gamma_sum, Bct_ij, Bct_ji, eps_ct: float = 1e-30
):
    """Wall-bounded donor-acceptor CT per pair (E_h) <= 0 (Eq. 16)."""
    bbar = 0.5 * (Bct_ij + Bct_ji)
    delta = 0.5 * (Bct_ij - Bct_ji)
    e_t = gamma_sum / bbar**3 * overlap_decay(bbar * r, delta * r)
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
):
    """(E_disp per pair (E_h) <= 0, C6_ij) with BJ damping (Eqs. 17-19)."""
    c6 = a_i * a_j * 2.0 * eta_i * eta_j / (eta_i + eta_j)
    ratio = (a_i + eps_q) * (a_j + eps_q) / ((af_i + eps_q) * (af_j + eps_q))
    c8 = 3.0 * c6 * r42_i * r42_j * ratio ** (1.0 / 3.0)
    r0 = a1 * torch.sqrt((c8 + eps_c6) / (c6 + eps_c6)) + a2
    e = -(c6 / (r**6 + r0**6) + s8 * c8 / (r**8 + r0**8))
    return e, c6


# --- polarization ------------------------------------------------------------


def beta_pol(alpha_iso: Tensor) -> Tensor:
    return C_POL * (alpha_iso + EPS_POL) ** (-1.0 / 3.0)


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1)


def _mat_vec(T: Tensor, v: Tensor) -> Tensor:
    """T @ v over the last two / last axis with broadcasting."""
    return (T * v[..., None, :]).sum(-1)


def elst_pairs(r: Tensor, rhat: Tensor, i: dict, j: dict) -> Tensor:
    """Coulomb energy (hartree) for a core, valence and deformation density.

    ``i``/``j``: ``z``, ``nc``, ``bc``, ``n``, ``b``, ``q`` (P,) and the
    deformation dipole ``M``, quadrupole ``T`` and exponent ``bs``.
    ``rhat`` points from i to j.
    """
    rc = r[:, None]
    # monopole: q_i q_j / R minus the decaying complements
    tc = K.two_center(
        torch.stack([i["b"], i["bc"], i["b"], i["bc"]], 1),
        torch.stack([j["b"], j["b"], j["bc"], j["bc"]], 1),
        rc,
        K.BAR1,
    )[..., 0]
    oc = K.one_center(torch.stack([j["b"], i["b"], j["bc"], i["bc"]], 1), rc, K.BAR1)[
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

    # Charges of one side (axis 1: i, j) vs the opposite deformation shell.
    def two(key):
        return torch.stack([i[key], j[key]], 1)

    shell_b = torch.stack([j["bs"], i["bs"]], 1)
    shell_M = torch.stack([j["M"], i["M"]], 1)
    shell_T = torch.stack([j["T"], i["T"]], 1)
    clouds = torch.stack([two("bc"), two("b")], 2)  # (P, 2, 2)
    cloud = K.two_center(clouds, shell_b[..., None], r[:, None, None], K.CHARGE_SHELL)
    nuc = K.one_center(shell_b, rc, K.CHARGE_SHELL)
    k = (
        two("z")[..., None] * nuc
        - two("nc")[..., None] * cloud[:, :, 0]
        - two("n")[..., None] * cloud[:, :, 1]
    )
    rh = rhat[:, None, :]
    u = _dot(shell_M, rh)
    t = _dot(_mat_vec(shell_T, rh), rh)
    sign = torch.tensor([-1.0, 1.0], dtype=r.dtype, device=r.device)
    energy = energy + (sign * k[..., 0] * u + k[..., 1] * t).sum(1)
    return energy + _multipole_pairs(r, rhat, i, j)


def _multipole_pairs(r, rhat, i, j):
    a = K.two_center(i["bs"], j["bs"], r, K.MM)
    a53, a33, a74, a54, a95, a75, a55 = a.unbind(-1)
    Mi, Mj = i["M"], j["M"]
    Ri, Rj = _mat_vec(i["T"], rhat), _mat_vec(j["T"], rhat)
    UI, UJ = _dot(Mi, rhat), _dot(Mj, rhat)
    TI, TJ = _dot(Ri, rhat), _dot(Rj, rhat)
    return (
        -(3.0 * a53 * UI * UJ - a33 * _dot(Mi, Mj))
        + (5.0 * a74 * UI * TJ - 2.0 * a54 * _dot(Mi, Rj))
        - (5.0 * a74 * UJ * TI - 2.0 * a54 * _dot(Mj, Ri))
        + (
            35.0 / 3.0 * a95 * TI * TJ
            - 20.0 / 3.0 * a75 * _dot(Ri, Rj)
            + 2.0 / 3.0 * a55 * (i["T"] * j["T"]).sum((-1, -2))
        )
    )


def permanent_field_net(
    r: Tensor,
    rhat: Tensor,
    beta_probe: Tensor,
    beta_src: Tensor,
    q: Tensor,
    mu: Tensor,
    th: Tensor,
) -> Tensor:
    """Field (E_h/(e bohr)) of a source's net permanent multipoles ``(q, mu, th)``
    on a Slater(``beta_probe``) probe, damped by a single two-center Gordon1
    kernel ``G1(beta_probe, beta_src)``; ``rhat`` points from source to probe."""
    a = K.two_center(beta_probe, beta_src, r, K.FIELD_SPECS)
    a32, a53, a33, a74, a54 = a.unbind(-1)
    ur = _dot(mu, rhat)
    th_r = _mat_vec(th, rhat)
    tr = _dot(th_r, rhat)
    return (
        (a32 * q + 3.0 * a53 * ur + 5.0 * a74 * tr)[:, None] * rhat
        - a33[:, None] * mu
        - 2.0 * a54[:, None] * th_r
    )


def polarization_system(
    sqrt_alpha: Tensor, rhat: Tensor, l33: Tensor, l53: Tensor, rhs: Tensor, b: dict
) -> tuple[Tensor, Tensor]:
    """The dense whitened system ``A = I + K`` (n, 3m, 3m) and its right-hand
    side (n, 3m, 1) on the slot layout, from the per-pair dipole kernels
    ``l33``, ``l53`` and per-atom ``rhs = S F``."""
    k, l, d = b["pol_k"], b["pol_l"], b["pol_dimer"]
    lk, ll, local, adim = b["pol_lk"], b["pol_ll"], b["atom_local"], b["atom_dimer"]
    n, m = b["slots"].shape
    S_k, S_l = sqrt_alpha[k], sqrt_alpha[l]
    sk, sl = _mat_vec(S_k, rhat), _mat_vec(S_l, rhat)
    SS = (S_k[..., :, :, None] * S_l[..., None, :, :]).sum(-2)
    Kkl = (
        l33[:, None, None] * SS
        - 3.0 * l53[:, None, None] * sk[:, :, None] * sl[:, None, :]
    )
    blocks = rhs.new_zeros((n, m, m, 3, 3))
    blocks = blocks.index_put((d, lk, ll), Kkl).index_put(
        (d, ll, lk), Kkl.transpose(1, 2)
    )
    A = blocks.permute(0, 1, 3, 2, 4).reshape(n, 3 * m, 3 * m)
    A = A + torch.eye(3 * m, dtype=A.dtype, device=A.device)
    rhs_dense = rhs.new_zeros((n, m, 3)).index_put((adim, local), rhs)
    return A, rhs_dense.reshape(n, 3 * m, 1)


def polarization(
    R_b: Tensor, sqrt_alpha: Tensor, beta_p: Tensor, field: Tensor, b: dict
):
    """Whitened induced-dipole solve; return the stationary energy in hartree."""
    k, l = b["pol_k"], b["pol_l"]
    r, rhat = K.safe_unit(R_b[k] - R_b[l])
    lam = K.two_center(beta_p[k], beta_p[l], r, K.DIPOLE_T)
    rhs = _mat_vec(sqrt_alpha, field)
    A, rhs_dense = polarization_system(sqrt_alpha, rhat, lam[:, 0], lam[:, 1], rhs, b)
    w = torch.cholesky_solve(rhs_dense, torch.linalg.cholesky(A))
    return -0.5 * (w * rhs_dense).sum((1, 2))

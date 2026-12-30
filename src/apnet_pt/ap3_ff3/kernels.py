"""Reduced Gordon-1 Slater kernels with Gauss-Jacobi quadrature."""

import math

import numpy as np
import torch
from torch import Tensor

X_SWITCH = 8.0
K_MAX = 8
N_SERIES = 40
N_QUAD = 16

# lambda^eq_n = poly_n(x) e^-x + P_{k_n}(x); poly coefficients by power of x.
_EQ_POLY = {
    1: (0.0, 5.0 / 16.0, 5.0 / 16.0, 7.0 / 48.0),
    3: (0.0, 0.0, 0.0, 1.0 / 48.0, 1.0 / 48.0),
    5: (0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 720.0),
    7: (),
    9: (),
}
_EQ_TAIL = {1: 4, 3: 5, 5: 6, 7: 7, 9: 8}
# 1-center (point vs Slater): lambda1 = x e^-x / 2 + P2, lambda3 = P3, lambda5 = P4.
_1C_POLY = {1: (0.0, 0.5), 3: (), 5: ()}
_1C_TAIL = {1: 2, 3: 3, 5: 4}
# Upper-tail complements 1 - lambda_1 = poly(x) e^-x.
_EQ_BAR1 = (1.0, 11.0 / 16.0, 3.0 / 16.0, 1.0 / 48.0)
_1C_BAR1 = (1.0, 0.5)


def gauss_jacobi_11(n: int = N_QUAD) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Nodes v and weights w on [0, 1] with sum w g(v) = int v(1-v) g(v) dv.

    Gauss-Jacobi(1, 1) nodes are the roots of P'_{n+1} (Legendre); weights
    integrate each Lagrange basis polynomial against v(1 - v) with a 64-point
    Gauss-Legendre rule (exact for these degrees).
    """
    leg = np.polynomial.legendre
    t = np.sort(np.real(leg.legroots(leg.legder([0] * (n + 1) + [1]))))
    xs, ws = leg.leggauss(64)
    weights = []
    for i in range(n):
        others = np.delete(t, i)
        basis = np.prod((xs[:, None] - others) / (t[i] - others), axis=1)
        weights.append(float(np.sum(ws * (1 - xs**2) * basis)))
    v = (1.0 + t) / 2.0
    w = np.asarray(weights) / 8.0  # v(1-v) dv = (1 - t^2)/4 dt/2
    return tuple(v.tolist()), tuple(w.tolist())


BAR1 = (("bar1", 1),)
CHARGE_SHELL = ((3, 2), (5, 3))
MM = ((5, 3), (3, 3), (7, 4), (5, 4), (9, 5), (7, 5), (5, 5))
FIELD_SPECS = ((3, 2), (5, 3), (3, 3), (7, 4), (5, 4))
DIPOLE_T = ((3, 3), (5, 3))
# quadrature evaluated once at import (numpy is not traceable)
NODES, WEIGHTS = gauss_jacobi_11()


def _tails(x: Tensor) -> list[Tensor]:
    """[R_0(x), ..., R_K_MAX(x)] for 0 <= x <= X_SWITCH (FF-1's recurrence)."""
    term = torch.full_like(x, 1.0 / math.factorial(K_MAX))
    acc = term
    for m in range(1, N_SERIES):
        term = term * (x / (m + K_MAX))
        acc = acc + term
    out = [acc]
    for k in range(K_MAX - 1, -1, -1):
        out.append(1.0 / math.factorial(k) + x * out[-1])
    return out[::-1]


def _reduced(x: Tensor, specs, two_center: bool) -> Tensor:
    """lambda_n(x)/x^p for every spec, stacked on a new last axis."""
    poly, tail, bar = (
        (_EQ_POLY, _EQ_TAIL, _EQ_BAR1) if two_center else (_1C_POLY, _1C_TAIL, _1C_BAR1)
    )
    x = x.clamp_min(0.0)
    small_region = x <= X_SWITCH
    # each branch's argument by where, not clamp: at x == X_SWITCH the slope
    # must follow the branch evaluated there, and torch >= 2.15 gives clamp a
    # zero gradient exactly at its bound (table nodes sit on X_SWITCH)
    switch = torch.full_like(x, X_SWITCH)
    xs = torch.where(small_region, x, switch)
    xl = torch.where(small_region, switch, x)
    ex, exl = torch.exp(-x), torch.exp(-xl)
    needs_tail = any(n != "bar1" for n, _ in specs)
    tails = _tails(xs) if needs_tail else None
    out = []
    for n, p in specs:
        if n == "bar1":
            val = sum(c * x**m for m, c in enumerate(bar)) * ex
            out.append(val / x**p if p else val)
            continue
        val = torch.zeros_like(x)
        for m, c in enumerate(poly[n]):
            if c != 0.0:
                val = val + c * x ** (m - p)
        val = val * ex
        k = tail[n]
        small = ex * x ** (k - p) * tails[k] if k > p else ex * tails[k]
        head = sum(xl**m / math.factorial(m) for m in range(k))
        large = (1.0 - exl * head) / xl**p
        out.append(val + torch.where(small_region, small, large))
    return torch.stack(out, dim=-1)


def _powers(c: Tensor, specs) -> Tensor:
    return torch.stack([c**p for _, p in specs], dim=-1)


def one_center(beta: Tensor, r: Tensor, specs) -> Tensor:
    """Point charge vs Slater(beta): lambda_n / R^p, shape ``(..., n_specs)``.

    ``beta`` and ``r`` broadcast (e.g. ``beta`` (P, K) against ``r`` (P, 1)).
    """
    return _reduced(beta * r, specs, False) * _powers(beta, specs)


def two_center(beta_i: Tensor, beta_j: Tensor, r: Tensor, specs) -> Tensor:
    """Slater(beta_i) vs Slater(beta_j): lambda_n / R^p, ``(..., n_specs)``.

    FF-1's 16-point Gauss-Jacobi(1, 1) Feynman-Schwinger rule, vectorized
    over the broadcast shape of ``beta_i``, ``beta_j`` and ``r``.
    """
    v = torch.tensor(NODES, dtype=r.dtype, device=r.device)
    w = torch.tensor(WEIGHTS, dtype=r.dtype, device=r.device)
    bi, bj, rr = beta_i[..., None], beta_j[..., None], r[..., None]
    u = (1.0 - v) * bi + v * bj
    c = bi * bj / u
    wt = 12.0 * w * u * (bi + u) * (bj + u) / (bi + bj) ** 3
    return (wt[..., None] * _powers(c, specs) * _reduced(c * rr, specs, True)).sum(-2)


def safe_unit(vec: Tensor, eps: float = 1e-300) -> tuple[Tensor, Tensor]:
    """(|vec|, vec/|vec|), finite with finite gradients at vec = 0."""
    r2 = (vec * vec).sum(-1)
    r = torch.sqrt(r2.clamp_min(max(eps, torch.finfo(vec.dtype).tiny)))
    return r, vec / r[..., None]

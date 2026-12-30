"""Element transforms, bounded property projections and screening."""

import math

import torch
from torch import Tensor, nn

from . import elements
from .layers import ANG2BOHR

H2KCAL = 627.5095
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


def default_element_init() -> dict:
    """Element starting tables (bohr^-1, E_h^1/2 bohr^3/2): exchange B0 = the
    valence density exponent, A0 from a generic MASTIFF-like amplitude, and
    CT donor/acceptor amplitudes at ~0.22 A0 (CT ~ 10% of exchange)."""
    beta = elements.table("beta_val")
    a0 = [30.0 * b**1.5 / math.sqrt(H2KCAL) for b in beta]
    return {
        "beta": beta,
        "B": list(beta),
        "A": a0,
        "D": [0.22 * a for a in a0],
        "C": [0.22 * a for a in a0],
    }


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


BOHR2ANG = 1.0 / ANG2BOHR
# Default initial screening factors for classes (1-2, 1-3, 1-4); class 3 (inter) is fixed at 1.0.
DEFAULT_SCREEN_EXCH = (0.005, 0.02, 0.30)
DEFAULT_SCREEN_CT = (0.005, 0.02, 0.30)
DEFAULT_SCREEN_POL = (0.005, 0.02, 0.25)
DEFAULT_SCREEN_ELST = (0.005, 0.02, 0.50)
DEFAULT_MSG_WEIGHTS = (0.95, 0.15, 0.02)


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def smooth_switch(r: Tensor, r_on: float = 3.8, r_cut: float = 4.5) -> Tensor:
    """C^2 quintic Hermite switch: 1 for ``r <= r_on``, 0 for ``r >= r_cut``."""
    span = float(r_cut - r_on)
    if span <= 0.0:
        raise ValueError(f"r_cut ({r_cut}) must exceed r_on ({r_on})")
    u = ((r - r_on) / span).clamp(0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    return 1.0 - 10.0 * u3 + 15.0 * u2 * u2 - 6.0 * u3 * u2


def zbl_switched_pairs(
    r_ang: Tensor,
    zi: Tensor,
    zj: Tensor,
    r_cut: float = 1.5,
) -> Tensor:
    """Universal ZBL nuclear repulsion (kcal/mol) with SO3LR's C^inf switch off
    by ``r_cut`` Angstrom. Parameter-free and smooth through 2nd-order autograd."""
    pd = r_ang.dtype
    z1 = zi.to(pd)
    z2 = zj.to(pd)
    inside = (r_ang > 0.0) & (r_ang < r_cut)
    # Safe distances inside (0, r_cut) so unused branch never generates NaN grads
    r_safe = torch.where(inside, r_ang, torch.full_like(r_ang, 0.5 * r_cut))
    a_u = 0.8854 * BOHR2ANG / (z1.pow(0.23) + z2.pow(0.23))
    x = r_safe / a_u
    phi = (
        0.18175 * torch.exp(-3.19980 * x)
        + 0.50986 * torch.exp(-0.94229 * x)
        + 0.28022 * torch.exp(-0.40290 * x)
        + 0.02817 * torch.exp(-0.20162 * x)
    )
    e_kcal = (z1 * z2 / (r_safe * ANG2BOHR)) * phi * H2KCAL
    u = (r_safe / r_cut).clamp(1e-6, 1.0 - 1e-6)
    # Compute w = 1 / (1 + exp(1/(1-u) - 1/u)) stably without exp(-inf) NaN grads
    arg = (1.0 / (1.0 - u) - 1.0 / u).clamp(-80.0, 80.0)
    w = torch.sigmoid(-arg)
    return torch.where(inside, e_kcal * w, torch.zeros_like(r_ang))


EV_PER_KCAL = 1.0 / 23.060548
MAX_Z = 128


def per_structure(batch: dict, per_atom: Tensor) -> Tensor:
    """Sum a per-atom quantity over each structure (float64)."""
    n_struct = batch["n_dimer"].shape[0] if "n_dimer" in batch else int(batch["n"])
    out = per_atom.new_zeros(n_struct, dtype=torch.float64)
    return out.index_add(0, batch["atom_dimer"], per_atom.to(torch.float64))


class ElementShift(nn.Module):
    """Learned per-element energy shift for each reference group (eV),
    initialised to zero: a correction to the least-squares reference."""

    def __init__(self, groups: list[str]):
        super().__init__()
        self.groups = list(groups)
        self.shift = nn.Parameter(
            torch.zeros(len(self.groups), MAX_Z, dtype=torch.float64)
        )

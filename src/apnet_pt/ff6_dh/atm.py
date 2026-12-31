"""Atomic many-body dispersion for finite systems (bohr, hartree).

The London pair rule uses omega = 4 eta / 3. Here eta is the dispersion
output, not charge hardness. No fragment labels enter the correction.
"""

import math

import torch
from torch import Tensor, nn

from .layers import ANG2BOHR


def _edges(
    xyz: Tensor, i: Tensor, j: Tensor, beta: float | Tensor, cutoff: float | None
) -> tuple[Tensor, Tensor, Tensor]:
    return _edge_vectors(xyz[j] - xyz[i], beta, cutoff)


def _edge_vectors(
    delta: Tensor, beta: float | Tensor, cutoff: float | None
) -> tuple[Tensor, Tensor, Tensor]:
    """TT6 dipole factors for finite or image-resolved displacements."""
    r = delta.norm(dim=-1).clamp_min(1e-8)
    # Regularized lower gamma is TT6 without near-origin cancellation.
    radial = torch.special.gammainc(r.new_tensor(7.0), beta * r) / r.pow(3)
    if cutoff is not None:
        t = ((cutoff - r / ANG2BOHR) / 2).clamp(0, 1)
        radial = radial * (t**3 * (10 + t * (6 * t - 15)))
    return delta / r[:, None], r, radial


def _blocks(unit: Tensor, strength: Tensor) -> Tensor:
    identity = torch.eye(3, device=unit.device, dtype=unit.dtype)
    return strength[:, None, None] * (
        identity - 3 * unit[:, :, None] * unit[:, None, :]
    )


def _matrix(
    blocks: Tensor, n: int, width: int, group: Tensor, left: Tensor, right: Tensor
) -> Tensor:
    upper = blocks.new_zeros(n, width, width, 3, 3).index_put(
        (group, left, right), blocks
    )
    matrix = upper.transpose(2, 3).reshape(n, width * 3, width * 3)
    return matrix + matrix.transpose(1, 2)


def _check_range(beta: float, cutoff: float | None) -> None:
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite (inverse bohr)")
    if cutoff is not None and (not math.isfinite(cutoff) or cutoff <= 2):
        raise ValueError("cutoff must exceed the 2 angstrom switching width")


def _cycles(matrix, square, group, local, slots):
    cycles = (square * matrix).sum(-1)
    return cycles.reshape(*slots.shape, 3).sum(-1)[group, local]


class AtomicATM(nn.Module):
    """Exact single-oscillator ATM via a batched dipole-matrix product.

    Parameters
    ----------
    beta : float
        Common TT6 exponent in inverse bohr. Experimental, not D4 parameters.
    cutoff : float or None
        Edge cutoff in angstrom, switched over the last 2 angstrom.
        None disables truncation for reference calculations.

    Notes
    -----
    Dense O(B M^3) work for B structures padded to M sites; O(B M^2)
    storage. The cutoff damps edges but does not shrink the dense product.
    """

    def __init__(self, beta: float = 1.5, cutoff: float | None = 10.0):
        super().__init__()
        _check_range(beta, cutoff)
        self.beta, self.cutoff = beta, cutoff

    def get_extra_state(self) -> tuple[float, float | None]:
        return self.beta, self.cutoff

    def set_extra_state(self, state: tuple[float, float | None]) -> None:
        _check_range(*state)
        self.beta, self.cutoff = state

    @staticmethod
    def _check_edges(edge_beta: Tensor, i: Tensor) -> None:
        if (
            edge_beta.ndim != 1
            or edge_beta.shape != i.shape
            or edge_beta.device != i.device
            or not edge_beta.is_floating_point()
        ):
            raise ValueError("edge_beta must be a floating vector aligned with ai, aj")

    def forward(
        self,
        xyz: Tensor,
        alpha: Tensor,
        eta: Tensor,
        batch: dict,
        *,
        edge_beta: Tensor | None = None,
    ) -> Tensor:
        """Return hartree per structure from unique undirected pairs.

        Optional positive ``edge_beta`` (inverse bohr) replaces the scalar
        exponent, in ``ai, aj`` order. Keep it attached for response forces.
        """
        matrix, w = self._couplings(xyz, alpha, eta, batch, edge_beta)
        group, local = batch["atom_dimer"], batch["atom_local"]
        # tr(Tij Tjk Tki) = 3 (1 + 3 cos_i cos_j cos_k). Each center
        # occurs twice per triangle; 3 * 2 / 4 gives the C9 prefactor.
        centers = _cycles(
            matrix, torch.bmm(matrix, matrix), group, local, batch["slots"]
        )
        return (
            w.new_zeros(batch["slots"].shape[0]).index_add(0, group, centers * w) * 0.25
        )

    def _couplings(self, xyz, alpha, eta, batch, edge_beta):
        i, j = batch["ai"], batch["aj"]
        if edge_beta is not None:
            self._check_edges(edge_beta, i)
        beta = self.beta if edge_beta is None else edge_beta.to(xyz)
        unit, _, radial = _edges(xyz, i, j, beta, self.cutoff)
        w = eta * (4 / 3)
        aw = (alpha * w).sqrt()
        g = radial * aw[i] * aw[j] / (w[i] + w[j])
        group, local = batch["atom_dimer"], batch["atom_local"]
        n, width = batch["slots"].shape
        matrix = _matrix(_blocks(unit, g), n, width, group[i], local[i], local[j])
        return matrix, w


class SiteATM(nn.Module):
    """Damp ATM with the live Becke–Johnson pair radius.

    The kernel's beta (inverse bohr) is the free-carbon reference.
    """

    def __init__(self, kernel: AtomicATM | None = None):
        super().__init__()
        self.kernel = AtomicATM(beta=1.2) if kernel is None else kernel

    def forward(
        self,
        xyz: Tensor,
        alpha: Tensor,
        eta: Tensor,
        batch: dict,
        *,
        r42: Tensor,
        alpha_free: Tensor,
        a1: Tensor,
        a2: Tensor,
    ) -> Tensor:
        beta = self._edge_beta(alpha, eta, batch, r42, alpha_free, a1, a2)
        return self.kernel(xyz, alpha, eta, batch, edge_beta=beta)

    def _edge_beta(self, alpha, eta, batch, r42, alpha_free, a1, a2):
        i, j, z = batch["ai"], batch["aj"], batch["z"]
        # Match dispersion_pairs, including its small-coefficient regularizers.
        q = (alpha + 1e-6) / (alpha_free[z] + 1e-6)
        c6 = alpha[i] * alpha[j] * 2 * eta[i] * eta[j] / (eta[i] + eta[j])
        element = 3 * r42[z[i]] * r42[z[j]]
        c8 = c6 * element * (q[i] * q[j]).pow(1 / 3)
        radius = a1 * ((c8 + 1e-12) / (c6 + 1e-12)).sqrt() + a2
        carbon = a2 + a1 * math.sqrt(3) * r42[6]
        return self.kernel.beta * carbon / radius

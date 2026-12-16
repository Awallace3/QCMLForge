"""Atomic many-body dispersion for finite systems (bohr, hartree).

The FF5 pair rule is the London rule with omega = 4 eta / 3. Here eta
is the dispersion output, not charge hardness. All three paths share the
same damped dipole interaction. No molecular labels enter the correction.
"""

import math

import torch
from torch import Tensor, nn

from ..ff1.trunk import ANG2BOHR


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


def _atm_response(couplings, xyz, alpha, eta, group, local, slots, scale):
    """Energy and gradients of its sum, differentiable for force training.

    E = scale/4 tr(W M³), where W repeats each frequency three times.
    M is symmetric, so dE/dM uses W M² + M² W + M W M. Reuse the
    forward square instead of differentiating two separate GEMM operands.
    Only the edge construction needs a generic pullback.
    """
    (matrix, w), pull = torch.func.vjp(couplings, xyz, alpha, eta)
    square = torch.bmm(matrix, matrix)
    centers = _cycles(matrix, square, group, local, slots)
    energy = w.new_zeros(slots.shape[0]).index_add(0, group, centers * w)
    omega = w.new_zeros(slots.shape).index_put((group, local), w)
    diag = omega.repeat_interleave(3, dim=1)
    weighted = torch.bmm(matrix * diag[:, None, :], matrix)
    grad = square * (diag[:, :, None] + diag[:, None, :]) + weighted
    factor = scale * 0.25
    return (energy.double() * factor, *pull((grad * factor, centers * factor)))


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
        """Return hartree per structure from unique undirected FF5 pairs.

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
    """Damp ATM with the live FF4/FF5 Becke–Johnson pair radius.

    The kernel's beta (inverse bohr) is the free-carbon reference.
    Use AtomicATM for GPU training or SparseATM for CPU inference.
    ``learn_beta`` fits a shared reference within ±25% of the initial
    exponent, leaving the long-range C9 and the pair term unchanged.
    The model supplies its current site parameters on every call.
    """

    def __init__(self, kernel: AtomicATM | None = None, *, learn_beta: bool = False):
        super().__init__()
        self.kernel = AtomicATM(beta=1.2) if kernel is None else kernel
        self.register_parameter(
            "raw_beta", nn.Parameter(torch.zeros(())) if learn_beta else None
        )

    def reference_beta(self) -> Tensor | float:
        """Current free-carbon exponent in inverse bohr."""
        if self.raw_beta is None:
            return self.kernel.beta
        return self.kernel.beta * (1 + 0.25 * self.raw_beta.tanh())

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
        return self.reference_beta() * carbon / radius


class AngularDispersion(AtomicATM):
    """Linear angular surrogate; fit the weights before use in production.

    Four radial channels, each with Legendre orders 0, 1, 2. The cost is
    linear in the supplied edge count. A list of unique atomic pairs covering
    the cutoff suffices. Default zero readout makes no empirical prediction.
    """

    def __init__(self, beta: float = 1.5, cutoff: float = 10.0):
        super().__init__(beta, cutoff)
        self.weight = nn.Parameter(torch.zeros(4, 3))
        self.register_buffer("centers", torch.tensor([3.0, 4.5, 6.0, 8.0]))

    def features(self, xyz: Tensor, alpha: Tensor, eta: Tensor, batch: dict) -> Tensor:
        """Return additive coefficients with shape (structures, 4, 3)."""
        i, j = batch["ai"], batch["aj"]
        unit, r, radial = _edges(xyz, i, j, self.beta, self.cutoff)
        x, y, z = unit.unbind(1)
        # Real harmonics normalized so their addition theorem gives P_l.
        s = math.sqrt(3)
        harmonics = torch.stack(
            [
                torch.ones_like(x),
                x,
                y,
                z,
                s * x * y,
                s * y * z,
                s * x * z,
                s * (x * x - y * y) / 2,
                (3 * z * z - 1) / 2,
            ],
            dim=1,
        )
        basis = torch.exp(-0.5 * ((r[:, None] / ANG2BOHR - self.centers) / 1.5) ** 2)
        edge = radial[:, None] * basis

        # m_ij = alpha_j * radial * basis * Y. Reverse the odd order
        # for the opposite edge. Sum squared self terms separately.
        def moments(b, sign):
            u = edge * alpha[b, None]
            val = u[:, :, None] * harmonics[:, None, :]
            return torch.cat(
                (
                    val[:, :, :1],
                    sign * val[:, :, 1:4],
                    val[:, :, 4:],
                    u.square()[:, :, None],
                ),
                dim=2,
            )

        acc = xyz.new_zeros(len(xyz), 4, 10)
        acc = acc.index_add(0, i, moments(j, 1)).index_add(0, j, moments(i, -1))
        sq = acc[:, :, :9].square()
        powers = torch.stack(
            [sq[:, :, 0], sq[:, :, 1:4].sum(2), sq[:, :, 4:].sum(2)], dim=2
        )
        # Subtract only repeated neighbors (j=k), never entire molecules.
        q = (powers - acc[:, :, 9:]) * (alpha * eta / 6)[:, None, None]
        return q.new_zeros(batch["slots"].shape[0], 4, 3).index_add(
            0, batch["atom_dimer"], q
        )

    def forward(self, xyz: Tensor, alpha: Tensor, eta: Tensor, batch: dict) -> Tensor:
        """Return the fitted correction in hartree per structure."""
        return (self.features(xyz, alpha, eta, batch) * self.weight).sum((1, 2))


def oscillator_energy(
    xyz: Tensor,
    alpha: Tensor,
    eta: Tensor,
    *,
    beta: float = 1.5,
    cutoff: float | None = 10.0,
    coupling: float = 1.0,
) -> Tensor:
    """Offline one-structure CFDM shift minus all exact atomic pair shifts.

    Inputs are in atomic units except cutoff (angstrom). Eigenvalues are
    evaluated in double precision. Raises ValueError on unstable spectra.
    Coupling scales all off-diagonal blocks for perturbative checks.
    """
    _check_range(beta, cutoff)
    n = len(xyz)
    if xyz.shape != (n, 3) or alpha.shape != (n,) or eta.shape != (n,) or not n:
        raise ValueError("expected positions (N,3) and site responses (N,), N > 0")
    xyz, alpha, eta = xyz.double(), alpha.double(), eta.double()
    if not ((alpha > 0) & (eta > 0)).all():
        raise ValueError("oscillator parameters must be positive")
    i, j = torch.triu_indices(n, n, 1, device=xyz.device)
    unit, _, radial = _edges(xyz, i, j, beta, cutoff)
    w = eta * (4 / 3)
    u = coupling * radial * (alpha[i] * alpha[j]).sqrt()
    blocks = _blocks(unit, u * w[i] * w[j])
    matrix = _matrix(blocks, 1, n, torch.zeros_like(i), i, j)[0]
    spectrum = torch.linalg.eigvalsh(matrix + w.square().repeat_interleave(3).diag())
    if not (spectrum > 0).all():
        raise ValueError("unstable coupled oscillator spectrum")
    total = (spectrum.sqrt().sum() - 3 * w.sum()) / 2

    # A two-site block has two transverse channels (u) and one
    # longitudinal (-2u). Rationalize the small frequency shift twice.
    def shift(q):
        base = w[i] + w[j]
        diff = -2 * w[i] * w[j] * q.square() / (1 + (1 - q.square()).sqrt())
        return diff / ((base.square() + diff).sqrt() + base)

    return total - (shift(u) + 0.5 * shift(2 * u)).sum()

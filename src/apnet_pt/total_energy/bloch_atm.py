"""Small-cell reference for long-range ATM via Bloch dipole sums.

Ordinary pair LJPME cannot enforce closure of a triangle. Instead, average
the cubic trace over the Brillouin zone. Each Bloch matrix includes the
real-space correction, reciprocal dipoles and self subtraction *before*
cubing; this retains mixed real/reciprocal triangles.
"""

import math

import torch
from torch import Tensor, nn
from torch_pes.lib.bsplines import bspline_modulus_sq_1d, bspline_weights

from .dispersion import AtomicATM, SiteATM
from .periodic_atm import _trace_energy


def _cube(axis):
    return torch.cartesian_prod(axis, axis, axis)


def _structure(frac, h, mesh):
    """Positive-frequency particle phases, exact or via separable SPME."""
    if mesh is None:
        return torch.exp(2j * math.pi * (h @ frac.T))
    # One structure factor per basis site, not a sum of particle charges.
    # Factor the 3D FFT into three 1D transforms of the separable stencil.
    order = 8
    grid = frac * mesh
    base = grid.floor()
    (weights,) = bspline_weights(grid - base, order, deriv_order=0)
    slots = (base.long()[..., None] - torch.arange(order, device=frac.device)) % mesh
    spread = frac.new_zeros(*frac.shape, mesh).scatter_add(-1, slots, weights)
    mod = bspline_modulus_sq_1d(mesh, order, dtype=frac.dtype, device=frac.device)
    phase = torch.fft.fft(spread).conj() * mod.sqrt()
    ix, iy, iz = h.long().T
    return (phase[:, 0, ix] * phase[:, 1, iy] * phase[:, 2, iz]).T


def _real_tensor(delta, beta, split, self_mask):
    """TT6 times the bare tensor minus the Hessian kernel of erf(a r)/r."""
    r = delta.norm(dim=-1).masked_fill(self_mask, 1)
    u = delta / r[..., None]
    s = (split * r).square()
    damp = torch.special.gammainc(r.new_tensor(7.0), beta * r)
    iso = damp - torch.special.gammainc(r.new_tensor(1.5), s)
    axial = damp - torch.special.gammainc(r.new_tensor(2.5), s)
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    tensor = iso[..., None, None] * eye
    tensor = tensor - 3 * axial[..., None, None] * u[..., :, None] * u[..., None, :]
    self_term = -4 * split**3 / (3 * math.sqrt(math.pi)) * eye
    return torch.where(
        self_mask[..., None, None], self_term, tensor / r[..., None, None] ** 3
    )


def _reciprocal(q, h, inv, frac, structure, split):
    k = 2 * math.pi * ((h[None] + q[:, None]) @ inv.T)
    k2 = k.square().sum(-1)
    factor = 4 * math.pi * inv.det().abs() * torch.exp(-k2 / (4 * split**2)) / k2
    tensor = factor[..., None, None] * k[..., :, None] * k[..., None, :]
    # Apply the noninteger Bloch twist exactly; only h is interpolated.
    phase = structure[None] * torch.exp(2j * math.pi * (q @ frac.T))[:, None]
    pair = phase.conj()[..., :, None] * phase[..., None, :]
    return pair.flatten(2).transpose(1, 2) @ tensor.flatten(2).to(phase)


class BlochATM(nn.Module):
    """Unswitched periodic ATM reference (bohr, hartree), not an MD kernel.

    Parameters
    ----------
    damping : AtomicATM or SiteATM
        Must explicitly use ``cutoff=None``; replacing a trained switch
        changes the Hamiltonian. Site kwargs are the same as for PeriodicATM.
    split : float
        Ewald inverse length in inverse bohr.
    bz : int
        Positive even number of midpoint samples per reciprocal axis. Avoids
        sampling the dipolar singularity at Gamma.
    real_shell, reciprocal_shell : int
        Integer cube half-widths for real images and reciprocal harmonics.
        Converge both shells, the BZ average and the optional mesh separately.
    mesh : int or None
        None for direct Ewald; otherwise points per axis for order-eight
        smooth particle mesh interpolation of the retained harmonics.
    """

    def __init__(
        self,
        damping: AtomicATM | SiteATM,
        *,
        split: float = 0.2,
        bz: int = 4,
        real_shell: int = 3,
        reciprocal_shell: int = 5,
        mesh: int | None = None,
    ):
        super().__init__()
        kernel = damping.kernel if isinstance(damping, SiteATM) else damping
        if kernel.cutoff is not None:
            raise ValueError("BlochATM is unswitched; explicitly set cutoff=None")
        if bz < 2 or bz % 2 or split <= 0 or not math.isfinite(split):
            raise ValueError("need an even positive bz and finite positive split")
        if min(real_shell, reciprocal_shell) < 1:
            raise ValueError("positive real and reciprocal shells required")
        if mesh is not None and mesh < max(8, 2 * reciprocal_shell + 1):
            raise ValueError("mesh must resolve stencil and reciprocal shell")
        self.damping, self.split, self.bz = damping, split, bz
        self.real_shell, self.reciprocal_shell, self.mesh = (
            real_shell,
            reciprocal_shell,
            mesh,
        )

    def forward(
        self, xyz: Tensor, cell: Tensor, alpha: Tensor, eta: Tensor, **site: Tensor
    ) -> Tensor:
        """Return the full long-range estimate, not a correction to add to ATM."""
        n = len(xyz)
        inv = cell.inverse()
        frac = (xyz @ inv).remainder(1)
        opts = dict(dtype=xyz.dtype, device=xyz.device)
        images = _cube(torch.arange(-self.real_shell, self.real_shell + 1, **opts))
        h = _cube(
            torch.arange(-self.reciprocal_shell, self.reciprocal_shell + 1, **opts)
        )
        q = _cube((torch.arange(self.bz, **opts) + 0.5) / self.bz - 0.5)
        idx = torch.arange(n, device=xyz.device)
        i, j = torch.cartesian_prod(idx, idx).T
        if isinstance(self.damping, SiteATM):
            batch = {"ai": i, "aj": j, "z": site.pop("z")}
            beta = self.damping._edge_beta(alpha, eta, batch, **site)
        elif site:
            raise ValueError("site parameters require SiteATM")
        else:
            beta = self.damping.beta
        delta = (frac[j] - frac[i] + images[:, None]) @ cell
        self_mask = (images == 0).all(1)[:, None] & (i == j)
        tensor = _real_tensor(delta, beta, self.split, self_mask)
        w = eta * (4 / 3)
        aw = (alpha * w).sqrt()
        weight = aw[i] * aw[j] / (w[i] + w[j])
        structure = _structure(frac, h, self.mesh)
        energy = xyz.new_zeros(())
        for points in q.split(16):
            phase = torch.exp(-2j * math.pi * (points @ images.T))
            real = (phase @ tensor.flatten(1).to(phase)).view(len(points), n * n, 9)
            recip = _reciprocal(points, h, inv, frac, structure, self.split)
            blocks = ((real + recip) * weight[None, :, None]).view(-1, n, n, 3, 3)
            matrix = blocks.transpose(2, 3).reshape(-1, 3 * n, 3 * n)
            energy = energy + len(points) * _trace_energy(matrix, w)
        return energy / len(q)

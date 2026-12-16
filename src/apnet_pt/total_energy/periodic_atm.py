"""Image-closed periodic ATM, independent of pair dispersion and charge PME."""

import math
from collections.abc import Callable
from typing import Literal

import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch_pes.calculators.neighbor_list import NeighborList

from ..ff1.model import H2KCAL
from ..ff1.trunk import ANG2BOHR
from .dispersion import AtomicATM, SiteATM, _blocks, _edge_vectors
from .sparse_atm import _load_kernel


class _ClosedTriangles(torch.autograd.Function):
    @staticmethod
    def forward(ctx, keys, edges, omega, derivatives):
        e, de, dw = torch.ops.qcmlforge.periodic_atm(
            keys, edges.double().contiguous(), omega.double().contiguous(), derivatives
        )
        ctx.save_for_backward(de.to(edges), dw.to(omega))
        return e.to(edges)

    @staticmethod
    @once_differentiable
    def backward(ctx, cotangent):
        de, dw = ctx.saved_tensors
        return None, cotangent * de, cotangent * dw, None


def _trace_energy(matrix: Tensor, omega: Tensor) -> Tensor:
    """Brillouin-zone average of tr(W G³)/4 for Hermitian G."""
    diag = (matrix @ matrix * matrix.transpose(-1, -2)).sum(-1).real
    return (diag.mean(0) * omega.repeat_interleave(3)).sum() / 4


def _bloch_fft(keys, blocks, omega, cell, cutoff):
    # A winding h has |h_i| <= 3 R_cut ||cell^{-1}[:,i]||. A Fourier grid
    # larger than this bound projects onto zero winding without aliasing.
    n = omega.numel()
    shape = (3 * cutoff * torch.linalg.inv(cell.detach()).norm(dim=0)).long() + 1
    mesh = shape.tolist()
    i, j, sx, sy, sz = keys.unbind(1)
    linear = ((sx % shape[0]) * shape[1] + sy % shape[1]) * shape[2] + sz % shape[2]
    index = (linear * n + i) * n + j
    grid = blocks.new_zeros(math.prod(mesh) * n * n, 3, 3).index_add(0, index, blocks)
    matrix = torch.fft.fftn(grid.reshape(*mesh, n, n, 3, 3), dim=(0, 1, 2))
    matrix = matrix.transpose(-3, -2).reshape(-1, 3 * n, 3 * n)
    return _trace_energy(matrix + matrix.mH, omega)


class PeriodicATM(nn.Module):
    """ATM energy per periodic cell (hartree); positions and row cell in bohr.

    Parameters
    ----------
    damping : AtomicATM or SiteATM
        Uses the same TT6 exponent and finite switched cutoff as the model.
    skin : float
        Extra neighbor distance in angstrom. Only topology is cached.
    method : {"sparse", "fft"}
        Sparse CPU inference with analytic first derivatives, or an independent
        dense Bloch FFT reference for small systems and higher derivatives.
        Both sum the same finite-range triangles, not an infinite-range tail.

    Notes
    -----
    Use one instance per trajectory. Do not add this to an existing ATM term.
    """

    def __init__(
        self,
        damping: AtomicATM | SiteATM,
        *,
        skin: float = 1.0,
        method: Literal["sparse", "fft"] = "sparse",
    ):
        super().__init__()
        self.damping = damping
        kernel = damping.kernel if isinstance(damping, SiteATM) else damping
        if kernel.cutoff is None or not math.isfinite(skin) or skin < 0:
            raise ValueError("periodic ATM needs a finite cutoff and nonnegative skin")
        if method not in ("sparse", "fft"):
            raise ValueError("expected sparse or fft")
        self.method = method
        self.skin = skin
        self.neighbors = NeighborList(kernel.cutoff * ANG2BOHR, skin * ANG2BOHR)
        self._layout = None
        if method == "sparse":
            _load_kernel()

    def _keys(self, xyz, cell, cutoff):
        layout = (xyz.shape, xyz.dtype, xyz.device, cutoff)
        if layout != self._layout:
            self.neighbors = NeighborList(cutoff * ANG2BOHR, self.skin * ANG2BOHR)
            self._layout = layout
        before = self.neighbors.n_rebuilds
        _, pairs = self.neighbors.update(xyz, cell)
        if self.neighbors.n_rebuilds != before:
            # Order infinite sites by (basis, image). Self-image edges already
            # have a lexicographically positive shift. Each triangle orbit then
            # has a unique smallest vertex translated into the central cell.
            m = pairs.n_valid
            i, j = pairs.ai[:m], pairs.aj[:m]
            s = pairs.shift[:m].long()
            s = torch.where((i > j)[:, None], -s, s)
            self._topology = torch.column_stack([i.minimum(j), i.maximum(j), s])
        return self._topology

    def forward(
        self, xyz: Tensor, cell: Tensor, alpha: Tensor, eta: Tensor, **site: Tensor
    ) -> Tensor:
        """For SiteATM pass z, r42, alpha_free, a1 and a2 from the live model."""
        if xyz.ndim != 2 or not len(xyz) or xyz.shape[1] != 3 or cell.shape != (3, 3):
            raise ValueError("expected nonempty (N,3) positions and a (3,3) cell")
        if alpha.shape != (len(xyz),) or eta.shape != alpha.shape:
            raise ValueError("expected one polarizability and dispersion eta per site")
        if self.method == "sparse" and not xyz.is_cpu:
            raise ValueError("sparse periodic ATM requires CPU tensors")
        adaptive = isinstance(self.damping, SiteATM)
        kernel = self.damping.kernel if adaptive else self.damping
        keys = self._keys(xyz, cell, kernel.cutoff)
        i, j = keys[:, 0], keys[:, 1]
        beta = kernel.beta
        if adaptive:
            batch = {"ai": i, "aj": j, "z": site.pop("z")}
            beta = self.damping._edge_beta(alpha, eta, batch, **site)
        elif site:
            raise ValueError("site parameters require SiteATM")
        delta = xyz[j] - xyz[i] + keys[:, 2:].to(cell) @ cell
        unit, r, radial = _edge_vectors(delta, beta, kernel.cutoff)
        w = eta * (4 / 3)
        aw = (alpha * w).sqrt()
        g = radial * aw[i] * aw[j] / (w[i] + w[j])
        if self.method == "fft":
            return _bloch_fft(keys, _blocks(unit, g), w, cell, self.neighbors.r_cut)
        r2 = r.square()
        edges = torch.stack([r2, g / r2], dim=1)
        return _ClosedTriangles.apply(keys, edges, w, torch.is_grad_enabled())


class OpenMMATM(nn.Module):
    """Periodic ATM-only OpenMM adapter; no pair or electrostatic terms.

    ``sites(xyz_bohr, cell_bohr)`` returns ``(alpha, eta, site_kwargs)``.
    Compute geometry-dependent sites inside this callable, without detaching,
    so that forces include their response. Supply an empty dict for AtomicATM.
    """

    pbc = True

    def __init__(
        self,
        atm: PeriodicATM,
        sites: Callable[[Tensor, Tensor], tuple[Tensor, Tensor, dict[str, Tensor]]],
    ):
        super().__init__()
        self.atm, self.sites = atm, sites
        self.register_buffer("_device", torch.empty(0), persistent=False)

    @torch.enable_grad()
    def energy_forces(self, pos_nm: Tensor, cell_nm: Tensor) -> tuple[Tensor, Tensor]:
        """Return energy in kJ/mol and forces in kJ/mol/nm."""
        pos = pos_nm.detach().requires_grad_()
        xyz, cell = pos * (10 * ANG2BOHR), cell_nm * (10 * ANG2BOHR)
        alpha, eta, site = self.sites(xyz, cell)
        e = self.atm(xyz, cell, alpha, eta, **site) * (4.184 * H2KCAL)
        return e.detach(), -torch.autograd.grad(e, pos)[0]

    def as_force(self, force_group: int = 0):
        """Build an OpenMM >=8.5 PythonForce in a separate force group."""
        from ..ff2.pme import openmm_python_force

        return openmm_python_force(self, force_group, "FF5_periodic_ATM")

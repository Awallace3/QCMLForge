"""Point charges around a dimer, given like psi4's ``external_potentials``.

A potential is a dict from ``"A"`` and/or ``"B"``, the monomer that the charges
belong to, to rows ``[q, x, y, z]`` or ``[q, [x, y, z]]`` with positions in bohr.
In QM/MM the MM atoms of the protein are ``"B"`` when the ligand is monomer A.

As in psi4's F-SAPT, charges interact with everything on the other side, and the
interaction between the charges of A and those of B counts as electrostatics.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from . import constants

if TYPE_CHECKING:
    from torch_geometric.data import Data

MODES = ("field", "atoms")


@dataclass(frozen=True)
class ExternalCharges:
    """Charges of one side: `q` (n,), `R` (n, 3) in angstrom, `Z` (n,).

    ``Z`` is 0 for a charge that is no atom, or whose element is unknown.
    """

    q: np.ndarray
    R: np.ndarray
    Z: np.ndarray

    def __len__(self) -> int:
        return len(self.q)

    def select(self, mask: np.ndarray) -> "ExternalCharges":
        return replace(self, q=self.q[mask], R=self.R[mask], Z=self.Z[mask])


NO_CHARGES = ExternalCharges(np.zeros(0), np.zeros((0, 3)), np.zeros(0, dtype=int))


def parse_external_potential(
    potential: Mapping[str, Sequence] | None,
    atomic_numbers: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, ExternalCharges]:
    """Read a psi4-style potential into the charges of side A and side B."""
    potential = potential or {}
    if not isinstance(potential, Mapping) or set(potential) - {"A", "B"}:
        raise ValueError(
            "an external potential must be a dict with the keys 'A' and 'B', the "
            "monomer that the charges belong to; charges of neither ('C' in psi4) "
            "act only through polarization, which this model does not have"
        )
    atomic_numbers = atomic_numbers or {}
    if set(atomic_numbers) - set(potential):
        raise ValueError("atomic numbers given for a side without charges")
    sides = dict.fromkeys("AB", NO_CHARGES)
    for side, rows in potential.items():
        table = np.array([[q, *np.ravel(xyz)] for q, *xyz in rows], dtype=float)
        if table.size == 0:
            continue
        if table.shape[1] != 4 or not np.isfinite(table).all():
            raise ValueError("each charge must be four finite numbers: q, x, y, z")
        Z = np.asarray(atomic_numbers.get(side, np.zeros(len(table))), dtype=int)
        if Z.shape != (len(table),):
            raise ValueError(
                f"side {side} has {len(table)} charges but {Z.size} atomic numbers"
            )
        unknown = set(Z.tolist()) - {0} - set(constants.z_to_elem)
        if unknown:
            raise ValueError(
                f"atomic numbers {sorted(unknown)} are not supported by the model; "
                "use 0 to keep these charges as point charges"
            )
        sides[side] = ExternalCharges(
            q=table[:, 0], R=table[:, 1:] * constants.au2ang, Z=Z
        )
    return sides


def split_atoms(
    sides: dict[str, ExternalCharges], mode: str, has_atomic_numbers: bool
) -> tuple[dict[str, ExternalCharges], dict[str, ExternalCharges]]:
    """The charges to add to the graph as atoms, and those left as point charges."""
    if mode not in MODES:
        raise ValueError(f"external_mode must be one of {MODES}, not {mode!r}")
    if mode == "field":
        return dict.fromkeys("AB", NO_CHARGES), sides
    if any(map(len, sides.values())) and not has_atomic_numbers:
        raise ValueError(
            "external_mode='atoms' needs external_atomic_numbers, because a list of "
            "charges does not say which elements they are. Use 0 for charges that "
            "are no atoms, such as those moved off a cut bond"
        )
    return (
        {side: charges.select(charges.Z > 0) for side, charges in sides.items()},
        {side: charges.select(charges.Z == 0) for side, charges in sides.items()},
    )


def prepare_external_potentials(
    n_dimers: int,
    potentials: Sequence[Mapping[str, Sequence] | None],
    mode: str = "field",
    atomic_numbers: Sequence[Mapping[str, Sequence[int]] | None] | None = None,
) -> list[tuple[dict[str, ExternalCharges], dict[str, ExternalCharges]]]:
    """Parse one potential per dimer into graph atoms and residual points."""
    if atomic_numbers is None:
        atomic_numbers = [None] * n_dimers
    if len(potentials) != n_dimers or len(atomic_numbers) != n_dimers:
        raise ValueError("give one external potential (or None) per molecule")
    return [
        split_atoms(parse_external_potential(rows, numbers), mode, bool(numbers))
        for rows, numbers in zip(potentials, atomic_numbers)
    ]


def add_external_atoms(q, mu, quad, atom_index, external_index, external_charge):
    """Multipoles of all atoms in the graph, in its order.

    External atoms keep the charge they were given and have no dipole or
    quadrupole; the others keep what the atomic model predicts for the isolated
    QM monomer.
    """
    n = atom_index.numel() + external_index.numel()
    q, mu, quad = (
        x.new_zeros((n, *x.shape[1:])).index_copy(0, atom_index, x)
        for x in (q, mu, quad)
    )
    q = q.index_copy(0, external_index, external_charge.to(q.dtype).reshape(-1, 1))
    return q, mu, quad


def point_charge_energy(
    R: torch.Tensor,
    q: torch.Tensor,
    points: ExternalCharges,
    *,
    mu: torch.Tensor | None = None,
    quad: torch.Tensor | None = None,
    quadrupole_scale: float = 1.0,
) -> torch.Tensor:
    """Interaction of one set of sites with external point charges.

    Parameters
    ----------
    R, q
        Site coordinates in angstrom (N, 3) and charges in e (N,) or (N, 1).
    points
        One side of the output of ``parse_external_potential``.
    mu, quad
        Optional dipoles (N, 3) and quadrupoles (N, 3, 3) in atomic units.
    quadrupole_scale
        Multiplier for the model's quadrupoles before contracting with the
        potential Hessian divided by three.

    Returns
    -------
    torch.Tensor
        Scalar kcal/mol on the input device. Sum in float64 because the
        contributions from thousands of charges can largely cancel.
    """
    if R.ndim != 2 or R.shape[1] != 3:
        raise ValueError("site positions must have shape (N, 3)")
    n = R.shape[0]
    if q.shape not in ((n,), (n, 1)):
        raise ValueError("give one charge per site, shape (N,) or (N, 1)")
    if mu is not None and mu.shape != (n, 3):
        raise ValueError("site dipoles must have shape (N, 3)")
    if quad is not None and quad.shape != (n, 3, 3):
        raise ValueError("site quadrupoles must have shape (N, 3, 3)")
    xyz = torch.as_tensor(points.R, device=R.device, dtype=torch.float64)
    charges = torch.as_tensor(points.q, device=R.device, dtype=torch.float64)
    # Evaluate the sites' potential at each point. Only one end of each
    # interaction has higher moments, so no dipole-dipole or higher terms enter.
    dr = (xyz[None, :, :] - R.double()[:, None, :]) / constants.au2ang
    inv_r = torch.linalg.vector_norm(dr, dim=-1).reciprocal()
    potential = q.double().reshape(-1, 1) * inv_r
    if mu is not None:
        potential = potential + (mu.double()[:, None, :] * dr).sum(-1) * inv_r**3
    if quad is not None:
        scaled = quad.double() * quadrupole_scale
        radial = (torch.bmm(dr, scaled) * dr).sum(-1)
        trace = scaled.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)
        potential = potential + radial * inv_r**5 - trace * inv_r**3 / 3
    return 627.509 * (potential * charges).sum()


# Charge, dipole, quadrupole and position tensors in the same atom order.
SiteTensors = tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]


def field_energy(
    sites: Mapping[str, SiteTensors],
    charges: Mapping[str, ExternalCharges],
    *,
    quadrupole_scale: float = 1.0,
) -> torch.Tensor:
    """Return the field correction for one dimer in kcal/mol.

    Both mappings have keys A and B. Each site tuple is ``(q, mu, quad, R)``
    in the units of ``point_charge_energy``. Pass ``None`` for unavailable
    dipoles or quadrupoles. Only cross-monomer pairs count.
    """
    energy = sites["A"][0].new_zeros((), dtype=torch.float64)
    for side, other in (("A", "B"), ("B", "A")):
        if len(charges[other]):
            q, mu, quad, R = sites[side]
            energy = energy + point_charge_energy(
                R,
                q,
                charges[other],
                mu=mu,
                quad=quad,
                quadrupole_scale=quadrupole_scale,
            )
    if len(charges["A"]) and len(charges["B"]):
        a = charges["A"]
        energy = energy + point_charge_energy(
            torch.as_tensor(a.R, device=energy.device),
            torch.as_tensor(a.q, device=energy.device),
            charges["B"],
        )
    return energy


def field_energies(
    sites: Mapping[str, SiteTensors],
    indices: Mapping[str, torch.Tensor],
    charges: Sequence[Mapping[str, ExternalCharges]],
    *,
    quadrupole_scale: float = 1.0,
) -> torch.Tensor:
    """Return one field correction per dimer, in kcal/mol.

    ``sites`` concatenates the tensors of ``field_energy`` along the atom axis.
    ``indices[side]`` maps atoms to zero-based dimer indices in ``charges``.
    Include any external atoms in the site tensors and only the remaining
    point charges in ``charges``, so each interaction is counted once.
    """
    energies = sites["A"][0].new_zeros(len(charges), dtype=torch.float64)
    for n, points in enumerate(charges):
        if any(map(len, points.values())):
            dimer = {}
            for side in "AB":
                mask = indices[side] == n
                dimer[side] = tuple(
                    x[mask] if x is not None else None for x in sites[side]
                )
            energies[n] = field_energy(
                dimer, points, quadrupole_scale=quadrupole_scale
            )
    return energies


@torch.inference_mode()
def predict_fused_with_field(
    model: torch.nn.Module,
    batch: "Data",
    points: Sequence[Mapping[str, ExternalCharges]],
    *,
    quadrupole_scale: float = 1.0,
) -> np.ndarray:
    """Predict dimer components and add the field to electrostatics only.

    Fused models return energies and site tensors from the same forward pass
    when asked for multipoles. The batch maps atoms to dimers via indA/indB.
    """
    energies, sites = model(batch, return_multipoles=True)
    correction = field_energies(
        sites,
        {"A": batch.indA, "B": batch.indB},
        points,
        quadrupole_scale=quadrupole_scale,
    )
    result = energies.to(dtype=torch.float64, copy=True)
    result[:, 0] += correction
    return result.cpu().numpy()

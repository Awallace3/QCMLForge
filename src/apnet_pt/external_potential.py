"""Point charges around a dimer, given like psi4's ``external_potentials``.

A potential is a dict from ``"A"`` and/or ``"B"``, the monomer that the charges
belong to, to rows ``[q, x, y, z]`` or ``[q, [x, y, z]]`` with positions in bohr.
In QM/MM the MM atoms of the protein are ``"B"`` when the ligand is monomer A.

As in psi4's F-SAPT, charges interact with everything on the other side, and the
interaction between the charges of A and those of B counts as electrostatics.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch

from . import constants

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
    sides: dict[str, ExternalCharges], mode: str
) -> tuple[dict[str, ExternalCharges], dict[str, ExternalCharges]]:
    """The charges to add to the graph as atoms, and those left as point charges."""
    if mode not in MODES:
        raise ValueError(f"external_mode must be one of {MODES}, not {mode!r}")
    if mode == "field":
        return dict.fromkeys("AB", NO_CHARGES), sides
    if any(map(len, sides.values())) and not any(s.Z.any() for s in sides.values()):
        raise ValueError(
            "external_mode='atoms' needs external_atomic_numbers, because a list of "
            "charges does not say which elements they are. Use 0 for charges that "
            "are no atoms, such as those moved off a cut bond"
        )
    return (
        {side: charges.select(charges.Z > 0) for side, charges in sides.items()},
        {side: charges.select(charges.Z == 0) for side, charges in sides.items()},
    )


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


def _pair_energy(mtp_elst: Callable, a, b) -> torch.Tensor:
    """Electrostatic energy between two sets of ``(q, mu, quad, R)`` sites."""
    n_a, n_b = len(a[0]), len(b[0])
    device = a[0].device
    source = torch.arange(n_a, device=device).repeat_interleave(n_b)
    target = torch.arange(n_b, device=device).repeat(n_a)
    dR = b[3][target] - a[3][source]
    return mtp_elst(*a[:3], *b[:3], source, target, dR.norm(dim=-1), dR).sum()


def field_energy(
    mtp_elst: Callable,
    sites: dict[str, tuple[torch.Tensor, ...]],
    charges: dict[str, ExternalCharges],
) -> float:
    """Electrostatics (kcal/mol) that point charges add to one dimer.

    `sites` holds ``(q, mu, quad, R)`` of the atoms of A and B, and `mtp_elst` is
    the model's own multipole energy. Sums run in float64, because thousands of
    charges largely cancel.
    """
    points = {}
    for side, given in charges.items():
        sites[side] = tuple(x.double() for x in sites[side])
        like = sites[side][0]
        n = len(given)
        points[side] = (
            like.new_tensor(given.q).reshape(n, 1),
            like.new_zeros((n, 3)),
            like.new_zeros((n, 3, 3)),
            like.new_tensor(given.R).reshape(n, 3),
        )
    energy = 0.0
    if len(charges["B"]):
        energy += _pair_energy(mtp_elst, sites["A"], points["B"]).item()
    if len(charges["A"]):
        energy += _pair_energy(mtp_elst, points["A"], sites["B"]).item()
    if len(charges["A"]) and len(charges["B"]):
        energy += _pair_energy(mtp_elst, points["A"], points["B"]).item()
    return energy

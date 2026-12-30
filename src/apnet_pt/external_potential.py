"""Point charges around a dimer, given like psi4's ``external_potentials``.

A potential is a dict from ``"A"`` and/or ``"B"``, the monomer that the charges
belong to, to rows ``[q, x, y, z]`` or ``[q, [x, y, z]]`` with positions in bohr.
In QM/MM the MM atoms of the protein are ``"B"`` when the ligand is monomer A.

As in psi4's F-SAPT, charges interact with everything on the other side, and the
interaction between the charges of A and those of B counts as electrostatics.
"""

from collections.abc import Callable, Collection, Mapping, Sequence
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
    sides: dict[str, ExternalCharges], mode: str, numbered: Collection[str]
) -> tuple[dict[str, ExternalCharges], dict[str, ExternalCharges]]:
    """The charges to add to the graph as atoms, and those left as point charges.

    ``numbered`` has the sides that came with atomic numbers. In "atoms" mode
    every side with charges needs them.
    """
    if mode not in MODES:
        raise ValueError(f"external_mode must be one of {MODES}, not {mode!r}")
    if mode == "field":
        return dict.fromkeys("AB", NO_CHARGES), sides
    missing = [s for s, charges in sides.items() if len(charges) and s not in numbered]
    if missing:
        raise ValueError(
            "external_mode='atoms' needs external_atomic_numbers for the charges of "
            f"{' and '.join(missing)}, because a list of "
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
        split_atoms(parse_external_potential(rows, numbers), mode, numbers or ())
        for rows, numbers in zip(potentials, atomic_numbers)
    ]


def _isolate_external_atoms(
    graph: "Data", is_external: torch.Tensor, charge: torch.Tensor
) -> None:
    """Separate QM and external sites for atomic message passing and charge sums.

    Keep the full pair graph intact. Its atomic submodel can then predict
    parameters for the external sites without changing QM multipoles.
    """
    src, dst = graph.edge_index
    graph.edge_index = graph.edge_index[:, is_external[src] == is_external[dst]]

    # Each dimer contributes its QM group followed by any external group.
    groups = 2 * graph.molecule_ind + is_external.long()
    active, graph.molecule_ind, graph.natom_per_mol = torch.unique_consecutive(
        groups, return_inverse=True, return_counts=True
    )
    totals = charge.new_zeros(2 * graph.total_charge.numel())
    totals[::2] = graph.total_charge.reshape(-1)
    totals.index_add_(0, groups[is_external], charge)
    graph.total_charge = totals[active]


def collate_with_external_atoms(
    data: Sequence["Data"],
    external_atoms: Sequence[Mapping[str, ExternalCharges]],
    r_cut: float,
    r_cut_im: float,
    collate: Callable[[Sequence["Data"]], "Data"],
    *,
    predict_external_parameters: bool = False,
    points: Sequence[Mapping[str, ExternalCharges]] | None = None,
) -> "Data":
    """Append external atoms to each fused pair graph before batching.

    Pass the model's usual inference collator. By default the atomic model
    sees only QM sites. Enable predicted external parameters for models that
    also need atomic features such as damping widths on the added sites.

    Models with induced dipoles can pass the remaining ``points`` of each dimer.
    The batch then has their field at every atom of the other monomer as
    ``external_field_A`` and ``external_field_B``.
    """
    from .pt_datasets.ap2_fused_ds import dimer_fused_data

    if len(data) != len(external_atoms):
        raise ValueError("give one set of external atoms per dimer")
    if not any(len(sites[side]) for sites in external_atoms for side in "AB"):
        return _add_external_field(collate(data), data, points)
    extended = [
        dimer_fused_data(
            RA=np.concatenate([dimer.RA.numpy(), atoms["A"].R]),
            ZA=np.concatenate([dimer.ZA.numpy(), atoms["A"].Z]),
            TQA=dimer.total_charge_A,
            RB=np.concatenate([dimer.RB.numpy(), atoms["B"].R]),
            ZB=np.concatenate([dimer.ZB.numpy(), atoms["B"].Z]),
            TQB=dimer.total_charge_B,
            dimer_ind=n,
            r_cut=r_cut,
            r_cut_im=r_cut_im,
            check_validity=False,  # a lone external atom has no edges
        )
        for n, (dimer, atoms) in enumerate(zip(data, external_atoms))
    ]
    batch = collate(extended)
    if not predict_external_parameters:
        qm = collate(data)
        batch.batch_atomic_A = qm.batch_atomic_A
        batch.batch_atomic_B = qm.batch_atomic_B
    for side in "AB":
        # The collator keeps each monomer's QM sites followed by its MM sites.
        key = f"Z{side}"
        mask = torch.cat([
            torch.arange(len(full[key])) >= len(original[key])
            for original, full in zip(data, extended)
        ])
        charges = torch.as_tensor(
            np.concatenate([atoms[side].q for atoms in external_atoms]),
            dtype=torch.float32,
        )
        batch[f"external_index_{side}"] = torch.where(mask)[0]
        batch[f"external_charge_{side}"] = charges
        if predict_external_parameters:
            _isolate_external_atoms(batch[f"batch_atomic_{side}"], mask, charges)
        else:
            batch[f"atom_index_{side}"] = torch.where(~mask)[0]
    return _add_external_field(batch, extended, points)


def _add_external_field(
    batch: "Data",
    data: Sequence["Data"],
    points: Sequence[Mapping[str, ExternalCharges]] | None,
) -> "Data":
    """Store the field of the point charges at the atoms of the other monomer."""
    if points is None or not any(len(p[side]) for p in points for side in "AB"):
        return batch
    for side, other in ("AB", "BA"):
        batch[f"external_field_{side}"] = torch.cat(
            [
                point_charge_field(dimer[f"R{side}"], charges[other])
                for dimer, charges in zip(data, points)
            ]
        )
    return batch


def point_charge_field(R: torch.Tensor, points: ExternalCharges) -> torch.Tensor:
    """Electric field (N, 3) in atomic units at positions R (N, 3) in angstrom."""
    xyz = torch.as_tensor(points.R, device=R.device, dtype=torch.float64)
    charges = torch.as_tensor(points.q, device=R.device, dtype=torch.float64)
    dr = (R.double()[:, None, :] - xyz[None, :, :]) / constants.au2ang
    inv_r3 = torch.linalg.vector_norm(dr, dim=-1).pow(-3)
    return torch.einsum("p,ap,apx->ax", charges, inv_r3, dr).to(R.dtype)


def add_external_atoms(
    q: torch.Tensor,
    mu: torch.Tensor,
    quad: torch.Tensor,
    atom_index: torch.Tensor | None,
    external_index: torch.Tensor,
    external_charge: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine isolated QM multipoles with fixed external charges in graph order.

    Pass the QM indices for predictions covering only QM sites, or None if
    predictions already span the full graph. External sites have no permanent
    dipoles or quadrupoles.
    """
    if atom_index is None:
        mu = mu.index_fill(0, external_index, 0)
        quad = quad.index_fill(0, external_index, 0)
    else:
        n = atom_index.numel() + external_index.numel()
        q, mu, quad = (
            x.new_zeros((n, *x.shape[1:])).index_copy(0, atom_index, x)
            for x in (q, mu, quad)
        )
    fixed = external_charge.to(q.dtype).reshape(-1, *q.shape[1:])
    return q.index_copy(0, external_index, fixed), mu, quad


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

"""Collate isolated structures or dimers without passing fragments to the trunk."""

from collections.abc import Sequence

import torch
from torch import Tensor

from ..pt_datasets.cotrain import _layout

GROUPS = ("omol25|wb97m-v/def2-tzvpd", "opoly26|wb97m-v/def2-tzvpd")


def _structure(z, pos, counts, charges, groups):
    n = len(counts)
    atoms = torch.repeat_interleave(torch.arange(n, device=z.device), counts)
    # The dataset collator creates its slot tensors on the default device.
    with z.device:
        layout = _layout(atoms, counts)
    i, j = layout["pol_k"], layout["pol_l"]
    distances = (pos.detach()[i] - pos.detach()[j]).norm(dim=-1)
    if (distances == 0).any():
        raise ValueError("coincident atoms")
    return dict(
        layout,
        z=z,
        R=pos,
        charge=charges,
        group_idx=groups,
        atom_dimer=atoms,
        n=n,
        ai=i,
        aj=j,
        near=torch.nonzero(distances < 4.5, as_tuple=True)[0],
    )


def pack(
    z: Tensor | Sequence[int],
    positions: Tensor | Sequence,
    counts: Tensor | Sequence,
    charges: Tensor | Sequence,
    *,
    group: str | Sequence[str] = GROUPS[0],
    multiplicity: int = 1,
) -> dict:
    """Build a fresh batch for each geometry, on the positions' device.

    Parameters
    ----------
    z, positions
        Concatenated atomic numbers and Cartesian coordinates (N, 3) in Å.
    counts, charges
        Atom counts and integer formal charges per structure (B,) or per
        fragment (B, 2). Dimer atoms must be contiguous A0, B0, A1, B1, ...
    group
        One energy reference group or one group per structure.
    multiplicity
        Only closed-shell singlets are supported, including both fragments.
    """
    pos = torch.as_tensor(positions, dtype=torch.float64)
    dev = pos.device

    def integers(values):
        t = torch.as_tensor(values, device=dev)
        if not torch.equal(t, t.long()):
            raise ValueError("atomic numbers, counts and charges must be integers")
        return t.long()

    z, counts, charges = map(integers, (z, counts, charges))
    if z.ndim != 1 or pos.shape != (z.numel(), 3) or not pos.isfinite().all():
        raise ValueError("expected finite (N, 3) positions and (N,) atomic numbers")
    if ((z < 1) | (z > 54) | (z == 10)).any():
        raise ValueError("unsupported element: expected H–Xe excluding Ne")
    if counts.ndim not in (1, 2) or (counts.ndim == 2 and counts.shape[1] != 2):
        raise ValueError("counts must have shape (B,) or (B, 2)")
    if (
        not len(counts)
        or charges.shape != counts.shape
        or (counts <= 0).any()
        or counts.sum() != z.numel()
    ):
        raise ValueError("counts and charges must match all structures and atoms")
    ends = counts.flatten().cumsum(0)
    electrons = (
        torch.diff(z.cumsum(0)[ends - 1], prepend=z.new_zeros(1)) - charges.flatten()
    )
    if multiplicity != 1 or (electrons < 0).any() or (electrons % 2).any():
        raise ValueError("only singlet structures and singlet fragments are supported")
    groups = [group] * len(counts) if isinstance(group, str) else group
    if len(groups) != len(counts) or any(g not in GROUPS for g in groups):
        raise ValueError(f"expected one group per structure from {GROUPS}")
    g = torch.tensor([GROUPS.index(name) for name in groups], device=dev)
    if counts.ndim == 1:
        return _structure(z, pos, counts, charges, g)
    batch = _structure(z, pos, counts.sum(1), charges.sum(1), g)
    frag = torch.arange(counts.numel(), device=dev).repeat_interleave(counts.flatten())
    batch["is_b"] = frag.remainder(2).bool()
    with dev:
        batch["monomers"] = dict(_layout(frag, counts.flatten()), atom_dimer=frag)
    batch["counts"], batch["charges"] = counts, charges
    return batch


def fragment(batch: dict, side: int) -> dict:
    """Rebuild isolated A or B, retaining its own charge and coordinate graph."""
    mask = batch["is_b"] == side
    return _structure(
        batch["z"][mask],
        batch["R"][mask],
        batch["counts"][:, side],
        batch["charges"][:, side],
        batch["group_idx"],
    )

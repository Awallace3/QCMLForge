"""Fixed-site three-body diagnostic from the direct SAPT projection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import Tensor

from ._layout import pack

if TYPE_CHECKING:
    from . import FF6DH

__all__ = ["FixedSite3B", "fixed_site_3b"]


class FixedSite3B(NamedTuple):
    """Three-body components, each (B,) float64 in kcal/mol."""

    induction: Tensor
    dispersion: Tensor
    total: Tensor


def _pairs_of(counts: Tensor) -> tuple[Tensor, Tensor]:
    """Fragments of AB, AC and BC for each trimer, and the atoms they gather."""
    pairs = torch.tensor([[0, 1], [0, 2], [1, 2]], device=counts.device)
    first = 3 * torch.arange(len(counts), device=counts.device)
    fragments = (first[:, None, None] + pairs).flatten()
    size = counts.flatten()
    start = size.cumsum(0) - size
    n = size[fragments]
    shift = start[fragments] - (n.cumsum(0) - n)
    atoms = torch.arange(int(n.sum()), device=n.device) + shift.repeat_interleave(n)
    return fragments, atoms


def fixed_site_3b(
    model: FF6DH,
    z: Tensor | Sequence[int],
    positions: Tensor | Sequence,
    counts: Tensor | Sequence,
    charges: Tensor | Sequence,
) -> FixedSite3B:
    """Three-body induction and dispersion response of explicit trimers.

    Induction predicts sites once on ABC, then combines polarization energies
    of its subsets with those sites frozen: U(ABC) − ΣU(pairs) + ΣU(monomers).
    Dispersion is the change in the A–B, A–C and B–C pair energies, learned
    residual included, between ABC and each isolated dimer.

    Parameters
    ----------
    model
        FF6DH model, in either training or evaluation mode.
    z, positions
        Concatenated atomic numbers and Cartesian coordinates (N, 3) in Å,
        with contiguous fragments A0, B0, C0, A1, B1, C1, ...
    counts, charges
        Atom counts and integer formal charges per fragment (B, 3).

    Notes
    -----
    A diagnostic, distinct from the seven-subset difference of total energies.
    It never evaluates ATM, which those totals already include. Do not add
    this result to them, or native ATM to this result.
    """
    pos = torch.as_tensor(positions, dtype=torch.float64)
    z, counts, charges = (
        torch.as_tensor(v, device=pos.device) for v in (z, counts, charges)
    )
    if counts.ndim != 2 or counts.shape[1] != 3 or charges.shape != counts.shape:
        raise ValueError("counts and charges must have shape (B, 3)")
    # Packing the fragments first checks integers, elements and singlets.
    monomers = pack(z, pos, counts.flatten(), charges.flatten())
    z, counts, charges = z.long(), counts.long(), charges.long()
    trimers = pack(z, pos, counts.sum(1), charges.sum(1))
    fragments, atoms = _pairs_of(counts)
    dimers = pack(
        z[atoms],
        pos[atoms],
        counts.flatten()[fragments].reshape(-1, 2),
        charges.flatten()[fragments].reshape(-1, 2),
    )

    te, head = model.te, model._sapt_head
    n, size = len(z), len(counts)
    i, j = trimers["ai"], trimers["aj"]
    trimer_sites = te._sites(trimers, head)
    at, xyz, fields = trimer_sites[3], trimer_sites[4], trimer_sites[7]
    at = {k: at[k] for k in ("sqrt_alpha", "beta_pol")}

    def polarization(batch: dict, index: Tensor) -> Tensor:
        """Sum subset energies per trimer, reusing its sites and pair fields."""
        k, l = batch["ai"], batch["aj"]
        # Trimer pairs are sorted by (i, j), so the flattened key is too.
        pair = torch.searchsorted(i * n + j, index[k] * n + index[l])
        energy = te._polarize(
            batch,
            xyz[index],
            {name: v[index] for name, v in at.items()},
            fields[pair],
            k,
            l,
            pos.requires_grad,
        )
        return energy.double().reshape(size, -1).sum(1)

    def dispersion(batch: dict, sites: tuple, cross: Tensor) -> Tensor:
        """Sum interfragment dispersion and its learned residual per trimer."""
        _, h, q, at, _, terms, _, _ = sites
        k, l, near = batch["ai"], batch["aj"], batch["near"]
        corr = te.pair_residual(batch["R"], h, q, at["mu"], at["th"], k[near], l[near])
        pair = terms[:, 3].double().index_add(0, near, corr[:, 3].double())
        out = pair.new_zeros(batch["n"]).index_add(0, batch["pol_dimer"], pair * cross)
        return out.reshape(size, -1).sum(1)

    every = torch.arange(n, device=pos.device)
    induction = (
        polarization(trimers, every)
        - polarization(dimers, atoms)
        + polarization(monomers, every)
    )
    label, is_b = monomers["atom_dimer"], dimers["is_b"]
    response = dispersion(trimers, trimer_sites, label[i] != label[j]) - dispersion(
        dimers, te._sites(dimers, head), is_b[dimers["ai"]] != is_b[dimers["aj"]]
    )
    return FixedSite3B(induction, response, induction + response)

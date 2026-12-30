"""Construct the monomer, pair and dense polarization layouts outside forward."""

from collections.abc import Sequence

import numpy as np
import qcelemental as qcel
import torch
from torch import Tensor

ELEMENTS = (1, 3, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17, 19, 20, 35)


def _geometry(mol: qcel.models.Molecule):
    if len(mol.fragments) != 2:
        raise ValueError("AP3(FF-3) needs exactly two fragments")
    z = np.asarray(mol.atomic_numbers)
    unsupported = np.setdiff1d(z, ELEMENTS)
    if unsupported.size:
        raise ValueError(f"Unsupported atomic numbers: {unsupported.tolist()}")
    if not np.all(mol.real):
        raise ValueError("Ghost atoms are not supported")
    charges = np.asarray(mol.fragment_charges)
    if not np.array_equal(charges, charges.round()):
        raise ValueError("Fragment charges must be integral")
    counts = [len(f) for f in mol.fragments]
    order = np.concatenate(mol.fragments)
    electrons = np.add.reduceat(z[order], [0, counts[0]]) - charges
    if not np.array_equal(electrons % 2 + 1, mol.fragment_multiplicities):
        raise ValueError("Only lowest-spin fragments are supported")
    xyz = np.asarray(mol.geometry)[order] * qcel.constants.bohr2angstroms
    return z[order], xyz, counts, charges


def make_batch(mols: Sequence[qcel.models.Molecule], radii: Tensor) -> dict:
    """Build directed monomer edges and unique interfragment pairs."""
    numbers, coords, counts, charges = zip(*map(_geometry, mols))
    z = torch.from_numpy(np.concatenate(numbers)).long()
    R = torch.from_numpy(np.concatenate(coords)).double()
    mon = torch.arange(2 * len(mols)).repeat_interleave(torch.tensor(counts).flatten())
    dim = mon // 2
    layout = dimer_layout(dim, len(mols))
    i, j = layout["pol_k"], layout["pol_l"]
    r = (R[i] - R[j]).norm(dim=1)
    if not torch.isfinite(r).all() or (r <= 0).any():
        raise ValueError("Expected finite, distinct atomic coordinates")
    cross = mon[i] != mon[j]
    ai, aj = i[cross], j[cross]
    within = ~cross & (r < 5.0)
    ij = torch.stack([i[within], j[within]])
    edges = torch.cat([ij, ij.flip(0)], dim=1)
    edges = edges[:, (edges[0] * len(z) + edges[1]).argsort()]
    src, dst = edges
    bonded = (R[src] - R[dst]).norm(dim=1) < 1.25 * (radii[z[src]] + radii[z[dst]])
    labels = connected_components(len(z), edges[:, bonded])
    short = (R[ai].float() - R[aj].float()).norm(dim=1) <= 6.0
    return {
        **layout,
        "R": R,
        "z": z,
        "monomer": mon,
        "monomer_charge": torch.from_numpy(np.concatenate(charges)).double(),
        "atom_dimer": dim,
        "ai": ai,
        "aj": aj,
        "pair_dimer": dim[ai],
        "edges": edges,
        "edge_same_frag": labels[src] == labels[dst],
        "short_pairs": short.nonzero().flatten(),
    }


def connected_components(n: int, edges: Tensor) -> Tensor:
    """Compact component labels for n nodes under undirected ``edges``."""
    label = torch.arange(n, device=edges.device)
    if edges.numel():
        src, dst = edges
        while True:
            new = label.clone()
            new.scatter_reduce_(0, src, label[dst], reduce="amin")
            new.scatter_reduce_(0, dst, label[src], reduce="amin")
            new = new[new]
            if torch.equal(new, label):
                break
            label = new
    return torch.unique(label, return_inverse=True)[1]


def dimer_layout(atom_dimer: Tensor, n_dimer: int) -> dict:
    """Slot table and k < l polarization pairs (one host sync for the max)."""
    dev = atom_dimer.device
    counts = torch.bincount(atom_dimer, minlength=n_dimer)
    offsets = torch.cumsum(counts, 0) - counts
    idx = torch.arange(len(atom_dimer), device=dev)
    local = idx - offsets[atom_dimer]
    m = int(counts.max()) if n_dimer else 0
    table = torch.full((n_dimer, m), -1, dtype=torch.long, device=dev)
    table[atom_dimer, local] = idx
    slots = table >= 0
    upper = torch.triu(torch.ones(m, m, dtype=torch.bool, device=dev), diagonal=1)
    grid = slots[:, :, None] & slots[:, None, :] & upper[None]
    d, lk, ll = torch.nonzero(grid, as_tuple=True)
    return {
        "pol_k": table[d, lk],
        "pol_l": table[d, ll],
        "pol_dimer": d,
        "pol_lk": lk,
        "pol_ll": ll,
        "atom_local": local,
        "slots": slots,
    }

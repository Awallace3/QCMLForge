"""PyTorch adapter: an IterableDataset over a stage and a flat-graph collate.

Neighbor lists are built here, at batch time, so the store stays free of
model-specific features.  Missing labels become NaN plus a boolean mask.
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .reference import ElementReference
from .sampler import MixtureSampler
from .store import MolStore


class StageDataset(IterableDataset):
    """Records of one stage; shards blocks across workers and DDP ranks."""

    def __init__(self, root, stage, split: str = "train",
                 rank: int | None = None, world_size: int | None = None):
        self.root, self.stage, self.split = root, stage, split
        self.rank = int(os.environ.get("RANK", 0)) if rank is None else rank
        self.world = (int(os.environ.get("WORLD_SIZE", 1))
                      if world_size is None else world_size)

    def __iter__(self):
        info = get_worker_info()
        n_workers, worker = (1, 0) if info is None else (info.num_workers, info.id)
        shard = self.rank * n_workers + worker
        sampler = MixtureSampler(MolStore(self.root), self.stage, self.split,
                                 shard=shard, num_shards=self.world * n_workers)
        return iter(sampler)


def radius_edges(pos: np.ndarray, r_cut: float) -> np.ndarray:
    """Directed (2, E) pairs i != j with |r_i - r_j| < r_cut (one molecule)."""
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    i, j = np.nonzero((d < r_cut) & ~np.eye(len(pos), dtype=bool))
    return np.stack([i, j])


def _stack_optional(records, key, shape_fn, dtype=np.float32):
    present = np.array([r.get(key) is not None for r in records])
    parts = [np.asarray(r[key], dtype) if r.get(key) is not None
             else np.full(shape_fn(r), np.nan, dtype) for r in records]
    return np.concatenate([p.reshape(shape_fn(r)) for p, r in zip(parts, records)]), present


def collate(records: Sequence[dict], r_cut: float | None = None,
            reference: ElementReference | None = None,
            theories: Sequence[str] | None = None) -> dict:
    """Concatenate records into one flat graph batch of tensors.

    ``reference`` subtracts per-element reference energies (per theory) so
    energies of different sources become comparable; ``theories`` fixes the
    integer id of each theory string (``theory_id``).
    """
    n = np.array([r["n_atoms"] for r in records], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(n)[:-1]])
    z = np.concatenate([r["atomic_numbers"] for r in records])
    pos = np.concatenate([r["positions"] for r in records])
    forces, has_f = _stack_optional(records, "forces", lambda r: (r["n_atoms"], 3))
    dipole, has_mu = _stack_optional(records, "dipole", lambda r: (1, 3))
    energy = np.array([np.nan if r.get("energy") is None else r["energy"]
                       for r in records], dtype=np.float64)
    if reference is not None:
        energy = energy - np.array([
            0.0 if r.get("energy") is None
            else reference.record_energy(r)
            for r in records])
    batch = {
        "z": torch.from_numpy(z), "pos": torch.from_numpy(pos),
        "batch": torch.from_numpy(np.repeat(np.arange(len(records)), n)),
        "n_atoms": torch.from_numpy(n),
        "charge": torch.tensor([r["charge"] or 0 for r in records]),
        "multiplicity": torch.tensor([r["multiplicity"] or 1 for r in records]),
        "energy": torch.from_numpy(energy),
        "has_energy": torch.from_numpy(~np.isnan(energy)),
        "forces": torch.from_numpy(forces),
        "has_forces": torch.from_numpy(np.repeat(has_f, n)),
        "dipole": torch.from_numpy(dipole), "has_dipole": torch.from_numpy(has_mu),
    }
    for key in ("hirshfeld_ratios", "c6_ratios"):
        vals, has = _stack_optional(records, key, lambda r: (r["n_atoms"],))
        batch[key] = torch.from_numpy(vals)
        batch["has_" + key] = torch.from_numpy(np.repeat(has, n))
    if theories is not None:
        batch["theory_id"] = torch.tensor([list(theories).index(r["theory"])
                                           for r in records])
    if r_cut is not None:
        edges = [radius_edges(r["positions"], r_cut) + o
                 for r, o in zip(records, offsets)]
        batch["edge_index"] = torch.from_numpy(np.concatenate(edges, axis=1))
    return batch

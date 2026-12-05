"""Group records into batches under atom, pair and structure budgets.

Memory of all-pairs models grows with the number of atom pairs, not atoms: a
150-atom structure has 11,175 pairs, thirty 20-atom structures have 5,700.  A
fixed number of structures per batch therefore either wastes small batches or
runs out of memory on large ones.  :func:`pack_records` closes a batch as soon
as the next record would exceed any budget, so every batch fits.
"""

from __future__ import annotations

from typing import Iterable, Iterator, Sequence

import numpy as np


def pair_count(n_atoms: int) -> int:
    """Pairs ``i < j`` of one structure."""
    return n_atoms * (n_atoms - 1) // 2


def pack_records(records: Iterable[dict], max_atoms: int | None = None,
                 max_pairs: int | None = None,
                 max_structures: int | None = None) -> Iterator[list[dict]]:
    """Consecutive records in batches; a record that alone exceeds a budget
    forms a batch of its own (it cannot be split)."""
    batch: list[dict] = []
    atoms = pairs = 0
    for rec in records:
        n = len(rec["atomic_numbers"])
        p = pair_count(n)
        over = batch and ((max_atoms is not None and atoms + n > max_atoms)
                          or (max_pairs is not None and pairs + p > max_pairs)
                          or (max_structures is not None
                              and len(batch) >= max_structures))
        if over:
            yield batch
            batch, atoms, pairs = [], 0, 0
        batch.append(rec)
        atoms += n
        pairs += p
    if batch:
        yield batch


def pack_records_bucketed(
    records: Sequence[dict],
    max_atoms: int | None = None,
    max_pairs: int | None = None,
    max_structures: int | None = None,
    *,
    rng: np.random.Generator | None = None,
    size_jitter: float = 0.15,
    shuffle_batches: bool = True,
) -> list[list[dict]]:
    """Length-bucketed packing that minimizes dense slot padding ``O(n * m_max^3)``
    while varying batch membership across epochs via multiplicative ``size_jitter``
    and shuffling the resulting batch order."""
    n_rec = len(records)
    if n_rec == 0:
        return []
    sizes = np.fromiter(
        (len(r["atomic_numbers"]) for r in records), dtype=np.float64, count=n_rec
    )
    if rng is not None:
        # Random tie-breaking + mild multiplicative jitter so partners vary each epoch
        if size_jitter > 0.0:
            keys = sizes * (1.0 + rng.uniform(-size_jitter, size_jitter, size=n_rec))
        else:
            keys = sizes + rng.uniform(0.0, 1e-4, size=n_rec)
        order = np.argsort(keys, kind="mergesort")
    else:
        order = np.argsort(sizes, kind="mergesort")
    chunks = list(
        pack_records(
            (records[int(i)] for i in order),
            max_atoms=max_atoms,
            max_pairs=max_pairs,
            max_structures=max_structures,
        )
    )
    if shuffle_batches and rng is not None and len(chunks) > 1:
        perm = rng.permutation(len(chunks))
        chunks = [chunks[int(i)] for i in perm]
    return chunks

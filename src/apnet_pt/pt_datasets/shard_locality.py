"""Shuffle disk-backed training data in blocks of shards.

Reading a single dimer can deserialize a whole shard. Rather than
shuffling all records globally, this sampler permutes the shards and
shuffles records within a window of ``block_shards`` per worker.
For example, 256 full shards of 16 records mix 4,096 records per
worker. Larger windows increase both mixing and cache requirements.

Batch interleaving assumes round-robin loader dispatch. Changing the
worker assignment can reduce cache reuse without changing the index
sequence. Distributed ranks divide the permuted stream by item
count, not by shard count, to handle short shards and sliced stores.
"""

from __future__ import annotations

from typing import Iterator, List, Sequence, Tuple

import numpy as np
from torch.utils.data import Sampler


def shard_ids_for_dataset(dataset, shard_size: int) -> np.ndarray:
    """Return one int64 storage shard ID per dataset position.

    Use PyG's ``indices()`` to map a selection back to its underlying
    store, then divide by the positive record count ``shard_size`` using
    integer floor division. If the mapping fails or has the wrong size,
    use consecutive positions starting at zero.
    """
    try:
        underlying = np.asarray(dataset.indices(), dtype=np.int64)
    except Exception:
        underlying = np.arange(len(dataset), dtype=np.int64)
    if underlying.size != len(dataset):
        underlying = np.arange(len(dataset), dtype=np.int64)
    return underlying // int(shard_size)


def _wrapped_ranges(lo: int, count: int, n: int) -> List[Tuple[int, int]]:
    """Split a cyclic run of ``count`` indices from ``lo`` into half-open intervals
    modulo ``n``; nonpositive sizes give an empty list.
    """
    if n <= 0 or count <= 0:
        return []
    ranges: List[Tuple[int, int]] = []
    pos = lo % n
    remaining = count
    while remaining > 0:
        take = min(remaining, n - pos)
        ranges.append((pos, pos + take))
        remaining -= take
        pos = 0
    return ranges


class ShardBlockSampler(Sampler):
    """Shuffle shard order, then shuffle records within per-worker blocks.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        The dataset the loader will read.  Only ``__len__`` and, when present,
        ``indices()`` are used.
    shard_size : int
        Dimers per shard (``datapoint_storage_n_objects``).
    batch_size : int
        The loader's per-rank batch size.  Needed because the emission order
        has to be cut on batch boundaries for the round-robin worker
        assignment to line up.
    block_shards : int, default 256
        Shards per worker per block.  This is the mixing window, in shards,
        and should not exceed the dataset's shard-cache size -- a block larger
        than the cache is re-read rather than reused.
    num_workers : int, default 0
        The loader's ``num_workers`` (0 is treated as 1).
    seed : int, default 43
        Base seed; the permutation is a function of ``(seed, epoch)``.
    num_replicas : int, optional
        DDP world size.  ``None`` means single-process.
    rank : int, optional
        DDP rank.  ``None`` means single-process.
    drop_last : bool, default False
        Drop the ragged tail instead of emitting it unblocked.

    Notes
    -----
    The nominal length is the ceiling of the dataset size divided by
    the number of ranks. Rank slices wrap if necessary, so padding can
    repeat records. With ``drop_last=True`` the unblocked worker tails
    are omitted. Nonempty distributed outputs are then padded back to
    the nominal length; a single-process iterator may emit fewer indices
    than ``len(sampler)``.
    """

    def __init__(
        self,
        dataset,
        shard_size: int,
        batch_size: int,
        block_shards: int = 256,
        num_workers: int = 0,
        seed: int = 43,
        num_replicas: int | None = None,
        rank: int | None = None,
        drop_last: bool = False,
    ) -> None:
        """Group dataset positions stably by shard and calculate the per-rank epoch
        length.
        """
        self.shard_size = max(1, int(shard_size))
        self.batch_size = max(1, int(batch_size))
        self.block_shards = max(1, int(block_shards))
        self.num_workers = max(1, int(num_workers))
        self.seed = int(seed)
        self.num_replicas = int(num_replicas) if num_replicas else 1
        self.rank = int(rank) if rank else 0
        self.drop_last = bool(drop_last)
        self.epoch = 0

        shard_ids = shard_ids_for_dataset(dataset, self.shard_size)
        self.n_items = int(shard_ids.size)
        # Positions grouped by shard, cheaply and once: a stable argsort puts
        # every shard's positions contiguous and in ascending order, and the
        # run boundaries fall out of the sorted key.
        order = np.argsort(shard_ids, kind="stable")
        keys = shard_ids[order]
        bounds = np.flatnonzero(np.diff(keys)) + 1
        self._groups = np.split(order, bounds) if self.n_items else []
        self.n_shards = len(self._groups)
        # Shards are not equally populated -- the last one of a store is short,
        # and an index-selected dataset can leave any of them short -- so the
        # rank split below needs their sizes, not just their count.
        self._group_sizes = np.array(
            [g.size for g in self._groups], dtype=np.int64
        )

        if self.num_replicas > 1:
            # Every rank must draw the same number of indices or the next
            # epoch's collective deadlocks on the short rank.
            self.num_samples = -(-self.n_items // self.num_replicas)
        else:
            self.num_samples = self.n_items

    def set_epoch(self, epoch: int) -> None:
        """Select the integer epoch used to seed the next iteration; this does not
        consume any indices.
        """
        self.epoch = int(epoch)

    def __len__(self) -> int:
        """Return the number of sampled positions per rank, not the number of batches."""
        return self.num_samples

    def _rank_parts(self, shard_perm: np.ndarray) -> List[np.ndarray]:
        """Slice permuted shards at this rank's item boundaries, wrapping into the first
        shards for distributed padding.
        """
        sizes = self._group_sizes[shard_perm]
        ends = np.cumsum(sizes)
        starts = ends - sizes
        parts: List[np.ndarray] = []
        for lo, hi in _wrapped_ranges(
            self.rank * self.num_samples, self.num_samples, self.n_items
        ):
            for k in np.flatnonzero((ends > lo) & (starts < hi)):
                group = self._groups[shard_perm[k]]
                begin, end = int(starts[k]), int(ends[k])
                # A boundary shard is sliced, not dropped; the slice is a
                # contiguous run of its positions, and the block shuffle
                # below mixes them anyway.
                a, b = max(lo, begin) - begin, min(hi, end) - begin
                parts.append(group[a:b])
        return parts

    def _epoch_indices(self) -> List[int]:
        """Construct this rank's epoch order, accounting for worker blocks and the
        incomplete tail.
        """
        if not self.n_shards:
            return []
        rng = np.random.default_rng([self.seed, self.epoch])
        shard_perm = rng.permutation(self.n_shards)
        parts: Sequence[np.ndarray] = self._rank_parts(shard_perm)

        nw = self.num_workers
        span = nw * self.block_shards
        # One carry buffer per worker: a block rarely divides evenly into
        # batches, and the remainder has to stay with its worker or the next
        # block's cache is cold for no reason.
        carry: List[List[int]] = [[] for _ in range(nw)]
        out: List[int] = []
        for start in range(0, len(parts), span):
            sup = parts[start:start + span]
            for w in range(nw):
                # Strided rather than contiguous so a short final super-block
                # still spreads its shards over all workers.
                chunk = sup[w::nw]
                items = (
                    np.concatenate(chunk) if chunk
                    else np.empty(0, dtype=np.int64)
                )
                rng.shuffle(items)
                carry[w].extend(items.tolist())
            # Emit only full rounds: a partial round would shift every later
            # batch onto a different worker and undo the alignment.
            while all(len(c) >= self.batch_size for c in carry):
                for w in range(nw):
                    out.extend(carry[w][: self.batch_size])
                    del carry[w][: self.batch_size]

        tail = [i for c in carry for i in c]
        if not self.drop_last and tail:
            rng.shuffle(tail)
            out.extend(tail)

        if self.num_replicas > 1 and len(out) < self.num_samples and out:
            # Only reachable under `drop_last`, which discards a ragged tail
            # whose length differs from rank to rank.  Without it the parts
            # already sum to `num_samples`, so there is nothing to pad and --
            # the point of cutting on item count -- nothing to truncate.
            need = self.num_samples - len(out)
            reps = -(-need // len(out))
            out = out + (out * reps)[:need]
        return out

    def __iter__(self) -> Iterator[int]:
        """Iterate over the current epoch's shard-local ordering for this rank."""
        return iter(self._epoch_indices())

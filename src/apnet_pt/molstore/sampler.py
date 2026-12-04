"""Weighted mixtures of molstore subsets: one training stage is one config.

A stage is a list of *components*.  Each component selects index rows
(source, subset globs, element and charge filters, exclusions) and gets a
weight.  With ``weight_mode="rate"`` (the default, as in SO3LR-Tauri Table
S3) a weight multiplies the component's natural frequency, so a component of
``N`` structures with weight ``w`` is drawn with probability
``w * N / sum(w_i * N_i)``; with ``weight_mode="total"`` weights are used as
given.  Rows are split into train/validation by their seed-free ``hash64``,
so the split never depends on the stage.

Training draws are block-streamed: each component keeps a small pool of
decoded row groups and emits its rows in random order, so reads stay
sequential on disk while the stream interleaves components.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .schema import mask_of
from .store import MolStore

_ELEMENTS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr"
             " Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh"
             " Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy"
             " Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()
_U64 = float(2 ** 64)


def atomic_number(symbol) -> int:
    return int(symbol) if str(symbol).isdigit() else _ELEMENTS.index(symbol)


@dataclass
class Component:
    """One weighted slice of the store; see :func:`select` for ``select``."""

    name: str
    select: dict
    weight: float = 1.0
    labels: list[str] | None = None   # label columns kept; None keeps all


@dataclass
class Stage:
    """A training stage: weighted components plus split and stream knobs."""

    name: str
    components: list[Component]
    weight_mode: str = "rate"
    val_fraction: float = 0.01
    seed: int = 0
    pool_blocks: int = 4
    extra: dict = field(default_factory=dict)  # trainer settings, passed through

    @classmethod
    def from_dict(cls, d: dict) -> "Stage":
        d = dict(d)
        comps = [Component(**c) for c in d.pop("components")]
        known = {k: d.pop(k) for k in ("name", "weight_mode", "val_fraction",
                                       "seed", "pool_blocks") if k in d}
        return cls(components=comps, extra=d, **known)


def _isin_glob(column: pa.ChunkedArray, patterns) -> np.ndarray:
    values = pc.cast(column, pa.string()).to_numpy(zero_copy_only=False)
    patterns = [patterns] if isinstance(patterns, str) else list(patterns)
    uniq = np.unique(values)
    hit = {u for u in uniq if any(fnmatch.fnmatchcase(u, p) for p in patterns)}
    return np.isin(values, list(hit))


def select(index: pa.Table, spec: dict) -> np.ndarray:
    """Boolean row mask of ``index`` for a selector dict.

    Keys (all optional, combined with AND): ``source``, ``subset``,
    ``theory`` (glob or list of globs); ``charge`` (list of ints);
    ``elements_subset_of`` (every atom's element is in the list);
    ``contains_any`` (at least one listed element present);
    ``min_atoms``/``max_atoms``; ``exclude`` (a nested selector removed).
    """
    mask = np.ones(index.num_rows, dtype=bool)
    for key in ("source", "subset", "theory"):
        if key in spec:
            mask &= _isin_glob(index[key], spec[key])
    if "charge" in spec:
        charge = index["charge"].to_numpy(zero_copy_only=False)
        mask &= np.isin(charge, np.asarray(spec["charge"]))
    lo = index["z_lo"].to_numpy().astype(np.uint64)
    hi = index["z_hi"].to_numpy().astype(np.uint64)
    if "elements_subset_of" in spec:
        a_lo, a_hi = (np.uint64(m) for m in mask_of(
            atomic_number(e) for e in spec["elements_subset_of"]))
        mask &= ((lo & ~a_lo) == 0) & ((hi & ~a_hi) == 0)
    if "contains_any" in spec:
        a_lo, a_hi = (np.uint64(m) for m in mask_of(
            atomic_number(e) for e in spec["contains_any"]))
        mask &= ((lo & a_lo) != 0) | ((hi & a_hi) != 0)
    n_atoms = index["n_atoms"].to_numpy()
    if "min_atoms" in spec:
        mask &= n_atoms >= spec["min_atoms"]
    if "max_atoms" in spec:
        mask &= n_atoms <= spec["max_atoms"]
    if "exclude" in spec:
        mask &= ~select(index, spec["exclude"])
    return mask


def split_mask(index: pa.Table, split: str, val_fraction: float) -> np.ndarray:
    """Seed-free train/val membership from each row's ``hash64``."""
    u = index["hash64"].to_numpy().astype(np.float64) / _U64
    if split == "val":
        return u < val_fraction
    if split == "train":
        return u >= val_fraction
    if split == "all":
        return np.ones(index.num_rows, dtype=bool)
    raise ValueError(f"unknown split {split!r}")


@dataclass
class _Blocks:
    """Rows of one component grouped by (file, row_group)."""

    keys: list[tuple[str, int]]
    rows: list[np.ndarray]

    @property
    def n_rows(self) -> int:
        return int(sum(len(r) for r in self.rows))


def _group_blocks(index: pa.Table, mask: np.ndarray) -> _Blocks:
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return _Blocks([], [])
    files = pc.cast(index["file"], pa.string()).to_numpy(zero_copy_only=False)[idx]
    rgs = index["row_group"].to_numpy()[idx]
    rows = index["row"].to_numpy()[idx]
    order = np.lexsort((rows, rgs, files))
    files, rgs, rows = files[order], rgs[order], rows[order]
    change = np.ones(len(idx), dtype=bool)
    change[1:] = (files[1:] != files[:-1]) | (rgs[1:] != rgs[:-1])
    starts = np.nonzero(change)[0]
    bounds = np.append(starts, len(idx))
    keys = [(str(files[s]), int(rgs[s])) for s in starts]
    return _Blocks(keys, [rows[a:b] for a, b in zip(bounds[:-1], bounds[1:])])


class MixtureSampler:
    """Iterate canonical records for one stage and split.

    Parameters
    ----------
    store
        The :class:`MolStore` to read.
    stage
        A :class:`Stage` (or its dict form).
    split
        ``"train"`` streams forever with weights; ``"val"`` and ``"all"``
        visit every selected row once, unweighted, in a fixed order.
    shard, num_shards
        Disjoint block partition for data-loader workers and DDP ranks.
    """

    def __init__(self, store: MolStore, stage, split: str = "train",
                 shard: int = 0, num_shards: int = 1):
        self.store = store
        self.stage = stage if isinstance(stage, Stage) else Stage.from_dict(stage)
        self.split, self.shard, self.num_shards = split, shard, num_shards
        index = store.index
        in_split = split_mask(index, split, self.stage.val_fraction)
        self.components, self.blocks = [], []
        for comp in self.stage.components:
            blocks = _group_blocks(index, select(index, comp.select) & in_split)
            keep = [i for i in range(len(blocks.keys)) if i % num_shards == shard]
            blocks = _Blocks([blocks.keys[i] for i in keep],
                             [blocks.rows[i] for i in keep])
            self.components.append(comp)
            self.blocks.append(blocks)
        self.sizes = np.array([b.n_rows for b in self.blocks], dtype=np.int64)
        self.probabilities = self._probabilities()

    def _probabilities(self) -> np.ndarray:
        w = np.array([c.weight for c in self.components], dtype=np.float64)
        if self.stage.weight_mode == "rate":
            w = w * self.sizes
        elif self.stage.weight_mode != "total":
            raise ValueError(f"unknown weight_mode {self.stage.weight_mode!r}")
        w = np.where(self.sizes > 0, w, 0.0)
        if w.sum() <= 0:
            raise ValueError(f"stage {self.stage.name!r} selects no rows "
                             f"for split {self.split!r}")
        return w / w.sum()

    def summary(self) -> list[dict]:
        """Per-component row counts and draw probabilities."""
        return [{"component": c.name, "rows": int(n), "probability": float(p)}
                for c, n, p in zip(self.components, self.sizes,
                                   self.probabilities)]

    def __iter__(self):
        if self.split == "train":
            return self._stream()
        return self._sweep()

    def _emit(self, comp_i: int, rec: dict) -> dict:
        rec["component"] = self.components[comp_i].name
        labels = self.components[comp_i].labels
        if labels is not None:
            for k in ("energy", "forces", "dipole", "hirshfeld_ratios",
                      "c6_ratios", "a0_ratios", "mbd_c6", "mbd_a0"):
                if k not in labels:
                    rec[k] = None
        return rec

    def _sweep(self):
        for ci, blocks in enumerate(self.blocks):
            for (file, rg), rows in zip(blocks.keys, blocks.rows):
                for rec in self.store.records(file, rg, rows):
                    yield self._emit(ci, rec)

    def _stream(self, seed: int | None = None):
        seed = self.stage.seed if seed is None else seed
        rng = np.random.default_rng([seed, self.shard])
        pools = [_Pool(self.store, b, rng, self.stage.pool_blocks)
                 for b in self.blocks]
        live = self.probabilities > 0
        while True:
            ci = rng.choice(len(pools), p=self.probabilities)
            if live[ci]:
                yield self._emit(ci, pools[ci].pop())


class _Pool:
    """Random rows from a few decoded blocks of one component, refilled by
    walking a per-pass permutation of the component's blocks."""

    def __init__(self, store: MolStore, blocks: _Blocks, rng, n_blocks: int):
        self.store, self.blocks, self.rng = store, blocks, rng
        self.n_blocks = max(1, n_blocks)
        self._order: list[int] = []
        self._rows: list[dict] = []

    def _next_block(self) -> list[dict]:
        if not self._order:
            self._order = list(self.rng.permutation(len(self.blocks.keys)))
        bi = self._order.pop()
        file, rg = self.blocks.keys[bi]
        return self.store.records(file, rg, self.blocks.rows[bi])

    def pop(self) -> dict:
        if not self._rows:
            for _ in range(min(self.n_blocks, len(self.blocks.keys))):
                self._rows.extend(self._next_block())
            perm = self.rng.permutation(len(self._rows))
            self._rows = [self._rows[i] for i in perm]
        return self._rows.pop()

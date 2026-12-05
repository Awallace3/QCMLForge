"""Draw a small, fixed, validated subset of a molstore into a new molstore.

A *subset spec* is a list of quotas.  Each quota is a selector (the
:func:`~apnet_pt.molstore.sampler.select` keys plus ``multiplicity``,
``max_z`` and ``require``) and a row count.  Drawing is deterministic in the
spec's ``seed`` and never depends on shard order:

* every selected row gets a priority from ``blake2b(seed, hash64)``;
* rows are grouped (conformers of one molecule share a group, see
  :func:`group_of`) and ranked within their group, and candidates are taken in
  order of (rank in group, group priority), so a quota covers as many distinct
  molecules as it can before it takes a second conformer of any of them;
* candidates are validated (finite labels, no atom pair closer than
  ``min_dist``, no force component above ``max_force``) and the first ``n``
  that pass are kept, so a rejected row is replaced, not lost.

Splits are by group, never by row: a molecule's conformers are all train, all
validation or all test.  A quota with a fixed ``split`` sends every row it
draws there instead (rows of an official held-out split, for example).  The materialized store keeps each row's source and
key, and its subset name is ``<split>__<quota>``, so a stage selects a split
with a subset glob (``"train__*"``) and the existing sampler works unchanged.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import schema
from .reference import MAX_Z, fit_reference
from .sampler import select
from .store import MolStore
from .writer import SourceInfo, UnitWriter, register_source

_EXTRA_KEYS = ("multiplicity", "max_z", "require")
_REQUIRE_BITS = {"energy": schema.HAS_ENERGY, "forces": schema.HAS_FORCES,
                 "dipole": schema.HAS_DIPOLE,
                 "hirshfeld_ratios": schema.HAS_HIRSHFELD}
# How many leading "/"-separated key parts name a molecule, per source; the
# rest of the key is the conformer.  Sources absent here group by full key.
GROUP_DEPTH = {"qm7x": 2, "aqm": 2}


@dataclass
class Quota:
    name: str
    select: dict
    n: int
    # every row of this quota goes to this split (e.g. "test" for rows from an
    # official held-out split); None splits by group hash
    split: str | None = None

    def __post_init__(self):
        if self.split not in (None, "train", "val", "test"):
            raise ValueError(f"quota {self.name}: bad split {self.split!r}")


@dataclass
class SubsetSpec:
    name: str
    quotas: list[Quota]
    seed: int = 0
    val_fraction: float = 0.05
    test_fraction: float = 0.05
    min_dist: float = 0.5          # Angstrom
    max_force: float = 50.0        # eV/Angstrom, per component
    oversample: float = 1.25
    group_depth: dict = field(default_factory=lambda: dict(GROUP_DEPTH))

    @classmethod
    def from_dict(cls, d: dict) -> "SubsetSpec":
        d = dict(d)
        quotas = [Quota(**q) for q in d.pop("quotas")]
        return cls(quotas=quotas, **d)


def group_of(source: str, key: str, depth: dict | None = None,
             composition: tuple | None = None) -> str:
    """Molecule identity of a row.

    Sources in ``depth`` (QM7-X, AQM) name the molecule in the key's leading
    parts.  Others carry no molecule id, so rows are grouped by composition
    (element set and atom count, ``composition = (z_lo, z_hi, n_atoms)``):
    every conformer of one molecule shares it, so splits by group cannot leak
    conformers, at the cost of also merging isomers.  Without a composition
    the full key is the group.
    """
    k = (depth if depth is not None else GROUP_DEPTH).get(source)
    if k is not None:
        return f"{source}/" + "/".join(key.split("/")[:k])
    if composition is not None:
        lo, hi, n = composition
        return f"{source}/comp:{int(lo):x}-{int(hi):x}-{int(n)}"
    return f"{source}/{key}"


def _comp(rec: dict) -> tuple:
    return (rec["z_lo"], rec["z_hi"], rec["n_atoms"])


def _h(seed: int, text: str) -> float:
    d = hashlib.blake2b(f"{seed}\x00{text}".encode(), digest_size=8).digest()
    return int.from_bytes(d, "little") / 2.0 ** 64


def quota_mask(index: pa.Table, spec: dict) -> np.ndarray:
    """:func:`select` plus ``multiplicity`` (list), ``max_z`` and ``require``
    (label names that must be present)."""
    base = {k: v for k, v in spec.items() if k not in _EXTRA_KEYS}
    mask = select(index, base)
    if "multiplicity" in spec:
        mult = index["multiplicity"].to_numpy(zero_copy_only=False)
        mask &= np.isin(mult, np.asarray(spec["multiplicity"]))
    if "max_z" in spec:
        zmax = int(spec["max_z"])
        lo = index["z_lo"].to_numpy().astype(np.uint64)
        hi = index["z_hi"].to_numpy().astype(np.uint64)
        if zmax < 63:
            mask &= (lo >> np.uint64(zmax + 1)) == 0
        mask &= hi == 0 if zmax < 64 else (hi >> np.uint64(zmax - 63)) == 0
    if "require" in spec:
        bits = 0
        for name in spec["require"]:
            bits |= _REQUIRE_BITS[name]
        has = index["has"].to_numpy().astype(np.int64)
        mask &= (has & bits) == bits
    return mask


def split_of(group: str, seed: int, val: float, test: float) -> str:
    u = _h(seed + 1_000_003, group)
    if u < val:
        return "val"
    if u < val + test:
        return "test"
    return "train"


def rank_candidates(index: pa.Table, mask: np.ndarray, seed: int,
                    depth: dict) -> np.ndarray:
    """Row ids of ``mask`` in draw order (most distinct molecules first)."""
    rows = np.nonzero(mask)[0]
    if len(rows) == 0:
        return rows
    src = pc.cast(index["source"], pa.string()).to_numpy(zero_copy_only=False)[rows]
    keys = index["key"].to_numpy(zero_copy_only=False)[rows]
    hashes = index["hash64"].to_numpy()[rows]
    lo = index["z_lo"].to_numpy()[rows]
    hi = index["z_hi"].to_numpy()[rows]
    na = index["n_atoms"].to_numpy()[rows]
    groups = np.array([group_of(s, k, depth, (a, b, c))
                       for s, k, a, b, c in zip(src, keys, lo, hi, na)])
    row_p = np.array([_h(seed, str(h)) for h in hashes])
    uniq, inv = np.unique(groups, return_inverse=True)
    group_p = np.array([_h(seed + 7, g) for g in uniq])[inv]
    # rank of each row inside its group by row priority
    order = np.lexsort((row_p, inv))
    rank = np.empty(len(rows), np.int64)
    first = np.ones(len(order), bool)
    first[1:] = inv[order][1:] != inv[order][:-1]
    starts = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    rank[order] = np.arange(len(order)) - starts
    return rows[np.lexsort((row_p, group_p, rank))]


def check_record(rec: dict, min_dist: float, max_force: float) -> str | None:
    """Reason a record is unusable for energy+force training, or None."""
    e, f, pos = rec.get("energy"), rec.get("forces"), rec["positions"]
    if e is None or not np.isfinite(e):
        return "energy"
    if f is None or not np.all(np.isfinite(f)):
        return "forces"
    if np.abs(f).max() > max_force:
        return "max_force"
    if not np.all(np.isfinite(pos)):
        return "positions"
    if len(pos) > 1:
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        d[np.diag_indices(len(pos))] = np.inf
        if d.min() < min_dist:
            return "min_dist"
    return None


def _read_rows(store: MolStore, index: pa.Table, rows: np.ndarray) -> dict:
    """Records of index rows (read block by block), keyed by row id."""
    files = pc.cast(index["file"], pa.string()).to_numpy(zero_copy_only=False)
    rgs, local = index["row_group"].to_numpy(), index["row"].to_numpy()
    by_block = defaultdict(list)
    for r in rows:
        by_block[(files[r], int(rgs[r]))].append(int(r))
    out = {}
    for (file, rg), ids in by_block.items():
        recs = store.records(file, rg, [local[i] for i in ids])
        out.update(zip(ids, recs))
    return out


def draw(store: MolStore, spec: SubsetSpec, log=print) -> tuple[list, dict]:
    """``[(quota, split, group, record)]`` in draw order, plus a report."""
    index = store.index
    taken: set[int] = set()
    chosen, report = [], {"quotas": {}}
    for q in spec.quotas:
        t0 = time.time()
        mask = quota_mask(index, q.select)
        mask[list(taken)] = False
        cand = rank_candidates(index, mask, spec.seed, spec.group_depth)
        rejects, kept, at = Counter(), [], 0
        while len(kept) < q.n and at < len(cand):
            need = q.n - len(kept)
            batch = cand[at:at + max(int(need * spec.oversample), need + 16)]
            at += len(batch)
            recs = _read_rows(store, index, batch)
            for r in batch:
                if len(kept) == q.n:
                    break
                why = check_record(recs[r], spec.min_dist, spec.max_force)
                if why:
                    rejects[why] += 1
                    continue
                kept.append((int(r), recs[r]))
        for r, rec in kept:
            taken.add(r)
            group = group_of(rec["source"], rec["key"], spec.group_depth, _comp(rec))
            split = q.split or split_of(group, spec.seed, spec.val_fraction,
                                        spec.test_fraction)
            chosen.append((q.name, split, group, rec))
        report["quotas"][q.name] = {
            "requested": q.n, "kept": len(kept), "eligible": int(mask.sum()),
            "examined": int(at), "rejected": dict(rejects),
            "groups": len({group_of(rec["source"], rec["key"], spec.group_depth,
                                    _comp(rec))
                           for _, rec in kept}),
            "seconds": round(time.time() - t0, 1)}
        log(f"{q.name}: kept {len(kept)}/{q.n} of {int(mask.sum())} eligible, "
            f"rejected {dict(rejects)}")
    return chosen, report


def _row_from_record(rec: dict) -> dict:
    labels = {k: rec.get(k) for k in ("energy", "energy_disp", "forces", "dipole",
                                      "hirshfeld_ratios", "c6_ratios",
                                      "a0_ratios", "mbd_c6", "mbd_a0")}
    row = schema.make_row(rec["source"], rec["key"], rec["atomic_numbers"],
                          rec["positions"], theory=rec["theory"],
                          charge=rec["charge"], multiplicity=rec["multiplicity"],
                          **labels)
    row["hash64"] = rec["hash64"]   # keep the parent store's identity
    return row


def materialize(store: MolStore, spec: SubsetSpec, out, log=print) -> dict:
    """Draw ``spec`` from ``store`` and write it as a molstore at ``out``.

    Writes ``selection.parquet`` (one row per structure: source, key,
    hash64, quota, split, group), ``reference.json`` (per-element energies
    fitted on the train split, grouped by source and theory) and
    ``report.json``; returns the report.
    """
    from pathlib import Path

    out = Path(out)
    chosen, report = draw(store, spec, log)
    for name, info in store.sources.items():
        if any(rec["source"] == name for *_, rec in chosen):
            register_source(out, SourceInfo(**info))
    by_source = defaultdict(list)
    for quota, split, group, rec in chosen:
        by_source[rec["source"]].append((quota, split, group, rec))
    for source, items in by_source.items():
        with UnitWriter(out, source, spec.name, row_group=256) as w:
            for quota, split, _, rec in items:
                w.add(f"{split}__{quota}", _row_from_record(rec))
    sel = pa.table({
        "source": [r["source"] for *_, r in chosen],
        "key": [r["key"] for *_, r in chosen],
        "hash64": pa.array([r["hash64"] for *_, r in chosen], pa.uint64()),
        "quota": [q for q, *_ in chosen], "split": [s for _, s, *_ in chosen],
        "group": [g for _, _, g, _ in chosen]})
    import pyarrow.parquet as pq
    pq.write_table(sel, out / "selection.parquet", compression="zstd")
    train = [rec for _, split, _, rec in chosen if split == "train"]
    ref = fit_reference(train, key="source_theory")
    (out / "reference.json").write_text(ref.to_json())
    report.update(summarize(chosen, ref))
    report["spec"] = spec_to_dict(spec)
    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    return report


def spec_to_dict(spec: SubsetSpec) -> dict:
    return {"name": spec.name, "seed": spec.seed,
            "val_fraction": spec.val_fraction, "test_fraction": spec.test_fraction,
            "min_dist": spec.min_dist, "max_force": spec.max_force,
            "oversample": spec.oversample, "group_depth": spec.group_depth,
            "quotas": [{"name": q.name, "select": q.select, "n": q.n,
                        **({"split": q.split} if q.split else {})}
                       for q in spec.quotas]}


def summarize(chosen, ref) -> dict:
    """Counts by split/quota/charge/element and residual energy statistics."""
    splits = Counter(s for _, s, *_ in chosen)
    per_quota = defaultdict(Counter)
    groups_by_split = defaultdict(set)
    elements, charges, atoms = Counter(), Counter(), []
    resid = defaultdict(list)
    fmax = defaultdict(list)
    for quota, split, group, rec in chosen:
        per_quota[quota][split] += 1
        groups_by_split[split].add(group)
        z = rec["atomic_numbers"]
        elements.update(int(a) for a in np.unique(z))
        charges[int(rec["charge"] or 0)] += 1
        atoms.append(len(z))
        try:
            r = rec["energy"] - ref.record_energy(rec)
        except KeyError:
            r = np.nan
        resid[quota].append(r / len(z))
        fmax[quota].append(float(np.abs(rec["forces"]).max()))
    leak = {f"{a}&{b}": len(groups_by_split[a] & groups_by_split[b])
            for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    atoms = np.asarray(atoms)
    return {
        "n": len(chosen), "splits": dict(splits),
        "per_quota": {k: dict(v) for k, v in per_quota.items()},
        "group_overlap": leak,
        "structures_with_element": {str(k): v for k, v in sorted(elements.items())},
        "charges": {str(k): v for k, v in sorted(charges.items())},
        "n_atoms": {"min": int(atoms.min()), "median": float(np.median(atoms)),
                    "max": int(atoms.max()), "total": int(atoms.sum())},
        "residual_ev_per_atom": {
            q: {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)),
                "absmax": float(np.nanmax(np.abs(v)))} for q, v in resid.items()},
        "max_abs_force_ev_per_A": {
            q: {"median": float(np.median(v)), "max": float(np.max(v))}
            for q, v in fmax.items()},
    }


__all__ = ["Quota", "SubsetSpec", "draw", "materialize", "group_of",
           "quota_mask", "rank_candidates", "check_record", "MAX_Z"]

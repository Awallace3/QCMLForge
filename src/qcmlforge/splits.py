"""Split training examples into groups and extend the split without moving old rows.

>>> import pandas as pd
>>> from qcmlforge.splits import split, extend
>>> df = pd.DataFrame({"entry_name": ["a", "b", "c", "d"]})
>>> parts = split(df, "entry", {"train": 0.5, "test": 0.5})
Split: train 2 rows (50.0%), test 2 rows (50.0%)
>>> new_rows = pd.DataFrame({"entry_name": ["e"]})
>>> larger = extend(parts, new_rows, "entry")
Round 1: train 1 rows (100.0%), test 0 rows (0.0%)
>>> larger["test"]["entry_name"].equals(parts["test"]["entry_name"])
True

A splitter is any function that names the split of each row::

    import numpy as np

    def my_splitter(df, fractions, existing, seed):
        # Largest dimers to test.
        size = df["ZA"].map(len) + df["ZB"].map(len)
        rank = size.rank(method="first", pct=True)
        return np.where(rank > 1 - fractions["test"], "test", "train")

    # For a dimer table with ZA and ZB columns:
    # parts = split(dimers, my_splitter, {"train": 0.9, "test": 0.1})

``fractions`` maps split names to their shares of ``df``, and ``existing`` maps
them to the tables made so far. It is empty in `split`; in `extend` a splitter can
use it to keep new rows with their relatives.

The built-in splitters keep groups of related rows together, and new rows with
the group they belong to. Pass one by name:

===============  ============================================================
``"entry"``      rows of one ``entry_name``. Conformers and scan points have
                 different names, so they can land in different splits.
``"system"``     rows with the same pair of monomers, whatever the geometry.
``"monomer"``    the strictest: every val dimer has a monomer that is not in
                 train, and every test dimer has one that is in neither train
                 nor val. Their partners may be.
any column       rows with the same value, for example a SMILES column.
===============  ============================================================

`by_group` makes such a splitter from a function that returns each row's group.

Monomers are told apart by formula and charge, such as ``C2H6O`` and
``C2H5O-1``. Isomers therefore count as the same monomer, which can only make a
split stricter. Add a column of your own identifiers to separate them.

The split is stored nowhere but in the tables themselves, so nothing can get out
of step with the files. The tables are those of `qcmlforge.qca_training`, or any
others with ``ZA``, ``ZB``, ``TQA`` and ``TQB`` (dimers) or ``Z`` and ``TQ``
(monomers) columns, such as the published AP-Net pickles. Nothing here imports
PyTorch.
"""

import warnings
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import qcelemental as qcel

ROUND = "round"
SPLITS = ("train", "val", "test")
# What an entry name stands for; labels are fixed by these and the specification.
IDENTITY_COLUMNS = (
    "spec_name",
    *("Z", "R", "TQ", "molecular_multiplicity"),
    *("ZA", "ZB", "RA", "RB", "TQA", "TQB"),
    *("Frag1_indices", "Frag2_indices"),
)
DEFAULT_FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}

SHARE_TOLERANCE = 0.05  # largest silent difference from a requested fraction

Splits = dict[str, pd.DataFrame]
Splitter = Callable[[pd.DataFrame, dict[str, float], Splits, int], Sequence[str]]
Group = str | Callable[[pd.DataFrame], Sequence]


def _monomer_names(numbers: pd.Series, charges: pd.Series) -> list[str]:
    """Build formula-and-charge labels from element counts, ignoring atom order and
    connectivity.
    """
    names = []
    for z, charge in zip(numbers, charges):
        counts = Counter(np.asarray(z).tolist())
        symbols = {qcel.periodictable.to_E(int(n)): c for n, c in counts.items()}
        order = sorted(symbols, key=lambda s: (s != "C", s != "H", s))
        formula = "".join(f"{s}{symbols[s] if symbols[s] > 1 else ''}" for s in order)
        charge = int(round(charge))
        names.append(f"{formula}{charge:+d}" if charge else formula)
    return names


def group_keys(df: pd.DataFrame, group: Group) -> list[tuple[str, ...]]:
    """Return one tuple of string grouping keys per input row.

    ``entry`` uses ``entry_name``. ``system`` combines sorted formula
    and charge labels; ``monomer`` keeps distinct labels separately, so
    a dimer may have two keys. A column name or callable gives one key
    per row. Missing labels or incorrect callable lengths raise ValueError.
    """
    if callable(group):
        values = pd.Series(list(group(df)), dtype=object)
        if len(values) != len(df):
            raise ValueError(f"got {len(values)} groups for {len(df)} rows")
    elif group in ("system", "monomer"):
        if "ZA" in df:
            pairs = zip(
                _monomer_names(df["ZA"], df["TQA"]),
                _monomer_names(df["ZB"], df["TQB"]),
            )
        elif "Z" in df:
            pairs = zip(_monomer_names(df["Z"], df["TQ"]))
        else:
            raise ValueError(f"grouping by {group!r} needs ZA and ZB, or Z columns")
        if group == "monomer":
            return [tuple(sorted(set(pair))) for pair in pairs]
        return [("|".join(sorted(pair)),) for pair in pairs]
    else:
        column = "entry_name" if group == "entry" else group
        if column not in df:
            raise ValueError(
                f"no column {column!r} to group by; use 'entry', 'system', "
                f"'monomer' or one of {list(df.columns)}"
            )
        values = df[column]
    if values.isna().any():
        raise ValueError(f"group {group!r} has missing values")
    return [(str(value),) for value in values]


def _key_set(df: pd.DataFrame, group: Group) -> set[str]:
    """Collect distinct grouping keys across all rows and both monomers."""
    return {key for keys in group_keys(df, group) for key in keys} if len(df) else set()


def shared_groups(a: pd.DataFrame, b: pd.DataFrame, group: Group) -> set[str]:
    """Return the set of group labels present in both frames."""
    return _key_set(a, group) & _key_set(b, group)


def drop_groups(
    df: pd.DataFrame, reference: pd.DataFrame, group: Group
) -> pd.DataFrame:
    """Remove rows sharing any key with the reference and reset the retained row index."""
    held = _key_set(reference, group)
    keep = [held.isdisjoint(keys) for keys in group_keys(df, group)]
    print(f"Dropped {len(df) - sum(keep)} rows whose {group} is in the reference")
    return df[keep].reset_index(drop=True)


def _entries(df: pd.DataFrame) -> np.ndarray:
    """Factorize entry names, treating each unnamed row as a separate entry."""
    if "entry_name" not in df:
        return np.arange(len(df))
    codes = pd.factorize(df["entry_name"])[0]
    unnamed = codes < 0
    codes[unnamed] = len(df) + np.arange(unnamed.sum())
    return codes


def _count_entries(df: pd.DataFrame) -> int:
    """Count distinct named entries plus individual unnamed rows."""
    return len(np.unique(_entries(df)))


def by_group(group: Group) -> Splitter:
    """Return a callable assigning related rows to training or held-out sets.

    Draw candidate groups in seeded order for test first, then validation.
    Targets count distinct entries, not groups. Skip groups that would
    overshoot the remaining allocation. Preserve existing held-out groups
    when extending, taking account of partners shared between splits.
    """

    def splitter(df, fractions, existing, seed):
        """Assign whole groups to test then validation, respecting existing assignments
        and leaving the remaining rows for training.
        """
        keys, entries = group_keys(df, group), _entries(df)
        held_out = [name for name in ("test", "val") if name in fractions]
        sizes = _target_sizes(len(np.unique(entries)), fractions, held_out, not existing)
        known = {name: _key_set(part, group) for name, part in existing.items()}
        seen = set().union(*known.values())
        # Rows with a monomer held out for test all go to test, so a monomer that
        # is also in val is only a partner there and must not pull rows to test.
        used = {"test": ("train", "val"), "val": ("train",)}
        rows_of: dict[str, list[int]] = {}
        for row, row_keys in enumerate(keys):
            for key in row_keys:
                if key not in seen:
                    rows_of.setdefault(key, []).append(row)
        candidates = list(rows_of)
        order = np.random.default_rng(seed).permutation(len(candidates))
        labels = np.full(len(df), "train", dtype=object)
        n_free = {key: len(rows) for key, rows in rows_of.items()}

        def free_rows(key: str) -> tuple[list[int], int]:
            """Return the group's unassigned rows and the number of distinct entries
            they represent.
            """
            rows = [row for row in rows_of[key] if labels[row] == "train"]
            return rows, len(np.unique(entries[rows]))

        def emptied_by(rows: list[int]) -> list[str]:
            """Identify groups that would lose all remaining candidates if these rows
            were selected.
            """
            taken = Counter(key for row in rows for key in keys[row] if key in n_free)
            return [key for key, count in taken.items() if n_free[key] == count]

        def take(rows: list[int], name: str) -> None:
            """Label the selected rows and decrement the remaining counts of every group
            they touch.
            """
            labels[rows] = name
            for row in rows:
                for key in keys[row]:
                    if key in n_free:
                        n_free[key] -= 1
                        if not n_free[key]:
                            del n_free[key]

        for position, name in enumerate(held_out):
            # A first split must leave a group for train and each later split.
            reserved = 0 if existing else len(held_out) - position
            held = known.get(name, set()).difference(
                *(known.get(other, set()) for other in used[name])
            )
            take(
                [
                    row
                    for row, row_keys in enumerate(keys)
                    if labels[row] == "train" and not held.isdisjoint(row_keys)
                ],
                name,
            )
            left = sizes[name] - len(np.unique(entries[labels == name]))
            for i in order:
                if left <= 0:
                    break
                rows, size = free_rows(candidates[i])
                if (
                    0 < size <= left
                    and len(n_free) - len(emptied_by(rows)) >= reserved
                ):
                    take(rows, name)
                    left -= size
            if not existing and name not in labels:  # every group was too large
                options = [free_rows(key) for key in candidates]
                rows, _ = min((o for o in options if o[1]), key=lambda o: o[1])
                take(rows, name)
        return labels

    return splitter


def _target_sizes(
    n: int, fractions: dict[str, float], held_out: list[str], first: bool
) -> dict[str, int]:
    """Round held-out entry targets, reserving space for each split on first assignment."""
    sizes = {name: round(n * fractions[name]) for name in held_out}
    if first:
        left = n
        for still_empty, name in zip(range(len(held_out), 0, -1), held_out):
            sizes[name] = min(max(1, sizes[name]), left - still_empty)
            left -= sizes[name]
    return sizes


def _assign(
    df: pd.DataFrame,
    splitter: str | Splitter,
    fractions: dict[str, float],
    existing: Splits,
    seed: int,
) -> Splits:
    """Validate one allowed split label per row and return frames with fresh indices."""
    function = splitter if callable(splitter) else by_group(splitter)
    labels = np.asarray(function(df, dict(fractions), existing, seed), dtype=object)
    if labels.shape != (len(df),):
        raise ValueError(
            f"the splitter returned shape {labels.shape} for {len(df)} rows; it must "
            "name one split per row"
        )
    unknown = set(labels) - set(fractions)
    if unknown:
        raise ValueError(
            f"the splitter returned {sorted(map(str, unknown))}, expected only "
            f"{list(fractions)}"
        )
    return {
        name: df[labels == name].reset_index(drop=True) for name in fractions
    }


def _check_fractions(fractions: dict[str, float]) -> None:
    """Require recognized names and nonnegative shares summing to one within ``1e-6``."""
    unknown = set(fractions) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown splits {sorted(unknown)}; use {SPLITS}")
    if min(fractions.values(), default=-1) < 0 or abs(sum(fractions.values()) - 1) > 1e-6:
        raise ValueError(f"fractions must be nonnegative and add up to 1, got {fractions}")


def _describe(parts: Splits) -> str:
    """Format row counts and percentages by split, using zero percent for empty input."""
    total = max(1, sum(map(len, parts.values())))
    return ", ".join(
        f"{name} {len(part)} rows ({len(part) / total:.1%})"
        for name, part in parts.items()
    )


def _warn_if_far(parts: Splits, fractions: dict[str, float]) -> None:
    """Warn when an observed entry share differs from the requested fraction by more
    than five percentage points.
    """
    counts = {name: _count_entries(part) for name, part in parts.items()}
    total = sum(counts.values())
    far = [
        f"{name} {count / total:.0%} instead of {fractions.get(name, 0.0):.0%}"
        for name, count in counts.items()
        if round(abs(count / total - fractions.get(name, 0.0)), 9) > SHARE_TOLERANCE
    ]
    if far:
        warnings.warn(
            f"the split is far from the requested fractions: {', '.join(far)}. There "
            "are too few entries, or too few groups of a suitable size",
            stacklevel=3,
        )


def split(
    df: pd.DataFrame,
    splitter: str | Splitter,
    fractions: dict[str, float] = DEFAULT_FRACTIONS,
    seed: int = 42,
) -> Splits:
    """Assign rows to a fresh training, validation and test partition.

    Parameters
    ----------
    df : pandas.DataFrame
        Input rows. Existing row indices are discarded.
    splitter : str or callable
        Grouping name or a splitter accepting the frame, fractions, prior
        assignments and seed and returning one label per row.
    fractions : dict, optional
        Target shares by split, default 80/10/10. Include ``train`` and
        omit unwanted splits rather than requesting empty partitions.
    seed : int, optional
        Randomization seed, default 42.

    Returns
    -------
    dict
        One reindexed frame per requested split. Group sizes can prevent
        exact fractions.

    Raises
    ------
    ValueError
        For invalid shares, insufficient groups, invalid labels or empty splits.
    """
    _check_fractions(fractions)
    if "train" not in fractions:
        raise ValueError("fractions must include 'train'")
    df = df.reset_index(drop=True)
    if callable(splitter):
        n, what = _count_entries(df), "entries"
    else:
        n, what = len(_key_set(df, splitter)), f"{splitter} groups"
    if n < len(fractions):
        raise ValueError(f"need at least {len(fractions)} {what} to split, got {n}")
    parts = _assign(df, splitter, fractions, {}, seed)
    empty = [name for name, part in parts.items() if part.empty]
    if empty:
        raise ValueError(f"the split left {empty} empty; use other fractions or groups")
    print(f"Split: {_describe(parts)}")
    _warn_if_far(parts, fractions)
    return parts


def extend(
    existing: Splits,
    new: pd.DataFrame,
    splitter: str | Splitter,
    fractions: dict[str, float] | None = None,
    of: str = "new",
    seed: int = 42,
) -> Splits:
    """Add a round of examples without reassigning existing rows.

    Parameters
    ----------
    existing : dict of str to pandas.DataFrame
        Existing partitions, including ``'train'``.
    new : pandas.DataFrame
        Candidate rows. Named entries already present are skipped after
        checking row counts and shared identity fields.
    splitter : str or callable
        Use the same grouping rule as before to preserve held-out groups.
    fractions : dict of str to float, optional
        Requested shares. By default unseen groups go to training.
    of : {'new', 'total'}, optional
        Target shares of the new entries (default) or the combined dataset.
    seed : int, optional
        Seed supplied to the splitter, default 42.

    Returns
    -------
    dict of str to pandas.DataFrame
        Updated tables. Original rows without a ``round`` column receive
        zero, and new rows receive the next round number.

    Raises
    ------
    ValueError
        For invalid shares, partitions or ``of`` mode, or when an existing
        name identifies a different number of rows or conflicting data.
    """
    requested = fractions
    fractions = {"train": 1.0} if fractions is None else fractions
    _check_fractions(fractions)
    if of not in ("new", "total"):
        raise ValueError(f"of must be 'new' or 'total', got {of!r}")
    if "train" not in existing or not set(existing) <= set(SPLITS):
        raise ValueError(f"existing must hold 'train' and others of {SPLITS}")
    names = [name for name in SPLITS if name in existing or name in fractions]
    old = {
        name: part if ROUND in part else part.assign(**{ROUND: 0})
        for name, part in existing.items()
    }
    new = _without_present(new, old)
    if new.empty:
        print("No new entries; the split is unchanged")
        return old
    shares = {name: fractions.get(name, 0.0) for name in names}
    if of == "total":
        shares = _shares_to_reach(shares, old, _count_entries(new))
    if not callable(splitter) and splitter != "monomer":
        held_out = [part for name, part in old.items() if name != "train"]
        both = set().union(*(shared_groups(old["train"], p, splitter) for p in held_out))
        if both:
            warnings.warn(
                f"{len(both)} {splitter} groups were already in train and in a "
                "held-out split; their new rows go to train",
                stacklevel=2,
            )
    number = 1 + max(int(part[ROUND].max()) for part in old.values() if len(part))
    added = _assign(new, splitter, shares, old, seed)
    print(f"Round {number}: {_describe(added)}")
    extended = {
        name: pd.concat(
            [part for part in (old.get(name), added[name].assign(**{ROUND: number}))
             if part is not None and len(part)] or [new.iloc[:0]],
            ignore_index=True,
        )
        for name in names
    }
    if requested is not None:
        _warn_if_far(extended if of == "total" else added, fractions)
    return extended


def _shares_to_reach(
    shares: dict[str, float], old: Splits, n_new: int
) -> dict[str, float]:
    """Normalize remaining entry deficits for a requested final split distribution."""
    n_old = {name: _count_entries(old[name]) if name in old else 0 for name in shares}
    total = sum(n_old.values()) + n_new
    missing = {
        name: max(0.0, share * total - n_old[name]) for name, share in shares.items()
    }
    return {name: count / sum(missing.values()) for name, count in missing.items()}


def split_like(df: pd.DataFrame, existing: Splits, group: Group) -> Splits:
    """Assign a new table using existing group memberships without appending old rows.

    Unseen groups default to training. Returns one frame per existing
    split and raises ValueError if any would be empty.
    """
    shares = {name: float(name == "train") for name in existing}
    parts = _assign(df.reset_index(drop=True), by_group(group), shares, existing, seed=0)
    empty = [name for name, part in parts.items() if part.empty]
    if empty:
        raise ValueError(f"no rows belong to {empty} when grouping by {group!r}")
    return parts


def _without_present(new: pd.DataFrame, old: Splits) -> pd.DataFrame:
    """Drop known entries after checking row counts and shared identity columns for
    conflicts.
    """
    named = [part for part in old.values() if "entry_name" in part]
    if "entry_name" not in new or not named:
        return new.reset_index(drop=True)
    before = pd.concat(named)
    present = new["entry_name"].isin(before["entry_name"])
    # An F-SAPT entry has one row per fragment pair, in any order. Line them up.
    by = ["entry_name"]
    if all(c in table for c in ("Frag1", "Frag2") for table in (new, before)):
        by += ["Frag1", "Frag2"]
    again = new[present].sort_values(by, kind="stable")
    before = before[before["entry_name"].isin(again["entry_name"])]
    before = before.sort_values(by, kind="stable")
    counts = again["entry_name"].value_counts(), before["entry_name"].value_counts()
    changed = counts[0].sub(counts[1]).loc[lambda difference: difference != 0]
    if len(changed):
        raise ValueError(
            f"entry {changed.index[0]!r} is already in the split with another number "
            "of rows; rename the new entry, or rebuild the split"
        )
    for column in IDENTITY_COLUMNS:
        if column not in again or column not in before:
            continue
        rows = zip(again["entry_name"], again[column], before[column])
        for name, now, then in rows:
            if not _same(now, then):
                raise ValueError(
                    f"entry {name!r} is already in the split with another {column}; "
                    "rename the new entry, or rebuild the split"
                )
    if present.any():
        print(f"Skipped {present.sum()} rows of entries that are already present")
    return new[~present].reset_index(drop=True)


def _same(a, b) -> bool:
    """Compare strings exactly and same-shaped numeric arrays exactly or within NumPy
    tolerance.
    """
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    a, b = np.asarray(a), np.asarray(b)
    return np.array_equal(a, b) or (a.shape == b.shape and np.allclose(a, b, atol=1e-6))

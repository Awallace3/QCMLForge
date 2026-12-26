"""Splits keep groups together and grow without moving existing rows."""

import itertools
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qcmlforge import qca_training as qt
from qcmlforge import splits
from qcmlforge.qca_training import split_by_entry

MONOMERS = {
    "water": ([8, 1, 1], 0),
    "ammonium": ([7, 1, 1, 1, 1], 1),
    "ammonia": ([7, 1, 1, 1], 0),
    "methane": ([6, 1, 1, 1, 1], 0),
    "methanol": ([6, 8, 1, 1, 1, 1], 0),
    "fluoride": ([9], -1),
    "benzene": ([6] * 6 + [1] * 6, 0),
    "methylamine": ([6, 7, 1, 1, 1, 1, 1], 0),
}
PAIRS = list(itertools.combinations_with_replacement(MONOMERS, 2))


def _dimers(pairs, conformers=(0,)):
    rows = []
    for (a, b), conformer in itertools.product(pairs, conformers):
        (za, qa), (zb, qb) = MONOMERS[a], MONOMERS[b]
        rows.append(
            {
                "entry_name": f"{a}-{b}-{conformer}",
                "spec_name": "spec",
                "ZA": np.array(za),
                "ZB": np.array(zb),
                "RA": np.zeros((len(za), 3)),
                "RB": np.full((len(zb), 3), 3.0 + conformer),
                "TQA": qa,
                "TQB": qb,
            }
        )
    return pd.DataFrame(rows)


def _names(df):
    return set(df["entry_name"])


def _sizes(parts):
    return {name: len(part) for name, part in parts.items()}


def _keeps_groups(parts, group):
    """Every val row has a group that is not in train, and every test row has one
    that is in neither train nor val."""
    seen = splits._key_set(parts["train"], group)
    for name in ("val", "test"):
        if not all(set(keys) - seen for keys in splits.group_keys(parts[name], group)):
            return False
        seen |= splits._key_set(parts[name], group)
    return True


def test_group_keys():
    df = _dimers([("water", "ammonium"), ("ammonium", "water"), ("water", "water")])
    system = splits.group_keys(df, "system")
    assert system[0] == system[1] == ("H2O|H4N+1",)
    assert splits.group_keys(df, "monomer") == [
        ("H2O", "H4N+1"), ("H2O", "H4N+1"), ("H2O",)
    ]
    assert splits.group_keys(df, "spec_name") == [("spec",)] * 3
    assert splits.group_keys(df, lambda d: d["TQA"]) == [("0",), ("1",), ("0",)]
    monomers = pd.DataFrame({"Z": [np.array([9])], "TQ": [-1]})
    assert splits.group_keys(monomers, "monomer") == [("F-1",)]
    with pytest.raises(ValueError, match="no column 'smiles'"):
        splits.group_keys(df, "smiles")
    with pytest.raises(ValueError, match="missing"):
        splits.group_keys(df.assign(smiles=["a", None, "b"]), "smiles")
    with pytest.raises(ValueError, match="1 groups for 3 rows"):
        splits.group_keys(df, lambda d: ["a"])


@pytest.mark.parametrize("n, fraction, seed", [(6, 0.1, 42), (57, 0.25, 1), (9, 1, 0)])
def test_split_by_entry_is_unchanged(n, fraction, seed):
    """Splits made before `splits` existed can be made again."""
    names = [f"e{i}" for i in range(n)]
    df = pd.DataFrame({"entry_name": names * 2, "x": range(2 * n)})
    n_test = min(max(1, round(n * fraction)), n - 1)
    expected = np.random.default_rng(seed).permutation(names)[:n_test]
    train, test = split_by_entry(df, fraction, seed)
    assert _names(test) == set(expected)
    assert len(test) == 2 * n_test and len(train) == 2 * (n - n_test)


def test_default_is_train_val_test():
    df = _dimers(PAIRS, conformers=range(5))
    parts = splits.split(df, "entry")
    assert _sizes(parts) == {"train": 144, "val": 18, "test": 18}
    pd.testing.assert_frame_equal(
        pd.concat(parts.values()).sort_values("entry_name", ignore_index=True),
        df.sort_values("entry_name", ignore_index=True),
    )
    assert _sizes(splits.split(df, "entry", {"train": 0.7, "test": 0.3})) == {
        "train": 126, "test": 54
    }


@pytest.mark.parametrize(
    "fractions, message",
    [
        ({"train": 0.8, "test": 0.1}, "add up to 1"),
        ({"train": 80, "val": 10, "test": 10}, "add up to 1"),
        ({"train": 1.1, "test": -0.1}, "nonnegative"),
        ({"train": 0.9, "holdout": 0.1}, "unknown splits"),
        ({"val": 0.5, "test": 0.5}, "must include 'train'"),
        ({}, "add up to 1"),
    ],
)
def test_bad_fractions_raise(fractions, message):
    with pytest.raises(ValueError, match=message):
        splits.split(_dimers(PAIRS), "system", fractions)


@pytest.mark.parametrize("group", ["system", "monomer"])
def test_split_keeps_groups_together(group):
    df = _dimers(PAIRS, conformers=range(4))
    fractions = {"train": 0.5, "val": 0.25, "test": 0.25}
    parts = splits.split(df, group, fractions)
    assert sum(_sizes(parts).values()) == len(df)
    assert all(0 < len(parts[name]) <= 0.25 * len(df) for name in ("val", "test"))
    assert _keeps_groups(parts, group)
    for a, b in itertools.combinations(parts.values(), 2):
        assert not splits.shared_groups(a, b, "system")


def test_entry_split_leaks_systems():
    """Why "entry" is not enough for conformers."""
    parts = splits.split(_dimers(PAIRS, range(4)), "entry")
    assert splits.shared_groups(parts["train"], parts["test"], "system")


def test_your_own_splitter():
    calls = []

    def largest_to_test(df, fractions, existing, seed):
        calls.append((dict(fractions), dict(existing), seed))
        size = df["ZA"].map(len) + df["ZB"].map(len)
        rank = size.rank(method="first", pct=True)
        return np.where(rank > 1 - fractions["test"], "test", "train")

    df = _dimers(PAIRS)
    first = splits.split(df[:20], largest_to_test, {"train": 0.75, "test": 0.25}, seed=3)
    assert _sizes(first) == {"train": 15, "test": 5}
    assert calls[0] == ({"train": 0.75, "test": 0.25}, {}, 3)

    def size(part):
        return part["ZA"].map(len) + part["ZB"].map(len)

    assert size(first["test"]).min() >= size(first["train"]).max()
    more = splits.extend(
        first, df[20:], largest_to_test, {"train": 0.5, "test": 0.5}
    )
    assert _sizes(more) == {"train": 23, "test": 13}
    assert _sizes(calls[1][1]) == _sizes(first)


def test_splitter_from_a_group_function():
    df = _dimers(PAIRS, range(3))
    by_size = splits.by_group(lambda d: d["ZA"].map(len) + d["ZB"].map(len))
    parts = splits.split(df, by_size)
    sizes = [set(p["ZA"].map(len) + p["ZB"].map(len)) for p in parts.values()]
    assert not any(a & b for a, b in itertools.combinations(sizes, 2))


@pytest.mark.parametrize(
    "labels, message",
    [
        (lambda n: ["train"] * (n - 1), "one split per row"),
        (lambda n: ["train"] * (n - 1) + ["tset"], "'tset'"),
        (lambda n: ["train"] * n, "left \\['val', 'test'\\] empty"),
    ],
)
def test_bad_splitters_raise(labels, message):
    with pytest.raises(ValueError, match=message):
        splits.split(_dimers(PAIRS), lambda df, *_: labels(len(df)))


@pytest.mark.parametrize("group", ["entry", "system", "monomer"])
@pytest.mark.parametrize("seed", range(8))
def test_rounds_never_move_rows_or_leak(group, seed):
    rng = np.random.default_rng(seed)
    pool = _dimers(PAIRS, conformers=range(3))
    pool = pool.iloc[rng.permutation(len(pool))].reset_index(drop=True)
    third = {"train": 0.6, "val": 0.2, "test": 0.2}
    parts = splits.split(pool[:40], group, third, seed)
    rounds = [(40, 55, None, "new"), (55, 80, third, "new"), (80, 108, third, "total")]
    for number, (start, stop, fractions, of) in enumerate(rounds, 1):
        before = parts
        parts = splits.extend(before, pool[start:stop], group, fractions, of, seed)
        for name, old in before.items():
            new = parts[name]
            assert list(new["entry_name"][: len(old)]) == list(old["entry_name"])
            assert (new["round"][len(old) :] == number).all()
        assert sum(_sizes(parts).values()) == stop
        assert set().union(*map(_names, parts.values())) == _names(pool[:stop])
        assert _keeps_groups(parts, group)
        if group != "monomer":
            for a, b in itertools.combinations(parts.values(), 2):
                assert not splits.shared_groups(a, b, group)


def test_extension_strategies():
    pairs = [(a, b) for a, b in PAIRS if a != "benzene" and b != "benzene"]
    shares = {"train": 0.6, "val": 0.2, "test": 0.2}
    parts = splits.split(_dimers(pairs[:20]), "system", shares)
    new = _dimers(pairs[20:28])
    assert list(_sizes(parts).values()) == [12, 4, 4]

    def sizes(**options):
        extended = splits.extend(parts, new, "system", **options)
        return tuple(_sizes(extended).values())

    assert sizes() == (20, 4, 4)
    assert sizes(fractions={"train": 0.5, "val": 0.25, "test": 0.25}) == (16, 6, 6)
    half = {"train": 0.5, "val": 0.25, "test": 0.25}
    assert sizes(fractions=half, of="total") == (14, 7, 7)
    low = {"train": 0.8, "val": 0.1, "test": 0.1}
    assert sizes(fractions=low, of="total") == (20, 4, 4)  # already above
    assert sizes(fractions={"test": 1.0}) == (12, 4, 12)


def test_new_conformers_keep_the_monomer_split():
    """Val monomers that also occur in test dimers stay val monomers."""
    shares = {"train": 0.4, "val": 0.3, "test": 0.3}
    parts = splits.split(_dimers(PAIRS), "monomer", shares)
    assert splits.shared_groups(parts["val"], parts["test"], "monomer")
    more = splits.extend(parts, _dimers(PAIRS, [1]), "monomer")
    assert _sizes(more) == {name: 2 * len(part) for name, part in parts.items()}


def test_new_conformers_follow_their_system():
    parts = splits.split(_dimers(PAIRS), "system")
    more = splits.extend(parts, _dimers(PAIRS, [1]), "system")
    assert _sizes(more) == {name: 2 * len(part) for name, part in parts.items()}
    test = more["test"]
    assert _names(test[test["round"] == 0]) == _names(parts["test"])


def test_present_entries_are_skipped_or_rejected():
    df = _dimers(PAIRS[:10])
    parts = splits.split(df[:6], "system")
    more = splits.extend(parts, df, "system")
    assert sum(_sizes(more).values()) == 10
    again = splits.extend(more, df, "system")
    assert _sizes(again) == _sizes(more)
    assert max(part["round"].max() for part in again.values()) == 1
    assert _sizes(splits.extend(more, pd.DataFrame(), "system")) == _sizes(more)
    with pytest.raises(ValueError, match="another RB"):
        splits.extend(parts, df.assign(RB=[r + 1 for r in df["RB"]]), "system")
    with pytest.raises(ValueError, match="another spec_name"):
        splits.extend(parts, df.assign(spec_name="other"), "system")


def test_extending_published_tables():
    """The AP-Net pickles have no entry_name or round column, and no val split."""
    old = _dimers(PAIRS[:20]).drop(columns=["entry_name", "spec_name"])
    parts = splits.split(old, "system", {"train": 0.8, "test": 0.2})
    more = splits.extend(
        parts, _dimers(PAIRS[20:30]), "system", {"train": 0.6, "val": 0.2, "test": 0.2},
        of="total",
    )
    assert _sizes(more) == {"train": 18, "val": 6, "test": 6}
    last = splits.extend(more, _dimers(PAIRS[30:]), "system")
    assert _sizes(last) == {"train": 24, "val": 6, "test": 6}
    assert sorted(last["train"]["round"].unique()) == [0, 1, 2]


def test_split_like_follows_the_dimers():
    parts = splits.split(_dimers(PAIRS), "monomer", {"train": 0.7, "test": 0.3})
    monomers = pd.DataFrame(
        {
            "entry_name": list(MONOMERS),
            "Z": [np.array(z) for z, _ in MONOMERS.values()],
            "TQ": [q for _, q in MONOMERS.values()],
        }
    )
    atoms = splits.split_like(monomers, parts, "monomer")
    assert sum(_sizes(atoms).values()) == len(monomers)
    held_out, trained = (splits._key_set(parts[n], "monomer") for n in ("test", "train"))
    assert splits._key_set(atoms["test"], "monomer") == held_out - trained

    parts = splits.split(_dimers(PAIRS), "system")
    fragments = pd.concat([_dimers(PAIRS)] * 3, ignore_index=True)
    ours = splits.split_like(fragments, parts, "entry")
    assert {n: _names(p) for n, p in ours.items()} == {
        n: _names(p) for n, p in parts.items()
    }
    with pytest.raises(ValueError, match="no rows belong to \\['val', 'test'\\]"):
        splits.split_like(parts["train"], parts, "entry")


@pytest.mark.parametrize(
    "sizes, far",
    [([10] * 10, False), ([15, 3, 2], False), ([30, 30, 40], True)],  # 2nd: 5 points
)
def test_warns_when_far_from_the_fractions(sizes, far):
    df = pd.DataFrame({"g": [i for i, n in enumerate(sizes) for _ in range(n)]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parts = splits.split(df, "g")
        splits.extend(parts, df[:0], "g")
    assert len(caught) == far
    if far:
        assert "train 40% instead of 80%" in str(caught[0].message)


def test_extend_warns_only_about_requested_fractions():
    parts = splits.split(_dimers(PAIRS), "system")
    conformers = _dimers(PAIRS, [1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        splits.extend(parts, conformers, "system")
        splits.extend(parts, conformers, "system", splits.DEFAULT_FRACTIONS, of="total")
    with pytest.warns(UserWarning, match="test 11% instead of 50%"):
        splits.extend(parts, conformers, "system", {"train": 0.5, "test": 0.5})


def test_example_script_runs(tmp_path):
    repo = Path(__file__).parents[1]
    subprocess.run(
        [sys.executable, repo / "examples" / "qca" / "split" / "main.py"],
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": str(repo / "src")},
        check=True,
    )
    parts = qt.read_split(tmp_path / "data_qca" / "split")
    assert {name: len(part) for name, part in parts.items()} == {
        "train": 124,
        "test": 20,
    }


def test_small_groups_are_shared_between_val_and_test():
    """Test must not take every group that is small enough for val."""
    for sizes in ([100, 1, 1], [1, 100, 1], [50, 50, 1, 1], [5, 1, 1, 1]):
        names = [f"g{i}" for i, n in enumerate(sizes) for _ in range(n)]
        df = pd.DataFrame({"system_id": names})
        for seed in range(5):
            parts = splits.split(df, "system_id", seed=seed)
            assert len(parts["train"]) >= 0.7 * len(df) or len(sizes) == 4
            assert all(len(part) for part in parts.values())


def test_fragment_rows_of_an_entry_can_be_reordered():
    pairs = [("CH3", "OH"), ("CH3", "H"), ("NH2", "OH")]
    fragments = _dimers(PAIRS[:6]).merge(
        pd.DataFrame(pairs, columns=["Frag1", "Frag2"]), how="cross"
    )
    fragments["Frag2_indices"] = [[len(name)] for name in fragments["Frag2"]]
    parts = splits.split(fragments, "entry")
    assert _sizes(splits.extend(parts, fragments[::-1], "entry")) == _sizes(parts)


@pytest.mark.parametrize(
    "column, value",
    [("TQA", 1), ("Frag2_indices", [4]), ("molecular_multiplicity", 2)],
)
def test_changed_later_rows_of_an_entry_are_rejected(column, value):
    fragments = pd.concat([_dimers(PAIRS[:6])] * 2, ignore_index=True).assign(
        molecular_multiplicity=1, Frag2_indices=[[3]] * 12
    )
    parts = splits.split(fragments, "entry")
    assert _sizes(splits.extend(parts, fragments, "entry")) == _sizes(parts)
    changed = fragments.copy()
    changed.at[11, column] = value
    with pytest.raises(ValueError, match=f"another {column}"):
        splits.extend(parts, changed, "entry")
    with pytest.raises(ValueError, match="another number of rows"):
        splits.extend(parts, fragments[:-1], "entry")


def test_drop_groups_removes_a_benchmark():
    kept = splits.drop_groups(_dimers(PAIRS, range(2)), _dimers(PAIRS[:5]), "system")
    assert len(kept) == 2 * (len(PAIRS) - 5)


def test_too_little_data_raises():
    with pytest.raises(ValueError, match="at least 3 system groups"):
        splits.split(_dimers(PAIRS[:2], range(5)), "system")
    with pytest.raises(ValueError, match="of must be"):
        splits.extend({"train": _dimers(PAIRS)}, _dimers(PAIRS), "system", of="all")
    with pytest.raises(ValueError, match="existing must hold"):
        splits.extend({}, _dimers(PAIRS), "system")

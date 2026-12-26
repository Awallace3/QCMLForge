"""Rebuild the splinter SAPT(PBE0)-D4(I) F-SAPT training files from QCArchive.

    python scripts/build_splinter_fsapt.py fetch raw_records --workers 8
    python scripts/build_splinter_fsapt.py label raw_records data_fsapt \\
        --test-ids 225K_saptpbe0-d4_totals_test.pkl --workers 8

`fetch` only reads the server named by QCF_URL (with QCF_USERNAME and
QCF_PASSWORD). Rerun it to resume; delete a chunk to pick up records that
finished after it was saved.

`label` needs psi4. It cuts every dimer into functional groups and writes one
row per fragment pair, plus the whole dimer, for `ds_root="data_fsapt"`,
`ds_spec_type="qca"` and `ds_type="fsapt_energies"`. No new QM is needed, and
other partitions can be made from the same records.

`label` divides the dimers into train, val and test with `qcmlforge.splits`.
`--test-ids` fixes the test dimers, so that finetuning does not train on what
the totals model is tested on. If `data_fsapt` already has a split, only the new
records are labeled and added to it: no dimer moves, and new ones go to train
unless they are in `--test-ids` or `--splitter` puts them with a held-out group.
Pass the same options each time.

This replaces `90K_fsaptpbe0-d4_fsapt_{train,test}.pkl`, whose fragments
overlap and lack half of the induction energy. The two specifications differ
only in the SCF guess and share no dimers. `... PRE PR` has other dispersion
parameters and unscaled induction, so do not add it.
"""

import argparse
import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import qcelemental as qcel

from qcmlforge import qca_training as qt
from qcmlforge import splits

DATASET = ("singlepoint", 154)
SPECIFICATIONS = (
    "fsapt(pbe0)-d4(i)/aug-cc-pv(d+d)z",
    "fsapt(pbe0)-d4(i)/aug-cc-pv(d+d)z sad",
)
CHUNK = 500


def _dataset():
    from qcmlforge.qca_datasets import get_client

    return get_client().get_dataset_by_id(DATASET[1])


def fetch_chunks(chunks: list[tuple[int, list[str]]], out: Path) -> int:
    """Save the F-SAPT arrays and geometry of each chunk's complete records."""
    dataset, count = _dataset(), 0
    for number, names in chunks:
        path = out / f"{number:04d}.pkl"
        if path.exists():
            continue
        molecules = {e.name: e.molecule for e in dataset.iterate_entries(names)}
        rows = {}
        for name, spec, record in dataset.iterate_records(
            names, list(SPECIFICATIONS), status=["complete"]
        ):
            molecule = molecules[name]
            rows[name, spec] = {
                "props": {
                    key: np.asarray(value) if np.size(value) > 1 else np.ravel(value)[0]
                    for key, value in record.properties.items()
                    if key.startswith(("fsapt", "sapt")) and np.size(value)
                },
                "Z": np.asarray(molecule.atomic_numbers),
                "R": np.asarray(molecule.geometry),
                "fragments": [np.asarray(atoms) for atoms in molecule.fragments],
                "q": list(molecule.fragment_charges),
                "mult": list(molecule.fragment_multiplicities),
            }
        partial_path = path.with_suffix(".tmp")
        partial_path.write_bytes(pickle.dumps(rows))
        partial_path.rename(path)
        count += len(rows)
    return count


def fetch(args: argparse.Namespace) -> None:
    args.records.mkdir(parents=True, exist_ok=True)
    names = sorted(_dataset().entry_names)
    # Shuffled so that any finished subset is a fair sample of the dimers.
    random.Random(DATASET[1]).shuffle(names)
    chunks = [
        (i // CHUNK, names[i : i + CHUNK]) for i in range(0, len(names), CHUNK)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = [chunks[i :: args.workers] for i in range(args.workers)]
        total = sum(pool.map(partial(fetch_chunks, out=args.records), parts))
    print(f"Fetched {total} records")


def _molecule(row: dict) -> qcel.models.Molecule:
    return qcel.models.Molecule(
        symbols=[qcel.periodictable.to_E(z) for z in row["Z"]],
        geometry=row["R"],
        fragments=row["fragments"],
        fragment_charges=row["q"],
        fragment_multiplicities=row["mult"],
        fix_com=True,
        fix_orientation=True,
    )


def label_chunk(path: Path, have: frozenset = frozenset()) -> pd.DataFrame:
    """Fragment-pair rows of one fetched chunk, without the entries in `have`."""
    rows = pickle.loads(path.read_bytes())
    frames = []
    for spec in SPECIFICATIONS:
        records = {
            name: SimpleNamespace(molecule=_molecule(row), properties=row["props"])
            for (name, row_spec), row in rows.items()
            if row_spec == spec and name not in have
        }
        if not records:
            continue
        dataset = SimpleNamespace(
            name=path.name,
            specification_names=[spec],
            iterate_records=lambda records=records, **_: (
                (name, spec, record) for name, record in records.items()
            ),
        )
        try:
            frames.append(
                qt.fsapt_fragments(dataset, spec, qt.functional_group_fragments)
            )
        except qt.PartitionError as error:
            print(f"Skipped {path.name}, {spec}: {error}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fixed_test(test_ids: set, splitter: str) -> splits.Splitter:
    """A splitter with exactly `test_ids` in test; `splitter` divides the rest."""
    divide = splits.by_group(splitter)

    def assign(df, fractions, existing, seed):
        test = df["entry_name"].isin(test_ids).to_numpy()
        labels = np.full(len(df), "test", dtype=object)
        others = {name: part for name, part in existing.items() if name != "test"}
        shares = {name: f for name, f in fractions.items() if name != "test"}
        shares = {name: f / sum(shares.values()) for name, f in shares.items()}
        labels[~test] = divide(df[~test], shares, others, seed)
        return labels

    return assign


def add_to_split(
    df: pd.DataFrame, parts: splits.Splits, splitter: str, test_ids: set | None
) -> splits.Splits:
    """Split `df` if there are no `parts` yet, else add it to them."""
    if test_ids is None:
        rule, fractions = splitter, splits.DEFAULT_FRACTIONS
    else:
        # The test set is given, so its share is too.
        rule = fixed_test(test_ids, splitter)
        entries = df["entry_name"].drop_duplicates()
        test = entries.isin(test_ids).mean()
        fractions = {"train": 0.9 * (1 - test), "val": 0.1 * (1 - test), "test": test}
    if parts:
        return splits.extend(parts, df, rule)
    return splits.split(df, rule, fractions)


def label(args: argparse.Namespace) -> None:
    try:
        parts = qt.read_split(args.root, "fsapt")
    except FileNotFoundError:
        parts = {}
    have = frozenset(name for part in parts.values() for name in part["entry_name"])
    paths = sorted(args.records.glob("[0-9]*.pkl"))
    with ProcessPoolExecutor(args.workers) as pool:
        frames = pool.map(partial(label_chunk, have=have), paths)
        df = pd.concat([pd.DataFrame(), *frames], ignore_index=True)
    if df.empty:
        print("No new records to label")
        return
    # Rows in one order whatever the chunks, so that the split is reproducible.
    df = df.sort_values("entry_name", kind="stable", ignore_index=True)
    test_ids = set(pd.read_pickle(args.test_ids)["id"]) if args.test_ids else None
    parts = add_to_split(df, parts, args.splitter, test_ids)
    qt.write_fsapt_fragments(**parts, root=args.root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    for command in (fetch, label):
        sub = commands.add_parser(command.__name__)
        sub.add_argument("records", type=Path, help="folder of fetched records")
        sub.add_argument("--workers", type=int, default=4)
        sub.set_defaults(run=command)
    sub.add_argument("root", type=Path, help="ds_root for training")
    sub.add_argument(
        "--test-ids",
        type=Path,
        help="pickle whose `id` column lists the test dimers",
    )
    sub.add_argument(
        "--splitter",
        choices=["entry", "system", "monomer"],
        default="entry",
        help="what to keep in one split; see qcmlforge.splits",
    )
    arguments = parser.parse_args()
    arguments.run(arguments)

"""Rebuild the splinter SAPT(PBE0)-D4(I) F-SAPT training files from QCArchive.

    python scripts/build_splinter_fsapt.py fetch raw_records --workers 8
    python scripts/build_splinter_fsapt.py label raw_records data_fsapt \\
        --test-ids 225K_saptpbe0-d4_totals_test.pkl --workers 8

`fetch` only reads the server named by QCF_ADDRESS (with QCF_USERNAME and
QCF_PASSWORD) and can be rerun to resume. `label` needs psi4. It cuts every
dimer into functional groups and writes one row per fragment pair, plus the
whole dimer, for `ds_root="data_fsapt"`, `ds_spec_type="qca"` and
`ds_type="fsapt_energies"`. No new QM is needed, and other partitions can be
made from the same records.

This replaces `90K_fsaptpbe0-d4_fsapt_{train,test}.pkl`, whose fragments
overlap and lack half of the induction energy. The two specifications differ
only in the SCF guess and share no dimers. `... PRE PR` has other dispersion
parameters and unscaled induction, so do not add it.
"""

import argparse
import os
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

DATASET = ("singlepoint", 154)
SPECIFICATIONS = (
    "fsapt(pbe0)-d4(i)/aug-cc-pv(d+d)z",
    "fsapt(pbe0)-d4(i)/aug-cc-pv(d+d)z sad",
)
CHUNK = 500


def _dataset():
    from qcportal import PortalClient

    client = PortalClient(
        os.environ["QCF_ADDRESS"],
        username=os.environ.get("QCF_USERNAME"),
        password=os.environ.get("QCF_PASSWORD"),
        verify=False,
    )
    return client.get_dataset_by_id(DATASET[1])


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


def label_chunk(path: Path) -> pd.DataFrame:
    """Fragment-pair rows of one fetched chunk."""
    rows = pickle.loads(path.read_bytes())
    frames = []
    for spec in SPECIFICATIONS:
        records = {
            name: SimpleNamespace(molecule=_molecule(row), properties=row["props"])
            for (name, row_spec), row in rows.items()
            if row_spec == spec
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
        fragments = {
            name: qt.functional_group_fragments(record.molecule)
            for name, record in records.items()
        }
        frames.append(qt.fsapt_fragments(dataset, spec, fragments))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def label(args: argparse.Namespace) -> None:
    paths = sorted(args.records.glob("[0-9]*.pkl"))
    with ProcessPoolExecutor(args.workers) as pool:
        df = pd.concat(pool.map(label_chunk, paths), ignore_index=True)
    if args.test_ids:
        test = df["entry_name"].isin(set(pd.read_pickle(args.test_ids)["id"]))
        split = df[~test], df[test]
    else:
        split = qt.split_by_entry(df)
    qt.write_fsapt_fragments(*split, args.root)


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
        help="pickle whose `id` column lists the test dimers; the rest is train",
    )
    arguments = parser.parse_args()
    arguments.run(arguments)

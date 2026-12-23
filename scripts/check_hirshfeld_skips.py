"""Find raw monomer files whose processed Hirshfeld datasets are misaligned.

    python scripts/check_hirshfeld_skips.py data_dir/raw/monomers_ap3_spec_*.pkl

`load_monomer_dataset` used to build every monomer as a singlet, skip the ones
that failed without a message, and leave their volume ratios and valence widths
in place, so every later monomer got the values of an earlier row. This applies
that rule to each raw file and reports the ones it affected. It only reads.

Processed datasets built from an AFFECTED file with its Hirshfeld columns need
rebuilding, unless they were built with a max_size no larger than the reported
row. Rows count from 0 after dropping those without Hirshfeld values, as the
loader does. Which monomers fail can depend on the qcelemental version, so use
the version that built the dataset if you can.

Exits with 1 if any file is affected.
"""

import argparse
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from apnet_pt.util import monomerdata_to_qcel

HIRSHFELD_COLUMNS = ["volume ratios", "valence widths"]


def singlet_error(row: tuple) -> str | None:
    """Why the old loader skipped this ``(R, Z, TQ)`` row, or None if it did not."""
    R, Z, total_charge = row
    try:
        monomerdata_to_qcel(R, Z, total_charge / np.sum(Z > 0))
    except Exception as error:
        return type(error).__name__
    return None


def check_file(path: Path, workers: int) -> bool:
    """Print a verdict for one raw file and return whether it is affected."""
    df = pd.read_pickle(path)
    if not set(HIRSHFELD_COLUMNS) <= set(df.columns):
        print(f"{path}: ok, no Hirshfeld columns")
        return False
    df = df.dropna(subset=HIRSHFELD_COLUMNS)
    rows = zip(df["R"], df["Z"], df["TQ"])
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            errors = list(pool.map(singlet_error, rows, chunksize=500))
    else:
        errors = [singlet_error(row) for row in rows]

    skipped = [i for i, error in enumerate(errors) if error]
    if not skipped:
        print(f"{path}: ok, no monomers skipped out of {len(df)}")
        return False
    counts = f"{len(skipped)} of {len(df)} monomers skipped, first at row {skipped[0]}"
    reasons = dict(Counter(error for error in errors if error))
    if skipped[0] == len(df) - len(skipped):
        print(f"{path}: ok, {counts}, but only at the end {reasons}")
        return False
    print(f"{path}: AFFECTED, {counts} {reasons}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw_files", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    affected = [path for path in args.raw_files if check_file(path, args.workers)]
    print(f"{len(affected)} of {len(args.raw_files)} files affected")
    return int(bool(affected))


if __name__ == "__main__":
    raise SystemExit(main())

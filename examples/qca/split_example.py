"""Ways to split a dataset and to extend a split. Needs no server and no PyTorch.

    python examples/qca/split_example.py --root data_split_example

The table has the columns of `qca_training.sapt_dimers`: 36 pairs of small
molecules at 4 separations each. Its energies are placeholders, so do not train
on it. docs/growing-datasets.md explains the options.
"""

import argparse
from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from qcmlforge import qca_training as qt
from qcmlforge import splits

LABELS = ["Total_aug", "Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"]
MOLECULES = {  # atomic numbers and coordinates in angstrom
    "water": ([8, 1, 1], [[0, 0, 0], [0.76, 0, 0.59], [-0.76, 0, 0.59]]),
    "ammonia": (
        [7, 1, 1, 1],
        [[0, 0, 0], [0.94, 0, 0.38], [-0.47, 0.81, 0.38], [-0.47, -0.81, 0.38]],
    ),
    "methane": (
        [6, 1, 1, 1, 1],
        [[0, 0, 0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63],
         [0.63, -0.63, -0.63]],
    ),
    "hf": ([9, 1], [[0, 0, 0], [0, 0, 0.92]]),
    "hcl": ([17, 1], [[0, 0, 0], [0, 0, 1.27]]),
    "co": ([6, 8], [[0, 0, 0], [0, 0, 1.13]]),
    "n2": ([7, 7], [[0, 0, 0], [0, 0, 1.10]]),
    "neon": ([10], [[0, 0, 0]]),
}


def example_dimers(separations) -> pd.DataFrame:
    rows = []
    for a, b in combinations_with_replacement(MOLECULES, 2):
        for z in separations:
            (za, ra), (zb, rb) = MOLECULES[a], MOLECULES[b]
            row = {"entry_name": f"{a}-{b}-{z}", "spec_name": "example"}
            row |= {"ZA": np.array(za), "RA": np.array(ra, dtype=float), "TQA": 0}
            row |= {"ZB": np.array(zb), "RB": np.array(rb) + [0, 0, z], "TQB": 0}
            rows.append(row | dict.fromkeys(LABELS, 0.0))
    return pd.DataFrame(rows)


def number_of_atoms(df: pd.DataFrame) -> pd.Series:
    return df["ZA"].map(len) + df["ZB"].map(len)


def largest_to_test(df, fractions, existing, seed):
    """Your own splitter: name the split of each row."""
    rank = number_of_atoms(df).rank(method="first", pct=True)
    return np.where(rank > 1 - fractions["test"], "test", "train")


def main(root: str) -> None:
    df = example_dimers([3.0, 3.5, 4.0, 5.0])

    print("\n### Built-in rules, 80/10/10 by default")
    # Holding out one of 8 molecules already takes 8 of the 36 systems, so
    # "monomer" cannot come close to 10% here, and warns.
    for rule in ("entry", "system", "monomer"):
        print(f"{rule}: ", end="")
        parts = splits.split(df, rule)
        shared = splits.shared_groups(parts["train"], parts["test"], "system")
        print(f"  systems in both train and test: {len(shared)}")

    print("\n### Train/test only, with other fractions")
    splits.split(df, "system", {"train": 0.7, "test": 0.3})

    print("\n### Another seed draws other systems")
    for seed in (0, 1):
        parts = splits.split(df, "system", seed=seed)
        print("  test:", sorted({key for key, in splits.group_keys(parts["test"], "system")}))

    print("\n### Your own function")
    splits.split(df, largest_to_test, {"train": 0.8, "test": 0.2})

    print("\n### Your own groups: dimers of one size stay together")
    splits.split(df, splits.by_group(number_of_atoms), {"train": 0.8, "test": 0.2})

    print("\n### Write a split for training, then add data to it")
    first = df[~df["entry_name"].str.contains("neon")]
    qt.write_dimers(**splits.split(first, "system"), root=root)
    parts = qt.read_split(root)
    new = pd.concat([df, example_dimers([6.0])], ignore_index=True)
    shares = {"train": 0.7, "val": 0.15, "test": 0.15}
    print("New systems to train; new separations follow their system:")
    extended = splits.extend(parts, new, "system")
    print("New systems divided too:")
    splits.extend(parts, new, "system", shares)
    print("New systems wherever the whole dataset is short:")
    splits.extend(parts, new, "system", shares, of="total")
    qt.write_dimers(**extended, root=root)
    test = extended["test"]
    print(f"Original test rows: {(test['round'] == 0).sum()} of {len(test)}")

    print("\n### Give a related table the same split")
    fragments = pd.concat([df, df], ignore_index=True)  # stands in for F-SAPT rows
    matching = splits.split_like(fragments, extended, "system")
    print({name: len(part) for name, part in matching.items()})

    print("\n### Keep a benchmark out of every split")
    splits.drop_groups(df, df[df["entry_name"].str.startswith("water-water")], "system")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="directory for raw/*.pkl")
    main(parser.parse_args().root)

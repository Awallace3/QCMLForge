"""Task: split a dataset in different ways, then add data to a split.

Edit the settings at the top of main(), then run. This needs no server and no
PyTorch:

    python examples/qca/split/main.py

The table is made up and has only the columns that splitting uses. For real data
use the output of qca_training.sapt_dimers. docs/growing-datasets.md has the
details.
"""

from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from qcmlforge import qca_training as qt
from qcmlforge import splits


def number_of_atoms(df):
    return df["ZA"].map(len) + df["ZB"].map(len)


def largest_to_test(df, fractions, existing, seed):
    """Your own splitter: return the name of a split for each row."""
    rank = number_of_atoms(df).rank(method="first", pct=True)
    return np.where(rank > 1 - fractions["test"], "test", "train")


def main():
    root = "data_qca/split"  # the files go to data_qca/split/raw
    seed = 42
    train_val_test = {"train": 0.8, "val": 0.1, "test": 0.1}  # must add up to 1
    train_test = {"train": 0.8, "test": 0.2}
    distances = [3.0, 3.5, 4.0, 5.0]
    molecules = {  # atomic numbers
        "water": [8, 1, 1],
        "ammonia": [7, 1, 1, 1],
        "methane": [6, 1, 1, 1, 1],
        "hf": [9, 1],
        "hcl": [17, 1],
        "co": [6, 8],
        "n2": [7, 7],
        "neon": [10],
    }

    rows = []
    for a, b in combinations_with_replacement(molecules, 2):
        for distance in distances:
            name = f"{a}-{b}-{distance}"
            row = {"entry_name": name, "ZA": molecules[a], "ZB": molecules[b]}
            rows.append(row | {"TQA": 0, "TQB": 0})
    df = pd.DataFrame(rows)
    print(f"{len(df)} dimers of {len(df) // len(distances)} systems")

    print("\n### 1. Random entries: distances of one system get separated")
    parts = splits.split(df, "entry", train_val_test, seed)
    shared = splits.shared_groups(parts["train"], parts["test"], "system")
    print(f"{len(shared)} systems are in both train and test")

    print("\n### 2. Whole systems")
    parts = splits.split(df, "system", train_val_test, seed)
    shared = splits.shared_groups(parts["train"], parts["test"], "system")
    print(f"{len(shared)} systems are in both train and test")

    print("\n### 3. Whole systems, another seed")
    splits.split(df, "system", train_val_test, seed=1)

    print("\n### 4. Unseen monomers: 8 molecules are too few for 10%, so it warns")
    splits.split(df, "monomer", train_val_test, seed)

    print("\n### 5. Train and test only")
    splits.split(df, "system", train_test, seed)

    print("\n### 6. Your own function")
    splits.split(df, largest_to_test, train_test, seed)

    print("\n### 7. Your own groups: dimers of one size stay together")
    splits.split(df, splits.by_group(number_of_atoms), train_test, seed)

    print("\n### 8. Write a split without neon, and train on it")
    is_new = df["entry_name"].str.contains("neon")
    parts = splits.split(df[~is_new], "system", train_test, seed)
    qt.write_dimers(**parts, root=root)

    print("\n### 9. Later: add the neon dimers, all to train")
    parts = qt.read_split(root)
    extended = splits.extend(parts, df[is_new], "system")
    qt.write_dimers(**extended, root=root)

    print("\n### 10. Or divide the new systems too")
    splits.extend(parts, df[is_new], "system", train_test, seed=seed)

    print("\n### 11. Or restore 70/30 over the whole dataset")
    larger_test = {"train": 0.7, "test": 0.3}
    splits.extend(parts, df[is_new], "system", larger_test, of="total", seed=seed)


if __name__ == "__main__":
    main()

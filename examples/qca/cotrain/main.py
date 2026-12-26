"""Task: prepare SAPT dimers for training together with total energies.

Edit the settings at the top of main(), then run:

    python examples/qca/cotrain/main.py

This ends with one batch and trains no model. docs/cotrain-datasets.md shows how
to combine it with total energies.
"""

import numpy as np
from qcfractal.snowflake import FractalSnowflake

from apnet_pt.pt_datasets.cotrain import MinimalDimerStore
from qcmlforge import qca_datasets as qd
from qcmlforge import qca_training as qt
from qcmlforge import splits


def main():
    root = "data_qca/cotrain"  # one folder per split goes here
    basis = "sto-3g"
    workers = 16
    fractions = {"train": 0.5, "test": 0.5}  # with more data: train, val and test
    seed = 42
    max_dimers = 32  # per batch

    # A temporary local server. For a real one, use client = qd.get_client().
    snowflake = FractalSnowflake(compute_workers=workers)
    client = snowflake.client()

    print("\n### 1. Compute")
    qd.saptdft_singlepoint_example(client, basis=basis)
    snowflake.await_results()

    print("\n### 2. Collect, split and write")
    ds = client.get_dataset("singlepoint", "Example: SAPT(PBE0) (S22)")
    dimers = qt.sapt_dimers(ds, f"saptdft_dhf/{basis}")
    parts = splits.split(dimers, "system", fractions, seed)
    qt.write_cotrain_dimers(**parts, root=root)
    snowflake.stop()

    print("\n### 3. Load a batch")
    store = MinimalDimerStore(root, "train")
    batches = store.pack_ids(np.arange(len(store)), max_dimers=max_dimers)
    graph, is_b, charge_a, targets, _ = store.batch_continuous_cpu(batches[0])
    print("Atomic numbers:", graph["z"])
    print("Coordinates (angstrom):", graph["R"])
    print("Atom belongs to monomer B:", is_b)
    print("Charge of monomer A:", charge_a)
    print("Labels (elst, exch, ind, disp in kcal/mol):", targets)


if __name__ == "__main__":
    main()

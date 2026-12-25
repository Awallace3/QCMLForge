"""Load SAPT dimers written by examples/qca/collect/main.py for co-training.

Edit the settings at the top of main(), then run in the qcml environment:

    python examples/qca/cotrain/main.py

This prints one batch and trains no model. docs/cotrain-datasets.md shows how to
train on it together with total energies.
"""

import numpy as np

from apnet_pt.pt_datasets.cotrain import MinimalDimerStore


def main():
    root = "data_qca/cotrain"  # as in collect/main.py
    split = "train"
    max_dimers = 32  # per batch

    store = MinimalDimerStore(root, split)
    print(f"{len(store)} dimers in {split}")

    batches = store.pack_ids(np.arange(len(store)), max_dimers=max_dimers)
    graph, is_b, charge_a, targets, _ = store.batch_continuous_cpu(batches[0])

    print("\n### Model input, by shape")
    for name, value in graph.items():
        print(name, getattr(value, "shape", value))  # some are plain numbers

    print("\n### Labels: elst, exch, ind, disp in kcal/mol")
    print(targets)

    print("\n### Which atoms belong to monomer B, and the charge of monomer A")
    print(is_b)
    print(charge_a)


if __name__ == "__main__":
    main()

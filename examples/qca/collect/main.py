"""Compute three small datasets, split them, and write the training files.

Edit the settings at the top of main(), then run in the qcml-qca environment
(the F-SAPT partition needs psi4):

    python examples/qca/collect/main.py

Then train on the files with examples/qca/train/main.py, or load them for
co-training with examples/qca/cotrain/main.py.
"""

from qcfractal.snowflake import FractalSnowflake

from qcmlforge import qca_datasets as qd
from qcmlforge import qca_training as qt
from qcmlforge import splits


def main():
    root = "data_qca"  # the training files go to data_qca/
    basis = "sto-3g"
    workers = 16
    seed = 42  # another seed puts other systems in each split
    fractions = {"train": 0.8, "val": 0.1, "test": 0.1}
    half = {"train": 0.5, "test": 0.5}  # for the datasets with only two dimers

    # A temporary local server. For a real one, use client = qd.get_client().
    snowflake = FractalSnowflake(compute_workers=workers)
    client = snowflake.client()
    qd.mbis_monomer_example(client, basis=basis)
    qd.saptdft_singlepoint_example(client, basis=basis)
    qd.fsapt_example(client, basis=basis)
    snowflake.await_results()

    print("\n### 1. MBIS multipoles of monomers, for the atomic model")
    ds = client.get_dataset("singlepoint", "Example: HF MBIS multipoles (monomers)")
    monomers = qt.mbis_monomers(ds, f"hf/{basis} MBIS")
    parts = splits.split(monomers, "system", fractions, seed)
    qt.write_monomers(**parts, root=root)

    print("\n### 2. SAPT components of dimers, for the pairwise model")
    ds = client.get_dataset("singlepoint", "Example: SAPT(PBE0) (S22)")
    dimers = qt.sapt_dimers(ds, f"saptdft_dhf/{basis}")
    parts = splits.split(dimers, "system", half, seed)
    qt.write_dimers(**parts, root=root)
    # The same dimers as NumPy files, for joint training with total energies.
    qt.write_cotrain_dimers(**parts, root=f"{root}/cotrain")
    print(dimers[["entry_name", "Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"]])

    print("\n### 3. F-SAPT fragment pairs, for finetuning")
    ds = client.get_dataset("singlepoint", "Example: F-SAPT0 (ethanol dimers)")
    fragments = qt.fsapt_fragments(ds, f"fisapt0/{basis}")
    parts = splits.split(fragments, "system", half, seed)
    qt.write_fsapt_fragments(**parts, root=root)
    print(fragments[["entry_name", "Frag1", "Frag2", "F-Total"]])

    snowflake.stop()


if __name__ == "__main__":
    main()

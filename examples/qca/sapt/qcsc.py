"""Task: save SAPT results as QCSchema files, and make a training set from a folder
of such files.

Edit the settings at the top of main(), then run:

    python examples/qca/sapt/qcsc.py

If you already have a folder of QCSchema results, for example from QCEngine, you
need no QCArchive: set `folder` to it and delete the server lines and steps 1, 2
and 5.
"""

from qcfractal.snowflake import FractalSnowflake
from qcportal.dataset_models import create_dataset_view, load_dataset_view

from qcmlforge import qca_datasets as qd
from qcmlforge import qca_training as qt
from qcmlforge import qcschema, splits


def main():
    data_dir = "data_dir"  # results go to data_dir/<dataset name>/*.json
    root = "data_qca/sapt_qcsc"  # training files go here
    basis = "sto-3g"
    workers = 16
    fractions = {"train": 0.5, "test": 0.5}  # with more data: train, val and test
    seed = 42

    # A temporary local server. For a real one, use client = qd.get_client().
    snowflake = FractalSnowflake(compute_workers=workers)
    client = snowflake.client()

    print("\n### 1. Compute")
    qd.saptdft_singlepoint_example(client, basis=basis)
    snowflake.await_results()
    ds = client.get_dataset("singlepoint", "Example: SAPT(PBE0) (S22)")

    print("\n### 2. Save")
    folder = qcschema.save_dataset(ds, data_dir, f"saptdft_dhf/{basis}")
    # Or as one file in QCArchive's own format, which keeps all specifications.
    create_dataset_view(
        client, ds.id, f"{folder}.sqlite", include=["**"], overwrite=True
    )
    snowflake.stop()

    print("\n### 3. Read the folder")
    ds = qcschema.load_folder(folder)
    print("Specifications:", ds.specification_names)
    dimers = qt.sapt_dimers(ds, ds.specification_names[0])
    print(dimers[["entry_name", "Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"]])

    print("\n### 4. Split and write; then train as in sapt/main.py, step 3")
    parts = splits.split(dimers, "system", fractions, seed)
    qt.write_dimers(**parts, root=root)

    print("\n### 5. The QCArchive file is read like a dataset on a server")
    ds = load_dataset_view(f"{folder}.sqlite")
    dimers = qt.sapt_dimers(ds, f"saptdft_dhf/{basis}")
    print(dimers[["entry_name", "Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"]])


if __name__ == "__main__":
    main()

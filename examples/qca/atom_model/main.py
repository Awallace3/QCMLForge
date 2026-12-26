"""Task: train an atomic multipole model on MBIS charges, dipoles and quadrupoles.

Edit the settings at the top of main(), then run:

    python examples/qca/atom_model/main.py

Nine small monomers are far too few for a useful model.
"""

from qcfractal.snowflake import FractalSnowflake

from apnet_pt.AtomModels.ap2_atom_model import AtomModel
from qcmlforge import qca_datasets as qd
from qcmlforge import qca_training as qt
from qcmlforge import splits


def main():
    root = "data_qca/atom_model"  # training files and the model go here
    basis = "sto-3g"
    workers = 16
    fractions = {"train": 0.8, "val": 0.1, "test": 0.1}
    seed = 42
    epochs = 5

    # A temporary local server. For a real one, use client = qd.get_client().
    snowflake = FractalSnowflake(compute_workers=workers)
    client = snowflake.client()

    print("\n### 1. Compute")
    qd.mbis_monomer_example(client, basis=basis)
    snowflake.await_results()

    print("\n### 2. Collect, split and write")
    ds = client.get_dataset("singlepoint", "Example: HF MBIS multipoles (monomers)")
    monomers = qt.mbis_monomers(ds, f"hf/{basis} MBIS")
    parts = splits.split(monomers, "system", fractions, seed)
    qt.write_monomers(**parts, root=root)
    snowflake.stop()

    print("\n### 3. Train")
    model = AtomModel(ds_root=root, ds_spec_type="qca", ignore_database_null=False)
    # To start from published weights: model.set_pretrained_model(model_id=0)
    model.train(
        n_epochs=epochs, batch_size=4, model_path=f"{root}/am.pt", skip_compile=True
    )


if __name__ == "__main__":
    main()

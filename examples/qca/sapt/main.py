"""Task: train AP-Net2 on SAPT components of dimers.

Edit the settings at the top of main(), then run:

    python examples/qca/sapt/main.py

Two dimers are far too few for a useful model.
"""

from qcfractal.snowflake import FractalSnowflake

from apnet_pt.AtomModels.ap2_atom_model import AtomModel
from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model
from qcmlforge import qca_datasets as qd
from qcmlforge import qca_training as qt
from qcmlforge import splits


def main():
    root = "data_qca/sapt"  # training files and the model go here
    basis = "sto-3g"
    workers = 16
    fractions = {"train": 0.5, "test": 0.5}  # with more data: train, val and test
    seed = 42
    epochs = 5

    # A temporary local server. For a real one, use client = qd.get_client().
    snowflake = FractalSnowflake(compute_workers=workers)
    client = snowflake.client()

    print("\n### 1. Compute")
    qd.saptdft_singlepoint_example(client, basis=basis)
    snowflake.await_results()

    print("\n### 2. Collect, split and write")
    ds = client.get_dataset("singlepoint", "Example: SAPT(PBE0) (S22)")
    dimers = qt.sapt_dimers(ds, f"saptdft_dhf/{basis}")
    print(dimers[["entry_name", "Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"]])
    parts = splits.split(dimers, "system", fractions, seed)
    qt.write_dimers(**parts, root=root)
    snowflake.stop()

    print("\n### 3. Train")
    atom_model = AtomModel().set_pretrained_model(model_id=0)  # published weights
    model = APNet2_AM_Model(
        atom_model=atom_model.model,
        ds_root=root,
        ds_spec_type="qca",
        ignore_database_null=False,
        ds_skip_compile=True,
    )
    train_set, test_set = model.dataset  # PyTorch datasets, one graph per dimer
    print("One dimer:", train_set[0])
    print("Its labels (elst, exch, ind, disp in kcal/mol):", train_set[0].y)
    model.train(
        n_epochs=epochs,
        lr=5e-4,
        model_path=f"{root}/ap2.pt",
        skip_compile=True,
        dataloader_num_workers=0,
        pretrain_test_loss=False,  # save an epoch even if none beats the start
    )


if __name__ == "__main__":
    main()

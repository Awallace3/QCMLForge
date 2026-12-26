"""Task: finetune AP-Net2 on F-SAPT energies between functional groups.

Edit the settings at the top of main(), then run:

    python examples/qca/fsapt/main.py

Two dimers are far too few for a useful model.
"""

from qcfractal.snowflake import FractalSnowflake

from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model
from qcmlforge import qca_datasets as qd
from qcmlforge import qca_training as qt
from qcmlforge import splits


def main():
    root = "data_qca/fsapt"  # training files and the model go here
    basis = "sto-3g"
    workers = 16
    fractions = {"train": 0.5, "test": 0.5}  # with more data: train, val and test
    seed = 42
    epochs = 5

    # A temporary local server. For a real one, use client = qd.get_client().
    snowflake = FractalSnowflake(compute_workers=workers)
    client = snowflake.client()

    print("\n### 1. Compute")
    qd.fsapt_example(client, basis=basis)
    snowflake.await_results()

    print("\n### 2. Collect, split and write")
    ds = client.get_dataset("singlepoint", "Example: F-SAPT0 (ethanol dimers)")
    fragments = qt.fsapt_fragments(ds, f"fisapt0/{basis}")
    print(fragments[["entry_name", "Frag1", "Frag2", "F-Total"]])
    parts = splits.split(fragments, "system", fractions, seed)
    qt.write_fsapt_fragments(**parts, root=root)
    snowflake.stop()

    print("\n### 3. Finetune")
    model = APNet2_AM_Model(
        ds_root=root,
        ds_spec_type="qca",
        ds_type="fsapt_energies",
        ignore_database_null=False,
        ds_skip_compile=True,
    )
    model.set_pretrained_model(model_id=1)  # published weights, members 1 to 4
    model.freeze_parameters_except_readouts()
    model.train(
        n_epochs=epochs,
        lr=5e-5,
        model_path=f"{root}/ap2_fsapt.pt",
        skip_compile=True,
        dataloader_num_workers=0,
        pretrain_test_loss=False,  # save an epoch even if none beats the start
    )


if __name__ == "__main__":
    main()

"""Train on the files written by examples/qca/collect/main.py.

Edit the settings at the top of main(), then run in the qcml environment:

    python examples/qca/train/main.py

The datasets hold a handful of molecules, so this shows the data path and says
nothing about accuracy.
"""

from apnet_pt.AtomModels.ap2_atom_model import AtomModel
from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model


def main():
    root = "data_qca"  # as in collect/main.py
    epochs = 5

    print("\n### 1. AtomModel on MBIS multipoles")
    atom = AtomModel(ds_root=root, ds_spec_type="qca", ignore_database_null=False)
    # To start from published weights: atom.set_pretrained_model(model_id=0)
    atom.train(
        n_epochs=epochs, batch_size=4, model_path=f"{root}/am.pt", skip_compile=True
    )
    atom.set_pretrained_model(model_path=f"{root}/am.pt")  # best epoch, not the last

    # pretrain_test_loss=False saves the best trained epoch even when it does not
    # beat the starting weights, so the next step always has a checkpoint.
    print("\n### 2. AP2 on SAPT components")
    ap2 = APNet2_AM_Model(
        atom_model=atom.model,
        ds_root=root,
        ds_spec_type="qca",
        ignore_database_null=False,
        ds_skip_compile=True,
    )
    ap2.train(
        n_epochs=epochs,
        lr=5e-4,
        model_path=f"{root}/ap2.pt",
        skip_compile=True,
        dataloader_num_workers=0,
        pretrain_test_loss=False,
    )

    print("\n### 3. AP2 finetuned on F-SAPT fragment pairs")
    finetuned = APNet2_AM_Model(
        pre_trained_model_path=f"{root}/ap2.pt",
        ds_root=root,
        ds_spec_type="qca",
        ds_type="fsapt_energies",
        ignore_database_null=False,
        ds_skip_compile=True,
    )
    finetuned.freeze_parameters_except_readouts()
    finetuned.train(
        n_epochs=epochs,
        lr=5e-5,
        model_path=f"{root}/ap2_fsapt.pt",
        skip_compile=True,
        dataloader_num_workers=0,
        pretrain_test_loss=False,
    )


if __name__ == "__main__":
    main()

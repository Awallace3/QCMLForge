"""Train on the files written by examples/qca/collect/main.py.

Edit the settings at the top of main(), then run in the qcml environment:

    python examples/qca/train/main.py

The datasets hold a handful of molecules, so this shows the data path and says
nothing about accuracy.
"""

from torch.utils.data import DataLoader

from apnet_pt.AtomModels.ap2_atom_model import AtomModel
from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model
from apnet_pt.pt_datasets.ap2_fused_ds import (
    ap2_fused_collate_update,
    ap2_fused_module_dataset,
)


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

    # An ordinary PyTorch dataset: one graph per dimer. The model would build the
    # same ones from ds_root and ds_spec_type, as in steps 1 and 3.
    print("\n### 2. AP2 on SAPT components")
    train_set = ap2_fused_module_dataset(
        root=root,
        spec_type="qca",
        split="train",
        atom_model=atom.model,
        skip_compile=True,
    )
    test_set = ap2_fused_module_dataset(
        root=root,
        spec_type="qca",
        split="test",
        atom_model=atom.model,
        skip_compile=True,
    )
    loader = DataLoader(train_set, batch_size=2, collate_fn=ap2_fused_collate_update)
    print("One dimer:", train_set[0])
    print("Its labels (elst, exch, ind, disp in kcal/mol):", train_set[0].y)
    print("One batch:", next(iter(loader)))

    # pretrain_test_loss=False saves the best trained epoch even when it does not
    # beat the starting weights, so the next step always has a checkpoint.
    ap2 = APNet2_AM_Model(atom_model=atom.model, dataset=[train_set, test_set])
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

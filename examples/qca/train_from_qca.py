"""Load the files written by training_data.py into PyTorch datasets and train.

    python examples/qca/train_from_qca.py --root data_qca

1. AtomModel on MBIS multipoles         -> <root>/am.pt
2. AP2 on SAPT components, using am.pt   -> <root>/ap2.pt
3. AP2 finetuned on F-SAPT fragments     -> <root>/ap2_fsapt.pt
4. The same SAPT dimers as a co-training batch (no model; see
   docs/cotrain-datasets.md)

Each step prints one sample of its PyTorch dataset and one collated batch. Step
2 builds the dataset and a batch by hand; steps 1 and 3 let the model do it.

The example datasets hold a handful of molecules, so this shows the data path
and says nothing about accuracy. --pretrained starts steps 1 and 3 from the
published weights (downloads need QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1).
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from apnet_pt.atomic_datasets import atomic_collate_update
from apnet_pt.AtomModels.ap2_atom_model import AtomModel
from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model
from apnet_pt.pt_datasets.ap2_fused_ds import (
    ap2_fused_collate_update,
    ap2_fused_module_dataset,
)
from apnet_pt.pt_datasets.ap3_fused_fsapt_ds import ap3_fused_fsapt_collate_update
from apnet_pt.pt_datasets.cotrain import MinimalDimerStore


def show(title: str, tensors) -> None:
    """Print the shape and dtype of every tensor in a sample or batch."""
    print(f"\n{title}")
    for name, value in sorted(dict(tensors).items()):
        if torch.is_tensor(value):
            print(f"  {name:16} {str(tuple(value.shape)):10} {value.dtype}")


def show_dataset(dataset, collate, batch_size: int = 2) -> None:
    """Print the first sample of `dataset` and its first batch."""
    show(f"dataset[0] of {len(dataset)}", dataset[0])
    samples = [dataset[i] for i in range(min(batch_size, len(dataset)))]
    show(f"batch of {len(samples)}", collate(samples))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    # The model builds its dataset from <root>/raw when given these options.
    from_files = dict(
        ds_root=str(root), ds_spec_type="qca", ignore_database_null=False
    )

    print("\n### 1. AtomModel on MBIS multipoles")
    atom = AtomModel(**from_files)
    show_dataset(atom.dataset, atomic_collate_update)
    if args.pretrained:
        atom.set_pretrained_model(model_id=0)
    atom.train(
        n_epochs=args.epochs,
        batch_size=4,
        model_path=str(root / "am.pt"),
        skip_compile=True,
    )

    # pretrain_test_loss=False saves the best trained epoch even when it does
    # not beat the starting weights, so the next step always has a checkpoint.
    train = dict(
        n_epochs=args.epochs,
        skip_compile=True,
        dataloader_num_workers=0,
        pretrain_test_loss=False,
    )

    print("\n### 2. AP2 on SAPT components")
    # An ordinary PyTorch dataset: one graph per dimer, built from
    # <root>/raw/dimers_qca_<split>.pkl and cached in <root>/processed.
    train_set, test_set = (
        ap2_fused_module_dataset(
            root=str(root),
            spec_type="qca",
            split=split,
            atom_model=atom.model,
            skip_compile=True,
        )
        for split in ("train", "test")
    )
    show_dataset(train_set, ap2_fused_collate_update)
    # Labels are [elst, exch, ind, disp] in kcal/mol.
    print("  y =", train_set[0].y.tolist())
    ap2 = APNet2_AM_Model(atom_model=atom.model, dataset=[train_set, test_set])
    ap2.train(model_path=str(root / "ap2.pt"), lr=5e-4, **train)

    print("\n### 3. AP2 finetuned on F-SAPT fragment pairs")
    finetuned = APNet2_AM_Model(
        pre_trained_model_path=str(root / "ap2.pt"),
        ds_type="fsapt_energies",
        ds_skip_compile=True,
        **from_files,
    )
    # As in step 2, plus the total energy as a fifth label and the atoms of each
    # fragment (frag1_ind, frag2_ind), counted from 0 within their monomer.
    show_dataset(finetuned.dataset[0], ap3_fused_fsapt_collate_update)
    if args.pretrained:
        # The published fused ensemble is members 1-4, of the older qcmlforge_v1
        # generation (see pretrained_models.FUSED_APNET2_WEIGHTS).
        finetuned.set_pretrained_model(model_id=1)
    finetuned.freeze_parameters_except_readouts()
    finetuned.train(model_path=str(root / "ap2_fsapt.pt"), lr=5e-5, **train)

    print("\n### 4. The SAPT dimers as a co-training batch")
    store = MinimalDimerStore(root / "cotrain", "train")
    ids = store.pack_ids(np.arange(len(store)))[0]
    graph, is_b, charge_a, targets, _ = store.batch_continuous_cpu(ids)
    show(f"graph of {len(ids)} of {len(store)} dimers (model input)", graph)
    show(
        "supervision", {"is_b": is_b, "charge_a": charge_a, "targets": targets}
    )


if __name__ == "__main__":
    main()

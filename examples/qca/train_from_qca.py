"""Train on the files written by training_data.py, in the qcml environment.

    python examples/qca/train_from_qca.py --root data_qca

1. AtomModel on MBIS multipoles         -> <root>/am.pt
2. AP2 on SAPT components, using am.pt   -> <root>/ap2.pt
3. AP2 finetuned on F-SAPT fragments     -> <root>/ap2_fsapt.pt

The example datasets hold a handful of molecules, so this shows the data path
and says nothing about accuracy. --pretrained starts steps 1 and 3 from the
published weights (downloads need QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1).
"""

import argparse
from pathlib import Path

from apnet_pt.AtomModels.ap2_atom_model import AtomModel
from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    dataset = dict(
        ds_root=str(root), ds_spec_type="qca", ignore_database_null=False
    )

    print("\n### 1. AtomModel on MBIS multipoles")
    atom = AtomModel(**dataset)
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
    ap2 = APNet2_AM_Model(atom_model=atom.model, ds_skip_compile=True, **dataset)
    ap2.train(model_path=str(root / "ap2.pt"), lr=5e-4, **train)

    print("\n### 3. AP2 finetuned on F-SAPT fragment pairs")
    finetuned = APNet2_AM_Model(
        pre_trained_model_path=str(root / "ap2.pt"),
        ds_type="fsapt_energies",
        ds_skip_compile=True,
        **dataset,
    )
    if args.pretrained:
        # The published fused ensemble is members 1-4, of the older qcmlforge_v1
        # generation (see pretrained_models.FUSED_APNET2_WEIGHTS).
        finetuned.set_pretrained_model(model_id=1)
    finetuned.freeze_parameters_except_readouts()
    finetuned.train(model_path=str(root / "ap2_fsapt.pt"), lr=5e-5, **train)


if __name__ == "__main__":
    main()

"""Task: train a model, compute more data, and continue training on both.

Edit the settings at the top of main(), then run:

    python examples/qca/add_data/main.py

Dimers that are already in train, val or test stay there when data is added, so
both models are compared on the same test set. docs/growing-datasets.md has the
other ways to add data.
"""

from itertools import combinations_with_replacement

from qcfractal.snowflake import FractalSnowflake
from qcportal.molecules import Molecule
from qcportal.singlepoint import QCSpecification

from apnet_pt import util
from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model
from qcmlforge import qca_training as qt
from qcmlforge import splits

MONOMERS = {  # angstrom
    "water": "O 0 0 0\nH 0.76 0 0.59\nH -0.76 0 0.59",
    "ammonia": "N 0 0 0\nH 0.94 0 0.38\nH -0.47 0.81 0.38\nH -0.47 -0.81 0.38",
    "hf": "F 0 0 0\nH 0 0 0.92",
    "methane": "C 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\n"
    "H -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63",
}


def add_dimers(ds, names, distances):
    """Add every pair of the named monomers, with B shifted along z."""
    for a, b in combinations_with_replacement(names, 2):
        for distance in distances:
            atoms = [line.split() for line in MONOMERS[b].splitlines()]
            shifted = [f"{s} {x} {y} {float(z) + distance}" for s, x, y, z in atoms]
            text = f"0 1\n{MONOMERS[a]}\n--\n0 1\n" + "\n".join(shifted)
            molecule = Molecule.from_data(text + "\nunits angstrom", dtype="psi4")
            ds.add_entry(f"{a}-{b}-{distance}", molecule)


def main():
    root = "data_qca/add_data"  # training files and the models go here
    basis = "jun-cc-pvdz"
    workers = 16
    fractions = {"train": 0.7, "val": 0.15, "test": 0.15}
    seed = 42
    epochs = 10
    distances = [3.4, 3.8, 4.5]
    first_monomers = ["water", "ammonia", "hf"]
    all_monomers = ["water", "ammonia", "hf", "methane"]

    snowflake = FractalSnowflake(compute_workers=workers)
    client = snowflake.client()
    ds = client.add_dataset("singlepoint", "SAPT0 dimers")
    ds.add_specification(
        "sapt0",
        QCSpecification(
            program="psi4",
            driver="energy",
            method="sapt0",
            basis=basis,
            keywords={"scf_type": "df", "freeze_core": True},
        ),
    )

    print("\n### 1. Compute, split and write the first dimers")
    add_dimers(ds, first_monomers, distances)
    ds.submit()
    snowflake.await_results()
    parts = splits.split(qt.sapt_dimers(ds, "sapt0"), "system", fractions, seed)
    qt.write_dimers(**parts, root=root)

    print("\n### 2. Train the first model, from published weights")
    model = APNet2_AM_Model(
        ds_root=root,
        ds_spec_type="qca",
        ignore_database_null=False,
        ds_skip_compile=True,
    )
    model.set_pretrained_model(model_id=1)
    model.train(
        n_epochs=epochs,
        lr=5e-5,
        model_path=f"{root}/ap2_first.pt",
        skip_compile=True,
        dataloader_num_workers=0,
        pretrain_test_loss=False,  # save an epoch even if none beats the start
    )

    print("\n### 3. Compute more dimers and add them to the split")
    add_dimers(ds, all_monomers, distances)  # skips the ones it has
    ds.submit()
    snowflake.await_results()
    parts = qt.read_split(root)
    # New systems go to train. Pass fractions as well to divide them.
    parts = splits.extend(parts, qt.sapt_dimers(ds, "sapt0"), "system")
    qt.write_dimers(**parts, root=root)
    snowflake.stop()

    print("\n### 4. Continue training from the first model")
    model = APNet2_AM_Model(
        pre_trained_model_path=f"{root}/ap2_first.pt",
        ds_root=root,
        ds_spec_type="qca",
        ignore_database_null=False,
        ds_skip_compile=True,
    )
    model.train(
        n_epochs=epochs,
        lr=5e-5,
        model_path=f"{root}/ap2_second.pt",
        skip_compile=True,
        dataloader_num_workers=0,
        pretrain_test_loss=False,  # save an epoch even if none beats the start
    )

    print("\n### 5. Compare both models on the test dimers")
    molecules, labels = util.load_dimer_dataset(
        f"{root}/raw/dimers_qca_test.pkl",
        columns=["Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"],
    )
    for name in ["ap2_first", "ap2_second"]:
        model = APNet2_AM_Model(pre_trained_model_path=f"{root}/{name}.pt")
        errors = abs(model.predict_qcel_mols(molecules, batch_size=16) - labels)
        print(name, "MAE elst, exch, ind, disp:", errors.mean(axis=0), "kcal/mol")


if __name__ == "__main__":
    main()

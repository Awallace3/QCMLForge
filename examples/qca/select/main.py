"""Task: let the models choose which dimers to compute next.

Edit the settings at the top of main(), then run:

    python examples/qca/select/main.py

Every candidate is an entry of the dataset, but only a few are computed at first.
Several models train on those. Where they disagree most, the data does not pin the
answer down yet, so those candidates are computed next and the models continue
training. This is one round. For more, loop over steps 3 to 5 before stopping the
server, start each round from the last checkpoints, and give the new ones new names.
"""

from itertools import combinations_with_replacement

import numpy as np
from qcfractal.snowflake import FractalSnowflake
from qcportal.molecules import Molecule
from qcportal.singlepoint import QCSpecification

from apnet_pt import util
from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model
from qcmlforge import qca_training as qt
from qcmlforge import selection, splits

MONOMERS = {  # angstrom
    "water": "O 0 0 0\nH 0.76 0 0.59\nH -0.76 0 0.59",
    "ammonia": "N 0 0 0\nH 0.94 0 0.38\nH -0.47 0.81 0.38\nH -0.47 -0.81 0.38",
    "hf": "F 0 0 0\nH 0 0 0.92",
    "methane": "C 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\n"
    "H -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63",
}


def add_dimers(ds, distances):
    """Add every pair of monomers, with B shifted along z."""
    for a, b in combinations_with_replacement(MONOMERS, 2):
        for distance in distances:
            atoms = [line.split() for line in MONOMERS[b].splitlines()]
            shifted = [f"{s} {x} {y} {float(z) + distance}" for s, x, y, z in atoms]
            text = f"0 1\n{MONOMERS[a]}\n--\n0 1\n" + "\n".join(shifted)
            molecule = Molecule.from_data(text + "\nunits angstrom", dtype="psi4")
            ds.add_entry(f"{a}-{b}-{distance}", molecule)


def train(root, name, epochs, start=None, model_id=None):
    """Train one model, from the checkpoint `start` or a published `model_id`."""
    model = APNet2_AM_Model(
        pre_trained_model_path=start,
        ds_root=root,
        ds_spec_type="qca",
        ignore_database_null=False,
        ds_skip_compile=True,
    )
    if start is None:
        model.set_pretrained_model(model_id=model_id)
    path = f"{root}/{name}.pt"
    model.train(
        n_epochs=epochs,
        lr=5e-5,
        model_path=path,
        skip_compile=True,
        dataloader_num_workers=0,
        pretrain_test_loss=False,  # save an epoch even if none beats the start
    )
    return path


def main():
    root = "data_qca/select"  # training files and the models go here
    basis = "jun-cc-pvdz"
    workers = 16
    distances = [3.2, 3.4, 3.7, 4.1, 4.6, 5.2]
    n_first = 16  # dimers to compute before there is a model, drawn at random
    n_next = 8  # dimers for the models to choose
    max_per_system = 2  # of those, from the same pair of monomers
    fractions = {"train": 0.6, "val": 0.2, "test": 0.2}
    model_ids = [1, 2, 3]  # published models to start from; at least two
    epochs = 5

    snowflake = FractalSnowflake(compute_workers=workers)
    client = snowflake.client()
    ds = client.add_dataset("singlepoint", "SAPT0 candidates")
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

    print("\n### 1. List every candidate, and compute a few at random")
    add_dimers(ds, distances)
    names = sorted(ds.entry_names)
    first = np.random.default_rng(0).choice(names, n_first, replace=False).tolist()
    ds.submit(entry_names=first)
    snowflake.await_results()
    parts = splits.split(qt.sapt_dimers(ds, "sapt0"), "system", fractions)
    qt.write_dimers(**parts, root=root)

    print("\n### 2. Train several models on the same dimers")
    paths = [train(root, f"first_{i}", epochs, model_id=i) for i in model_ids]

    print("\n### 3. Choose the dimers on which they disagree most")
    pool = selection.uncomputed_dimers(ds, "sapt0")
    for name in ["val", "test"]:  # their systems would not go to train
        pool = splits.drop_groups(pool, parts[name], "system")
    models = [APNet2_AM_Model(pre_trained_model_path=path) for path in paths]
    predictions = selection.predict(models, pool)
    scores = selection.disagreement(predictions)  # kcal/mol
    chosen = selection.select(pool, scores, n_next, "system", max_per_system)
    print(f"Chose {len(chosen)} of {len(pool)} dimers; mean {scores.mean():.3f}")
    print(chosen[["entry_name", "score"]].to_string(index=False))

    print("\n### 4. Compute only those, and add them to train")
    ds.submit(chosen["entry_name"].tolist(), specification_names="sapt0")
    snowflake.await_results()
    parts = splits.extend(parts, qt.sapt_dimers(ds, "sapt0"), "system")
    qt.write_dimers(**parts, root=root)
    print(ds.status_table())
    snowflake.stop()

    print("\n### 5. Continue training every model on both")
    new_paths = [
        train(root, f"second_{i}", epochs, start=path)
        for i, path in zip(model_ids, paths)
    ]

    print("\n### 6. Compare on the test dimers")
    molecules, labels = util.load_dimer_dataset(
        f"{root}/raw/dimers_qca_test.pkl",
        columns=["Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"],
    )
    for name, group in [("first", paths), ("second", new_paths)]:
        models = [APNet2_AM_Model(pre_trained_model_path=path) for path in group]
        mean = np.mean([m.predict_qcel_mols(molecules, 16) for m in models], axis=0)
        errors = abs(mean - labels).mean(axis=0)
        print(name, "MAE elst, exch, ind, disp:", errors, "kcal/mol")


if __name__ == "__main__":
    main()

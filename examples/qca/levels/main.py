"""Task: train a model that corrects one level of theory to a better one.

    HF interaction energies   (cheap)  --+
                                         +--> dAPNet2 learns HF - MP2
    MP2 interaction energies  (better) --+

Edit the settings at the top of main(), then run:

    python examples/qca/levels/main.py

Each dimer is computed twice, once per level. The model learns the error of the
cheap level, so that later a cheap calculation is enough:

    MP2 (estimated) = HF (computed) - dAPNet2 (predicted)
"""

from itertools import combinations_with_replacement

import numpy as np
from qcfractal.snowflake import FractalSnowflake
from qcportal.manybody import ManybodySpecification
from qcportal.molecules import Molecule
from qcportal.singlepoint import QCSpecification

from apnet_pt import pretrained_models, util
from apnet_pt.AtomPairwiseModels.dapnet2 import dAPNet2Model
from qcmlforge import qca_training as qt
from qcmlforge import splits

MONOMERS = {  # angstrom
    "water": "O 0 0 0\nH 0.76 0 0.59\nH -0.76 0 0.59",
    "ammonia": "N 0 0 0\nH 0.94 0 0.38\nH -0.47 0.81 0.38\nH -0.47 -0.81 0.38",
    "hf": "F 0 0 0\nH 0 0 0.92",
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


def counterpoise(method, basis):
    """Interaction energy at one level, corrected for basis set superposition."""
    level = QCSpecification(
        program="psi4",
        driver="energy",
        method=method,
        basis=basis,
        keywords={"scf_type": "df", "mp2_type": "df", "freeze_core": True},
    )
    return ManybodySpecification(
        program="qcmanybody",
        levels={1: level, 2: level},  # monomers and dimer
        bsse_correction=["cp"],
        keywords={"return_total_data": False},
    )


def main():
    root = "data_qca/levels"  # training files and the model go here
    basis = "jun-cc-pvdz"
    cheap, better = f"HF/{basis}/CP", f"MP2/{basis}/CP"  # any two levels of theory
    workers = 16
    distances = [3.0, 3.2, 3.4, 3.7, 4.0, 4.5]
    fractions = {"train": 0.7, "val": 0.15, "test": 0.15}
    seed = 42
    epochs = 60

    # A temporary local server. For a real one, use client = qd.get_client().
    snowflake = FractalSnowflake(
        compute_workers=workers, extra_config={"service_frequency": 1}
    )
    client = snowflake.client()

    print("\n### 1. Compute every dimer at both levels")
    ds = client.add_dataset("manybody", "Dimers at two levels")
    add_dimers(ds, distances)
    ds.add_specification(cheap, counterpoise("hf", basis))
    ds.add_specification(better, counterpoise("mp2", basis))
    ds.submit()
    snowflake.await_results()
    print(ds.status_table())

    print("\n### 2. Pair the levels, split and write")
    # The levels may also come from different datasets, and a table of
    # qt.sapt_dimers can be one of them.
    dimers = qt.combine_levels(
        {level: qt.interaction_energies(ds, level) for level in (cheap, better)}
    )
    snowflake.stop()
    print(dimers[["entry_name", cheap, better]].round(3).to_string())
    parts = splits.split(dimers, "entry", fractions, seed)
    qt.write_levels(**parts, root=root)

    print("\n### 3. Train on HF - MP2")
    model = dAPNet2Model(
        apnet2_model=pretrained_models.dapnet2_backbone(),  # stays as it is
        ds_root=root,
        ds_spec_type="qca",
        ds_m1=cheap,
        ds_m2=better,
        ignore_database_null=False,
    )
    model.train(
        n_epochs=epochs,
        lr=5e-4,
        model_path=f"{root}/dap2.pt",
        skip_compile=True,
        dataloader_num_workers=0,
    )

    print("\n### 4. Correct the HF energies of the test dimers")
    molecules, energies = util.load_dimer_dataset(
        f"{root}/raw/levels_qca_test.pkl", columns=[cheap, better]
    )
    error = pretrained_models.dapnet2_model_predict(
        molecules, cheap, better, pre_trained_model_path=f"{root}/dap2.pt"
    )
    hf, mp2 = energies.T
    print(f"Mean error against MP2: HF {np.abs(hf - mp2).mean():.3f} kcal/mol, "
          f"corrected HF {np.abs(hf - error - mp2).mean():.3f} kcal/mol")


if __name__ == "__main__":
    main()

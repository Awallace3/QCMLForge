"""Task: train one model on two datasets that have no molecule in common.

    single molecules  -> PBE0 energies and forces  -> how atoms bond
    dimers            -> SAPT0 energy components   -> how molecules interact

Edit the settings at the top of main(), then run:

    python examples/qca/cotrain/main.py

Neither dataset has the labels of the other. They train the same weights, because
one network gives both: SAPT components are its energies between the atoms of A and
B, and a total energy adds those of all atoms. The network below is a small stand-in,
so put your own in its place. docs/cotrain-datasets.md describes the files.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from qcfractal.snowflake import FractalSnowflake
from qcportal.molecules import Molecule
from qcportal.singlepoint import QCSpecification

from apnet_pt.pt_datasets.cotrain import (
    CompactTEStore,
    MinimalDimerStore,
    plan_joint_epoch,
)
from qcmlforge import qca_training as qt
from qcmlforge import splits

KCALMOL_PER_EV = 23.0605
MONOMERS = {  # angstrom; for energies and forces
    "methane": "C 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\n"
    "H 0.63 -0.63 -0.63",
    "methanol": "C -0.05 0.67 0\nO -0.05 -0.76 0\nH -1.09 0.98 0\nH 0.44 1.07 0.89\n"
    "H 0.44 1.07 -0.89\nH 0.86 -1.06 0",
    "methylamine": "C 0.05 0.71 0\nN 0.05 -0.76 0\nH -0.94 1.18 0\nH 0.59 1.06 0.88\n"
    "H 0.59 1.06 -0.88\nH -0.46 -1.10 0.81\nH -0.46 -1.10 -0.81",
    "formaldehyde": "C 0 0 -0.53\nO 0 0 0.68\nH 0 0.94 -1.12\nH 0 -0.94 -1.12",
}
DIMERS = {  # angstrom; for SAPT, where B is moved along z
    "water-water": (
        "O 0 0 0\nH 0.76 0 -0.59\nH -0.76 0 -0.59",
        "O 0 0 0\nH 0 0 -0.96\nH 0.93 0 0.24",
    ),
    "ammonia-water": (
        "N 0 0 0\nH 0.94 0 -0.38\nH -0.47 0.81 -0.38\nH -0.47 -0.81 -0.38",
        "O 0 0 0\nH 0 0 -0.96\nH 0.93 0 0.24",
    ),
}


def move(xyz, shift):
    """Add `shift` to the coordinates in `xyz`."""
    atoms = [line.split() for line in xyz.splitlines()]
    positions = np.array([atom[1:] for atom in atoms], dtype=float) + shift
    return "\n".join(f"{a[0]} {x} {y} {z}" for a, (x, y, z) in zip(atoms, positions))


class SmallModel(torch.nn.Module):
    """Atom energies, and elst, exch, ind and disp of each pair of atoms (all eV)."""

    def __init__(self, width=32, r_cut=4.5):
        super().__init__()
        self.r_cut = r_cut
        self.register_buffer("centers", torch.linspace(0.5, 8.0, 24))
        self.embed = torch.nn.Embedding(20, width)
        self.message = self.layers(2 * width + 24, width)
        self.atom = self.layers(2 * width, 1)
        self.pair = self.layers(4 * width + 24, 4)

    @staticmethod
    def layers(n_in, n_out):
        return torch.nn.Sequential(
            torch.nn.Linear(n_in, 64), torch.nn.SiLU(), torch.nn.Linear(64, n_out)
        )

    def radial(self, distance):
        return torch.exp(-4 * (distance[:, None] - self.centers) ** 2)

    def forward(self, graph, positions):
        # Describe each atom by its element and its neighbors.
        h = self.embed(graph["z"])
        i, j = graph["edges"]
        r = (positions[i] - positions[j]).norm(dim=-1)
        smooth = 0.5 + 0.5 * torch.cos(torch.pi * r / self.r_cut)
        message = self.message(torch.cat([h[i], h[j], self.radial(r)], -1))
        neighbors = torch.zeros_like(h).index_add(0, i, message * smooth[:, None])
        h = torch.cat([h, neighbors], -1)
        # Energies of the atoms, and of all pairs of atoms.
        i, j = graph["ai"], graph["aj"]
        r = (positions[i] - positions[j]).norm(dim=-1)
        both_ways = [torch.cat([h[a], h[b], self.radial(r)], -1) for a, b in ((i, j), (j, i))]
        pairs = self.pair(both_ways[0]) + self.pair(both_ways[1])
        return self.atom(h)[:, 0], pairs / (1 + r[:, None]) ** 3


def energies_and_forces(model, batch):
    """Errors in total energy (eV/atom) and forces (eV/angstrom)."""
    positions = batch["R"].requires_grad_()
    atoms, pairs = model(batch, positions)
    energy = batch["energy_ref"].index_add(0, batch["atom_dimer"], atoms)
    energy = energy.index_add(0, batch["pair_dimer"], pairs.sum(-1))
    forces = -torch.autograd.grad(energy.sum(), positions, create_graph=True)[0]
    return (energy - batch["energy"]) / batch["n_atoms"], forces - batch["forces"]


def sapt_components(model, batch):
    """Errors in elst, exch, ind and disp (kcal/mol)."""
    graph, is_b, _, targets, _ = batch
    _, pairs = model(graph, graph["R"])
    between = is_b[graph["ai"]] != is_b[graph["aj"]]  # one atom in A, the other in B
    components = torch.zeros_like(targets)
    components = components.index_add(0, graph["pair_dimer"][between], pairs[between])
    return components * KCALMOL_PER_EV - targets


def print_test_errors(name, model, energy_test, sapt_test):
    energy, forces = energies_and_forces(
        model, energy_test.batch_continuous_cpu(np.arange(len(energy_test)))
    )
    sapt = sapt_components(
        model, sapt_test.batch_continuous_cpu(np.arange(len(sapt_test)))
    )
    print(
        f"{name:9} energy {1000 * energy.abs().mean():8.1f} meV/atom   "
        f"forces {forces.abs().mean():6.3f} eV/A   "
        f"SAPT components {sapt.abs().mean():6.3f} kcal/mol"
    )


def main():
    root = Path("data_qca/cotrain")  # training files and the model go here
    workers = 16
    geometries = 12  # distorted geometries of each single molecule
    distortion = 0.06  # angstrom
    distances = np.linspace(2.7, 5.0, 12)  # between the N or O atoms of a dimer
    fractions = {"train": 0.75, "test": 0.25}  # with more data: train, val and test
    seed = 42
    epochs = 300
    batch_size = 4
    # Set sapt_weight to 0, or the other two, to see what each dataset teaches.
    energy_weight, force_weight, sapt_weight = 10.0, 1.0, 0.1

    # A temporary local server. For a real one, use client = qd.get_client().
    snowflake = FractalSnowflake(compute_workers=workers)
    client = snowflake.client()

    print("\n### 1. Compute energies and forces of single molecules")
    rng = np.random.default_rng(seed)
    energy_ds = client.add_dataset("singlepoint", "Energies and forces")
    for name, xyz in MONOMERS.items():
        for i in range(geometries):
            noise = rng.normal(scale=distortion, size=(len(xyz.splitlines()), 3))
            text = f"0 1\n{move(xyz, noise)}\nunits angstrom"
            energy_ds.add_entry(f"{name}-{i}", Molecule.from_data(text, dtype="psi4"))
    energy_ds.add_specification(
        "pbe0/def2-svp",
        QCSpecification(
            program="psi4",
            driver="gradient",  # gives the energy too
            method="pbe0",
            basis="def2-svp",
            keywords={"scf_type": "df"},
        ),
    )
    energy_ds.submit()

    print("\n### 2. Compute SAPT components of dimers of other molecules")
    sapt_ds = client.add_dataset("singlepoint", "SAPT components")
    for name, (a, b) in DIMERS.items():
        for distance in distances:
            text = f"0 1\n{a}\n--\n0 1\n{move(b, [0, 0, distance])}\nunits angstrom"
            sapt_ds.add_entry(
                f"{name}-{distance:.2f}", Molecule.from_data(text, dtype="psi4")
            )
    sapt_ds.add_specification(
        "sapt0/jun-cc-pvdz",
        QCSpecification(
            program="psi4",
            driver="energy",
            method="sapt0",
            basis="jun-cc-pvdz",
            keywords={"scf_type": "df", "freeze_core": True},
        ),
    )
    sapt_ds.submit()
    snowflake.await_results()
    print(energy_ds.status_table())
    print(sapt_ds.status_table())

    print("\n### 3. Collect, split and write each dataset on its own")
    energies = qt.total_energies(energy_ds, "pbe0/def2-svp")
    dimers = qt.sapt_dimers(sapt_ds, "sapt0/jun-cc-pvdz")
    snowflake.stop()
    largest = energies["forces"].map(lambda forces: abs(forces).max())
    print("\nTotal energies (eV) and the largest force component (eV/angstrom):")
    print(energies[["entry_name", "energy"]].assign(largest_force=largest).to_string())
    print(f"\nForces on the atoms of {energies['entry_name'][0]} (eV/angstrom):")
    print(pd.DataFrame(energies["forces"][0], energies["Z"][0], list("xyz")).round(3))
    print("\nSAPT components (kcal/mol):")
    labels = ["Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug", "Total_aug"]
    print(dimers[["entry_name", *labels]].round(3).to_string(), "\n")
    qt.write_cotrain_energies(
        **splits.split(energies, "entry", fractions, seed), root=root / "energies"
    )
    qt.write_cotrain_dimers(
        **splits.split(dimers, "entry", fractions, seed), root=root / "sapt"
    )

    print("\n### 4. Load both")
    eps = json.loads((root / "energies/reference.json").read_text())["eps"]
    groups = sorted(eps)  # levels of theory
    energy_train = CompactTEStore(root / "energies", "train", eps, groups)
    energy_test = CompactTEStore(root / "energies", "test", eps, groups)
    sapt_train = MinimalDimerStore(root / "sapt", "train")
    sapt_test = MinimalDimerStore(root / "sapt", "test")

    print("\n### 5. Train one model on both")
    torch.manual_seed(seed)
    model = SmallModel().double()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    print_test_errors("untrained", model, energy_test, sapt_test)
    for epoch in range(1, epochs + 1):
        energy_batches = energy_train.pack_ids(
            rng.permutation(len(energy_train)), max_structures=batch_size, bucketed=False
        )
        sapt_batches = sapt_train.pack_ids(
            rng.permutation(len(sapt_train)), max_dimers=batch_size
        )
        # Each step has one batch of energies and its share of the SAPT batches.
        for energy_ids, sapt_steps in plan_joint_epoch(energy_batches, sapt_batches):
            energy, forces = energies_and_forces(
                model, energy_train.batch_continuous_cpu(energy_ids)
            )
            loss = energy_weight * energy.square().mean()
            loss = loss + force_weight * forces.square().mean()
            for sapt_ids in sapt_steps:
                sapt = sapt_components(model, sapt_train.batch_continuous_cpu(sapt_ids))
                loss = loss + sapt_weight * sapt.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % (epochs // 5) == 0:
            print_test_errors(f"epoch {epoch}", model, energy_test, sapt_test)
    torch.save(model.state_dict(), root / "model.pt")


if __name__ == "__main__":
    main()

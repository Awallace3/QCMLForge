"""F-SAPT fragment labels: loading, partitioning, summing and training."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import qcelemental as qcel
import torch
from torch_geometric.data import Data

from apnet_pt import util
from apnet_pt.AtomPairwiseModels.apnet3_d3_fused import APNet3D3_AtomType_Model
from apnet_pt.AtomPairwiseModels.fsapt import (
    fragment_component_loss,
    fragment_maes,
    sum_fragment_components,
)
from apnet_pt.pt_datasets.ap3_fused_fsapt_ds import (
    ap3_fused_fsapt_collate_update,
    ap3_fused_fsapt_module_dataset_lmdb,
)
from qcmlforge import qca_training as qt

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import build_splinter_fsapt as splinter  # noqa: E402

AP3D3_PATH = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "test_models/ap3d3_1_saptpbe0.pt"
)
LABELS = ["F-Electrostatics", "F-Exchange", "F-Induction", "F-Dispersion", "F-Total"]
ETHANOL = """C -1.17  0.40  0.00
C  0.00 -0.56  0.00
O  1.19  0.21  0.00
H -2.12 -0.15  0.00
H -1.13  1.04  0.88
H -1.13  1.04 -0.88
H  0.00 -1.20  0.88
H  0.00 -1.20 -0.88
H  1.94 -0.38  0.00"""


def _dimer(shift=0.0):
    return qcel.models.Molecule.from_data(
        f"0 1\nO 0.0 0.0 {3.2 + shift}\nH 0.76 0.0 {3.8 + shift}\n"
        f"H -0.76 0.0 {3.8 + shift}\n--\n0 1\n{ETHANOL}\n"
        "units angstrom\nno_com\nno_reorient"
    )


def _rows(shift=0.0):
    """Water with the CH3 and CH2OH halves of ethanol, numbered as in the 90K
    file: right in the fragment rows, but the All/All row also lists atom 3,
    which belongs to A, for B."""
    molecule = _dimer(shift)
    base = {
        "RA": np.asarray(molecule.get_fragment(0).geometry) * qt.BOHR_TO_ANGSTROM,
        "RB": np.asarray(molecule.get_fragment(1).geometry) * qt.BOHR_TO_ANGSTROM,
        "ZA": np.array([8, 1, 1]),
        "ZB": np.array([6, 6, 8, 1, 1, 1, 1, 1, 1]),
        "TQA": 0,
        "TQB": 0,
        "Frag1": "water",
        "Frag1_indices": [1, 2, 3],
    }
    rows = [
        ("methyl", [4, 7, 8, 9], [-0.2, 0.1, -0.05, -0.1, -0.35]),
        ("alcohol", [5, 6, 10, 11, 12], [-3.0, 2.0, -0.40, -0.9, -2.80]),
        ("All", list(range(3, 13)), [-3.2, 2.1, -0.95, -1.0, -3.05]),
    ]
    return [
        base | {"Frag2": name, "Frag2_indices": atoms} | dict(zip(LABELS, energies))
        for name, atoms, energies in rows
    ]


def _write_90k(root):
    (root / "raw").mkdir()
    for split, shifts in (("train", [0.0, 0.1]), ("test", [0.05])):
        rows = [row for shift in shifts for row in _rows(shift)]
        path = root / "raw" / f"90K_fsaptpbe0-d4_fsapt_{split}.pkl"
        pd.DataFrame(rows).to_pickle(path)


def _load(rows, path):
    pd.DataFrame(rows).to_pickle(path)
    *_, frag1, frag2 = util.load_dimer_dataset(
        path, columns=LABELS, return_qcel_mols=False, return_fragment_indices=True
    )
    return frag1, frag2


def test_whole_monomer_with_an_extra_atom_is_loaded(tmp_path):
    frag1, frag2 = _load(_rows(), tmp_path / "rows.pkl")
    assert frag1 == [[0, 1, 2]] * 3
    assert frag2 == [[0, 3, 4, 5], [1, 2, 6, 7, 8], list(range(9))]


@pytest.mark.parametrize("atoms", [[3, 4], [12, 13], [], list(range(3, 12))])
def test_atoms_outside_the_monomer_are_rejected(atoms, tmp_path):
    rows = _rows()
    rows[0]["Frag2_indices"] = atoms
    with pytest.raises(ValueError, match="row 0: fragment atoms"):
        _load(rows, tmp_path / "rows.pkl")


def test_spec_8_hides_partial_fragment_induction(tmp_path):
    _write_90k(tmp_path)
    dataset = ap3_fused_fsapt_module_dataset_lmdb(
        root=str(tmp_path), split="test", spec_type=8, random_seed=None, print_level=0
    )
    labels = torch.stack([dataset[i].y for i in range(3)]).numpy()
    expected = np.array([[row[name] for name in LABELS] for row in _rows(0.05)])
    expected[:2, 2] = np.nan  # only the fragment rows
    np.testing.assert_allclose(labels, expected, rtol=1e-6)


def test_functional_groups_cover_every_atom_once():
    sides = qt.functional_group_fragments(_dimer())
    assert sides == {
        "fragments_a": {"A1_H2O": [1, 2, 3]},
        "fragments_b": {"B1_CH3": [4, 7, 8, 9], "B2_CH3O": [5, 6, 10, 11, 12]},
    }


def test_functional_groups_keep_rings_and_alkyl_chains():
    """Ethylbenzene splits into C6H5 and C2H5; a lone ion stays one fragment."""
    angles = np.arange(6) * np.pi / 3
    ring = np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=1)
    atoms = [f"C {x} {y} {z}" for x, y, z in 1.39 * ring]
    atoms += [f"H {x} {y} {z}" for x, y, z in 2.48 * ring[1:]]
    atoms += [
        "C 2.90 0.00 0.00",
        "C 3.42 1.44 0.00",
        "H 3.27 -0.53 0.88",
        "H 3.27 -0.53 -0.88",
        "H 4.51 1.44 0.00",
        "H 3.07 1.97 0.88",
        "H 3.07 1.97 -0.88",
    ]
    molecule = qcel.models.Molecule.from_data(
        "0 1\n" + "\n".join(atoms) + "\n--\n1 1\nNa 0.0 0.0 3.0\nunits angstrom"
    )
    sides = qt.functional_group_fragments(molecule)
    assert {name: len(atoms) for name, atoms in sides["fragments_a"].items()} == {
        "A1_C6H5": 11,
        "A2_C2H5": 7,
    }
    assert sides["fragments_b"] == {"B1_Na": [19]}


@pytest.mark.parametrize("scale,consistent", [(1.0, True), (0.86, False)])
def test_fragments_must_sum_to_the_sapt_energies(scale, consistent):
    total = {"Elst": -3.0, "Exch": 2.0, "IndAB": -0.6, "IndBA": -0.4}
    total |= {"Disp": 0.0, "EDisp": -1.0}
    sapt = {"elst": -3.0, "exch": 2.0, "ind": -1.0 * scale, "disp": -1.0}
    properties = {
        f"sapt {term} energy": energy / qt.HARTREE_TO_KCALMOL
        for term, energy in sapt.items()
    }
    assert qt._sums_to_sapt(total, properties) is consistent
    assert qt._sums_to_sapt(total, {})  # nothing to compare with


def test_loss_skips_missing_labels():
    preds = torch.tensor([[1.0, 2.0], [3.0, 5.0]], requires_grad=True)
    labels = torch.tensor([[0.0, float("nan")], [1.0, 1.0]])
    loss, errors = fragment_component_loss(preds, labels, include_total_mse=True)
    assert loss.item() == pytest.approx((1 + 4 + 16) / 3 + 36)
    loss.backward()
    assert preds.grad[0, 1] == 0 and torch.isfinite(preds.grad).all()
    maes = [mae.item() for mae in fragment_maes(errors.detach())]
    assert maes == [6.0, 1.5, 4.0, 0.0, 0.0]


def test_loss_without_missing_labels_is_plain_mse():
    preds, labels = torch.randn(2, 5, 4, generator=torch.Generator().manual_seed(0))
    for loss_fn in (None, torch.nn.MSELoss()):
        loss, errors = fragment_component_loss(preds, labels, loss_fn)
        assert torch.equal(errors, preds - labels)
        assert torch.equal(loss, torch.mean(torch.square(preds - labels)))


def test_nan_predictions_are_not_treated_as_missing():
    preds = torch.tensor([[float("nan"), 1.0]])
    loss, errors = fragment_component_loss(preds, torch.zeros(1, 2))
    assert torch.isnan(loss)
    assert torch.isinf(fragment_maes(errors)[1])


def test_fragment_sum_matches_an_explicit_loop():
    """Two dimers whose short-range edges are scattered over the full list."""
    rng = torch.Generator().manual_seed(1)
    source = torch.tensor([0, 0, 1, 1, 2, 2, 2])
    target = torch.tensor([0, 1, 0, 1, 2, 3, 4])
    dimer = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    short = torch.tensor([0, 3, 5])
    batch = Data(
        ZA=torch.ones(3),
        ZB=torch.ones(5),
        frag1_ind=[torch.tensor([0, 1]), torch.tensor([2])],
        frag2_ind=[torch.tensor([1]), torch.tensor([2, 3])],
        total_charge_A=torch.zeros(2),
        e_ABsr_source=source[short],
        e_ABsr_target=target[short],
        dimer_ind=dimer[short],
        e_ABfull_source=source,
        e_ABfull_target=target,
        dimer_ind_full=dimer,
    )
    E_sr = torch.randn(3, 4, generator=rng)
    E_elst, E_ind, E_disp = torch.randn(3, 7, generator=rng)
    pairs = torch.zeros(7, 4)
    pairs[:, 0], pairs[:, 2], pairs[:, 3] = E_elst, E_ind, E_disp
    pairs[short] += E_sr
    expected = torch.stack([pairs[[1, 3]].sum(0), pairs[[4, 5]].sum(0)])
    result = sum_fragment_components(batch, E_sr, E_elst, E_ind, E_disp)
    torch.testing.assert_close(result, expected)


def test_ap3d3_finetunes_on_spec_8(tmp_path):
    """Partitioned fragments add up to the dimer, and training with missing
    induction labels stays finite and moves the fragment energies."""
    _write_90k(tmp_path)
    model = APNet3D3_AtomType_Model(
        ds_root=str(tmp_path),
        use_precomputed_classical=False,
        pre_trained_model_path=AP3D3_PATH,
        ignore_database_null=False,
        ds_spec_type=8,
        ds_type="fsapt_energies",
        ds_batch_size=3,
        use_GPU=False,
    )

    def fragment_energies():
        batch = ap3_fused_fsapt_collate_update([model.dataset[1][i] for i in range(3)])
        model.model.eval()
        with torch.no_grad():
            _, E_sr, E_elst, E_ind, E_disp, *_ = model.model(batch)
        sizes = [len(atoms) for atoms in batch.frag2_ind]
        energies = sum_fragment_components(batch, E_sr, E_elst, E_ind, E_disp)
        return energies[[sizes.index(4), sizes.index(5), sizes.index(9)]]

    before = fragment_energies()
    torch.testing.assert_close(before[0] + before[1], before[2], atol=1e-4, rtol=1e-4)
    dimer = model.predict_qcel_mols([_dimer(0.05)], batch_size=1)[0]
    np.testing.assert_allclose(before[2], dimer[:4], atol=1e-3)
    model.train(n_epochs=2, lr=1e-4, skip_compile=True, dataloader_num_workers=0)
    after = fragment_energies()
    assert torch.isfinite(after).all()
    assert not torch.allclose(before, after)


def _entries(*numbers):
    """Two fragment rows for each entry ``d<number>``."""
    rows = [
        {"entry_name": f"d{i:03d}", "Frag1": "water", "Frag2": side}
        for i in numbers
        for side in ("methyl", "alcohol")
    ]
    return pd.DataFrame(rows)


def _names(parts):
    return {name: set(part["entry_name"]) for name, part in parts.items()}


def test_splinter_labels_keep_the_given_test_dimers():
    test_ids = {"d003", "d007", "d020", "d021", "never computed"}
    first = splinter.add_to_split(_entries(*range(20)), {}, "entry", test_ids)
    names = _names(first)
    assert names["test"] == {"d003", "d007"}
    assert len(names["val"]) == 2 and len(names["train"]) == 16
    assert sum(map(len, first.values())) == 40

    grown = splinter.add_to_split(_entries(*range(20, 30)), first, "entry", test_ids)
    for name, part in first.items():  # nothing moved
        kept = grown[name][grown[name]["round"] == 0].drop(columns="round")
        pd.testing.assert_frame_equal(kept, part)
    names = _names(grown)
    assert names["test"] == {"d003", "d007", "d020", "d021"}
    assert names["val"] == _names(first)["val"]
    assert len(names["train"]) == 24


def test_splinter_labels_split_without_test_dimers():
    first = splinter.add_to_split(_entries(*range(20)), {}, "entry", None)
    assert {k: len(v) for k, v in _names(first).items()} == {
        "train": 16, "val": 2, "test": 2,
    }
    grown = splinter.add_to_split(_entries(*range(25)), first, "entry", None)
    assert _names(grown)["train"] - _names(first)["train"] == {
        f"d{i:03d}" for i in range(20, 25)
    }

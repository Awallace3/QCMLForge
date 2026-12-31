"""QCArchive records -> training files -> AtomModel, AP2 and AP2-FSAPT training.

Records are stand-ins with the fields qcportal returns, so no server or psi4 is
needed. tests/test_qca_examples_snowflake.py covers real records.
"""

import json
import pickle
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import lmdb
import numpy as np
import pandas as pd
import pytest
import qcelemental as qcel
import torch

from apnet_pt import util
from apnet_pt.AtomModels.ap2_atom_model import AtomModel
from apnet_pt.AtomPairwiseModels.apnet2 import APNet2Model
from apnet_pt.AtomPairwiseModels.apnet2_fused import (
    APNet2_AM_Model,
    sum_fragment_pairs,
)
from apnet_pt.AtomPairwiseModels.apnet3_d3_fused import APNet3D3_AtomType_Model
from apnet_pt.AtomPairwiseModels.apnet3_fused import APNet3_AtomType_Model
from apnet_pt.AtomPairwiseModels.apnet3_fused_variants import (
    APNet3_AtomType_Model as APNet3_Variant_Model,
)
from apnet_pt.AtomPairwiseModels.dapnet2 import dAPNet2Model
from apnet_pt.pt_datasets.ap2_fused_ds import (
    ap2_fused_module_dataset,
    ap2_fused_module_dataset_lmdb,
)
from apnet_pt.pt_datasets.ap3_fused_ds import (
    ap3_fused_module_dataset,
    ap3_fused_module_dataset_lmdb,
)
from apnet_pt.pt_datasets.ap3_fused_fsapt_ds import (
    ap3_fused_fsapt_collate_update,
    ap3_fused_fsapt_module_dataset_lmdb,
)
from apnet_pt.pt_datasets.cotrain import CompactTEStore, MinimalDimerStore
from apnet_pt.pt_datasets.dapnet_ds import _feature_key
from qcmlforge import qca_training as qt
from qcmlforge import splits

HARTREE = qt.HARTREE_TO_KCALMOL
SPEC = "spec"
AP3_PATH = str(Path(__file__).parent / "test_models" / "ap3d3_1_saptpbe0.pt")
SAPT_DATASETS = [
    ap2_fused_module_dataset,
    ap2_fused_module_dataset_lmdb,
    ap3_fused_module_dataset,
    ap3_fused_module_dataset_lmdb,
]
WATER = "O 0.0 0.0 0.0\nH 0.76 0.0 0.5\nH -0.76 0.0 0.5"


def _molecule(text):
    return qcel.models.Molecule.from_data(
        text + "\nunits angstrom\nno_com\nno_reorient", dtype="psi4"
    )


def _dimer(shift):
    return _molecule(
        f"0 1\n{WATER}\n--\n1 1\n"
        f"N 0.0 0.0 {3 + shift}\nH 0.9 0.0 {3.3 + shift}\nH -0.5 0.8 {3.3 + shift}\n"
        f"H -0.5 -0.8 {3.3 + shift}\nH 0.0 0.0 {2 + shift}"
    )


def _dataset(records):
    """Stand-in for a qcportal singlepoint dataset of complete records."""
    return SimpleNamespace(
        name="fake",
        specification_names=[SPEC],
        iterate_records=lambda entry_names, specification_names, status: (
            (name, SPEC, SimpleNamespace(molecule=mol, properties=props))
            for name, mol, props in records
            if entry_names is None or name in entry_names
        ),
    )


def _mbis(natom, seed=0):
    rng = np.random.default_rng(seed)
    quadrupoles = rng.normal(size=(natom, 3, 3))
    return {
        "mbis charges": (rng.normal(size=(natom, 1))).tolist(),
        "mbis dipoles": rng.normal(size=(natom, 3)).ravel().tolist(),  # flattened
        "mbis quadrupoles": quadrupoles + quadrupoles.transpose(0, 2, 1),
        "mbis volume ratios": np.ones((natom, 1)),
    }


@pytest.fixture
def monomers():
    waters = [
        (f"water{i}", _molecule(f"0 1\n{WATER}{i}"), _mbis(3, i))
        for i in range(10)
    ]
    return waters, _dataset([*waters, ("dimer", _dimer(0.0), _mbis(8))])


@pytest.fixture
def dimers():
    terms = {"elst": -3.0, "exch": 2.0, "ind": -1.0, "disp": -0.5, "total": -2.5}
    return _dataset(
        [
            (
                f"dimer{i}",
                _dimer(0.1 * i),
                {f"sapt {k} energy": v / HARTREE for k, v in terms.items()},
            )
            for i in range(6)
        ]
    )


@pytest.fixture
def fsapt():
    """Two fragments on the 5-atom B monomer plus the total, for 4 dimers."""
    rows = []
    for i in range(4):
        base = {"entry_name": f"dimer{i}", **qt._monomers(_dimer(0.1 * i))}
        for name, atoms in (("NH2", [4, 5, 6]), ("HH", [7, 8]), ("All", range(4, 9))):
            rows.append(
                base
                | {
                    "Frag1": "Water",
                    "Frag2": name,
                    "Frag1_indices": [1, 2, 3],
                    "Frag2_indices": list(atoms),
                    "F-Electrostatics": -1.0,
                    "F-Exchange": 0.5,
                    "F-Induction": -0.2,
                    "F-Dispersion": -0.1,
                    "F-Total": -0.8,
                }
            )
    return pd.DataFrame(rows)


def test_mbis_monomers_layout_and_units(monomers):
    waters, ds = monomers
    df = qt.mbis_monomers(ds, SPEC)
    assert len(df) == len(waters)  # the dimer is skipped
    _, molecule, properties = waters[0]
    row = df.iloc[0]
    np.testing.assert_allclose(row["R"][1], [0.76, 0.0, 0.5], atol=1e-8)
    multipoles = row["cartesian_multipoles"]
    assert multipoles.shape == (3, 10)
    np.testing.assert_allclose(
        multipoles[:, 1:4].ravel(), properties["mbis dipoles"]
    )
    q = properties["mbis quadrupoles"]
    expected = [q[2, i, j] for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))]
    np.testing.assert_allclose(multipoles[2, 4:], expected)
    assert row["volume ratios"].shape == (3, 1)


def test_mbis_monomers_needs_multipoles(dimers):
    ds = _dataset([("water", _molecule(f"0 1\n{WATER}"), {})])
    with pytest.raises(ValueError, match="mbis_charges"):
        qt.mbis_monomers(ds, SPEC)
    with pytest.raises(ValueError, match="available"):
        qt.mbis_monomers(ds, "missing")


def test_rows_do_not_depend_on_record_order():
    """The server's order varies, and the split depends on the row order."""
    records = [(f"w{i}", _molecule(f"0 1\n{WATER}"), _mbis(3, i)) for i in range(4)]
    first, second = (
        qt.mbis_monomers(_dataset(r), SPEC) for r in (records, records[::-1])
    )
    assert list(second["entry_name"]) == ["w0", "w1", "w2", "w3"]
    pd.testing.assert_frame_equal(first, second)


def test_sapt_dimers_units_and_charges(dimers):
    df = qt.sapt_dimers(dimers, SPEC)
    assert len(qt.sapt_dimers(dimers, SPEC, entry_names=["dimer3"])) == 1
    row = df.iloc[0]
    assert (row["TQA"], row["TQB"]) == (0, 1)
    assert list(row["ZB"]) == [7, 1, 1, 1, 1]
    np.testing.assert_allclose(row["RB"][0], [0.0, 0.0, 3.0], atol=1e-8)
    labels = row[["Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"]].astype(float)
    np.testing.assert_allclose(labels, [-3.0, 2.0, -1.0, -0.5])


def test_split_keeps_entries_together(fsapt):
    train, test = qt.split_by_entry(fsapt, test_fraction=0.25)
    assert set(train["entry_name"]).isdisjoint(test["entry_name"])
    assert (len(train), len(test)) == (9, 3)


def test_missing_qca_files_do_not_trigger_a_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="qca_training"):
        APNet2_AM_Model(
            ds_root=str(tmp_path), ds_spec_type="qca", ignore_database_null=False
        )


def test_atom_model_trains_from_qca_files(monomers, tmp_path):
    waters, ds = monomers
    qt.write_monomers(qt.mbis_monomers(ds, SPEC), tmp_path)
    model = AtomModel(
        ds_root=str(tmp_path), ds_spec_type="qca", ignore_database_null=False
    )
    assert len(model.dataset) == len(waters)
    item = model.dataset[0]
    q = waters[0][2]["mbis quadrupoles"]
    traceless = q - np.trace(q, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
    np.testing.assert_allclose(item.quadrupoles, traceless, atol=1e-6)
    before = [p.detach().clone() for p in model.model.parameters()]
    model.train(n_epochs=1, batch_size=4, skip_compile=True)
    after = list(model.model.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


def test_open_shell_monomers_are_kept(tmp_path):
    methyl = _molecule("0 2\nC 0 0 0\nH 1.08 0 0\nH -0.54 0.935 0\nH -0.54 -0.935 0")
    water = _molecule(f"0 1\n{WATER}")
    ds = _dataset([("methyl", methyl, _mbis(4)), ("water", water, _mbis(3))])
    (path,) = qt.write_monomers(qt.mbis_monomers(ds, SPEC), tmp_path)
    molecules, *_ = util.load_monomer_dataset(path)
    assert [m.molecular_multiplicity for m in molecules] == [2, 1]
    model = AtomModel(
        ds_root=str(tmp_path), ds_spec_type="qca", ignore_database_null=False
    )
    assert len(model.dataset) == 2


@pytest.mark.parametrize(
    "dataset_class", [*SAPT_DATASETS, ap3_fused_fsapt_module_dataset_lmdb]
)
def test_split_all_reads_both_files(dataset_class, dimers, fsapt, tmp_path):
    """Also after a rewrite, which must drop the "all" cache."""
    if dataset_class is ap3_fused_fsapt_module_dataset_lmdb:
        df, write = fsapt, qt.write_fsapt_fragments
    else:
        df, write = qt.sapt_dimers(dimers, SPEC), qt.write_dimers

    def size(split):
        return len(
            dataset_class(
                root=str(tmp_path),
                spec_type="qca",
                split=split,
                atom_model=AtomModel().model,
                skip_compile=True,
            )
        )

    write(df[:4], df[4:6], tmp_path)
    assert [size(s) for s in ("all", "train", "test")] == [6, 4, 2]
    write(df[:2], df[2:3], tmp_path)
    assert [size(s) for s in ("all", "train", "test")] == [3, 2, 1]


def _split_all_dataset(dataset_class, root, **options):
    return dataset_class(
        root=str(root),
        spec_type="qca",
        split="all",
        atom_model=AtomModel().model,
        skip_compile=True,
        **options,
    )


@pytest.mark.parametrize("dataset_class", SAPT_DATASETS)
@pytest.mark.parametrize("max_size, expected", [(1, 1), (5, 5), (100, 6)])
def test_max_size_spans_both_sapt_files(
    dataset_class, max_size, expected, dimers, tmp_path
):
    df = qt.sapt_dimers(dimers, SPEC)
    qt.write_dimers(df[:4], df[4:], tmp_path)
    dataset = _split_all_dataset(dataset_class, tmp_path, max_size=max_size)
    assert len(dataset) == expected


@pytest.mark.parametrize("max_size, expected", [(1, 1), (10, 10), (100, 12)])
def test_max_size_spans_both_fsapt_files(max_size, expected, fsapt, tmp_path):
    qt.write_fsapt_fragments(fsapt[:9], fsapt[9:], tmp_path)
    dataset = _split_all_dataset(
        ap3_fused_fsapt_module_dataset_lmdb, tmp_path, max_size=max_size
    )
    assert len(dataset) == expected


def test_rewriting_an_open_lmdb_is_rejected(dimers, tmp_path):
    df = qt.sapt_dimers(dimers, SPEC)
    train, _ = qt.write_dimers(df[:4], df[4:], tmp_path)
    dataset = _split_all_dataset(ap2_fused_module_dataset_lmdb, tmp_path)
    for root in (tmp_path, tmp_path / ".." / tmp_path.name):
        with pytest.raises(RuntimeError, match="open"):
            qt.write_dimers(df[:2], df[2:3], root)
    assert len(pd.read_pickle(train)) == 4
    assert len(dataset) == 6
    del dataset
    qt.write_dimers(df[:2], df[2:3], tmp_path)
    assert len(_split_all_dataset(ap2_fused_module_dataset_lmdb, tmp_path)) == 3


@pytest.mark.parametrize("max_size, kept", [(None, 3), (2, 2), (0, 0)])
def test_qcel_molecule_rows_stay_aligned(max_size, kept, tmp_path):
    """Rows with unsupported elements go from the labels and fragments too."""
    df = pd.DataFrame(
        {
            "qcel_molecule": [
                _molecule(f"0 1\n{x} 0 5 0\n{y} 0 5 1.3\n--\n0 1\n{WATER}")
                for x, y in [("F", "H"), ("He", "He"), ("Cl", "H"), ("Br", "H")]
            ],
            "E": [0.0, 1.0, 2.0, 3.0],
            "Frag1_indices": [[1], [2], [1, 2], [2]],
            "Frag2_indices": [[3], [4], [5], [3, 4]],
        }
    )
    path = tmp_path / "dimers.pkl"
    df.to_pickle(path)
    options = dict(max_size=max_size, columns=["E"], return_qcel_mols=False)
    _, _, ZA, ZB, *_, labels, frag1, frag2 = util.load_dimer_dataset(
        path, return_fragment_indices=True, **options
    )
    assert [int(z[0]) for z in ZA] == [9, 17, 35][:kept]
    assert len(ZB) == kept
    assert labels[:, 0].tolist() == [0.0, 2.0, 3.0][:kept]
    assert frag1 == [[0], [0, 1], [1]][:kept]
    assert frag2 == [[0], [2], [0, 1]][:kept]


def _set_cache_version(path, version):
    """Rewrite an F-SAPT cache's metadata as if other code had built it."""
    with lmdb.open(str(path)) as env, env.begin(write=True) as txn:
        metadata = json.loads(txn.get(b"__metadata__"))
        metadata.pop("cache_version")
        if version is not None:
            metadata["cache_version"] = version
        txn.put(b"__metadata__", json.dumps(metadata).encode())


@pytest.mark.parametrize("version", [None, 1])
@pytest.mark.parametrize("force_reprocess", [False, True])
def test_outdated_fsapt_cache_is_rejected(version, force_reprocess, fsapt, tmp_path):
    def dataset(**options):
        return _split_all_dataset(
            ap3_fused_fsapt_module_dataset_lmdb, tmp_path, **options
        )

    qt.write_fsapt_fragments(fsapt[:9], fsapt[9:], tmp_path)
    assert len(dataset()) == 12
    assert len(dataset()) == 12  # a current cache reopens
    cache = tmp_path / "processed" / "lmdb_ap3_fused_fsapt_spec_qca"
    _set_cache_version(cache, version)
    with pytest.raises(RuntimeError, match="shifted by one atom"):
        dataset(force_reprocess=force_reprocess)
    assert cache.exists()
    shutil.rmtree(cache)
    assert len(dataset()) == 12


def test_model_rejects_an_outdated_fsapt_cache(fsapt, tmp_path):
    _fsapt_model(fsapt, tmp_path)
    cache = tmp_path / "processed" / "lmdb_ap3_fused_fsapt_train_spec_qca"
    _set_cache_version(cache, None)
    with pytest.raises(RuntimeError, match="shifted by one atom"):
        APNet2_AM_Model(
            atom_model=AtomModel().model,
            ds_root=str(tmp_path),
            ds_spec_type="qca",
            ds_type="fsapt_energies",
            ignore_database_null=False,
            ds_skip_compile=True,
        )


@pytest.mark.parametrize(
    "multiplicity, affected, message",
    [
        ([1, 1, 1, 1], False, "ok"),
        ([1, 2, 1, 1], True, "first at row 1"),
        ([1, 1, 1, 2], False, "only at the end"),
    ],
)
def test_hirshfeld_check_script(multiplicity, affected, message, monomers, tmp_path):
    """NH2 radicals stand in for the rows the old singlet-only loader skipped."""
    df = qt.mbis_monomers(monomers[1], SPEC)[:4].copy()
    df["volume ratios"] = df["valence widths"] = [np.ones((3, 1))] * 4
    radical = np.asarray(multiplicity) == 2
    df["Z"] = [np.array([7, 1, 1]) if r else z for r, z in zip(radical, df["Z"])]
    df["molecular_multiplicity"] = multiplicity
    (path,) = qt.write_monomers(df, tmp_path)
    script = Path(__file__).parents[1] / "scripts" / "check_hirshfeld_skips.py"
    result = subprocess.run(
        [sys.executable, script, path, "--workers", "1"], capture_output=True, text=True
    )
    assert result.returncode == int(affected), result.stderr
    assert message in result.stdout


def test_skipped_monomers_keep_hirshfeld_rows_aligned(monomers, tmp_path):
    df = qt.mbis_monomers(monomers[1], SPEC)[:4].copy()
    df["volume ratios"] = [np.full((3, 1), float(i)) for i in range(4)]
    df["valence widths"] = [np.full((3, 1), 10.0 + i) for i in range(4)]
    df["molecular_multiplicity"] = [1, 2, 1, 1]  # impossible for water: skipped
    (path,) = qt.write_monomers(df, tmp_path)
    molecules, multipoles, charges, ratios, widths = util.load_monomer_dataset(
        path, hirshfeld_props=True
    )
    assert {len(x) for x in (molecules, multipoles, charges, ratios, widths)} == {3}
    assert [r[0, 0] for r in ratios] == [0.0, 2.0, 3.0]
    assert [w[0, 0] for w in widths] == [10.0, 12.0, 13.0]


def test_rejected_split_keeps_the_old_files(dimers, tmp_path):
    df = qt.sapt_dimers(dimers, SPEC)
    train, _ = qt.write_dimers(df[:4], df[4:], tmp_path)
    with pytest.raises(ValueError, match="no rows"):
        qt.write_dimers(df, df[:0], tmp_path)
    assert len(pd.read_pickle(train)) == 4


def test_ap2_trains_from_qca_files(dimers, tmp_path):
    split = qt.split_by_entry(qt.sapt_dimers(dimers, SPEC), test_fraction=0.34)
    qt.write_dimers(*split, tmp_path)
    model = APNet2_AM_Model(
        atom_model=AtomModel().model,
        ds_root=str(tmp_path),
        ds_spec_type="qca",
        ignore_database_null=False,
        ds_skip_compile=True,
    )
    assert [len(d) for d in model.dataset] == [4, 2]
    np.testing.assert_allclose(model.dataset[0][0].y, [-3.0, 2.0, -1.0, -0.5])
    model.train(n_epochs=1, skip_compile=True, dataloader_num_workers=0)


def test_cotrain_dimers_round_trip(dimers, tmp_path):
    df = qt.sapt_dimers(dimers, SPEC)
    df["Elst_aug"] = np.arange(6.0)  # tell the rows apart
    qt.write_cotrain_dimers(df[:4], df[4:], tmp_path)
    for split, rows in (("train", df[:4]), ("test", df[4:])):
        store = MinimalDimerStore(tmp_path, split)  # verifies the checksums
        assert len(store) == len(rows)
        order = np.arange(len(rows))[::-1]
        graph, is_b, charge_a, targets, _ = store.batch_continuous_cpu(order)
        for i, (_, row) in enumerate(rows.iloc[order].iterrows()):
            atoms = graph["atom_dimer"] == i
            for label, side in (("A", ~is_b), ("B", is_b)):
                np.testing.assert_array_equal(graph["z"][atoms & side], row[f"Z{label}"])
                np.testing.assert_array_equal(graph["R"][atoms & side], row[f"R{label}"])
            assert charge_a[i] == row["TQA"]
            assert graph["charge"][i] == row["TQA"] + row["TQB"]
            np.testing.assert_array_equal(
                targets[i],
                row[["Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"]].astype(float),
            )


def test_cotrain_dimers_accept_a_val_split(dimers, tmp_path):
    df = qt.sapt_dimers(dimers, SPEC)
    parts = splits.split(df, "entry", {"train": 0.6, "val": 0.2, "test": 0.2})
    qt.write_cotrain_dimers(**parts, root=tmp_path)
    for name, part in parts.items():
        assert len(MinimalDimerStore(tmp_path, name)) == len(part)
    with pytest.raises(ValueError, match="already has a val split"):
        qt.write_cotrain_dimers(parts["train"], parts["test"], tmp_path)


def test_rewriting_cotrain_dimers_keeps_open_stores_valid(dimers, tmp_path):
    df = qt.sapt_dimers(dimers, SPEC)
    qt.write_cotrain_dimers(df[:4], df[4:], tmp_path)
    store = MinimalDimerStore(tmp_path, "train")
    before = np.array(store.R)
    with pytest.raises(ValueError, match="no rows"):
        qt.write_cotrain_dimers(df[:1], df[:0], tmp_path)
    assert len(MinimalDimerStore(tmp_path, "train")) == 4
    qt.write_cotrain_dimers(df[4:5], df[5:], tmp_path)
    np.testing.assert_array_equal(store.R, before)  # still maps the old file
    assert len(MinimalDimerStore(tmp_path, "train")) == 1
    assert not list(tmp_path.rglob("*.tmp"))


def _gradient_dataset():
    """Water, a cation, and a dimer, with an energy of -1, -2, ... hartree."""
    cation = _molecule("1 1\nN 0 0 0\nH 0.9 0 0.3\nH -0.5 0.8 0.3\nH -0.5 -0.8 0.3\nH 0 0 -1")
    molecules = [_molecule(f"0 1\n{WATER}"), cation, _dimer(0.0)]
    records = []
    for i, molecule in enumerate(molecules):
        gradient = np.random.default_rng(i).normal(size=(len(molecule.symbols), 3))
        properties = {
            "current energy": -1.0 - i,
            "current gradient": gradient,
            "current dipole": [0.1, 0.2, 0.3],
        }
        records.append((f"mol{i}", molecule, properties))
    return records, _dataset(records)


def test_cotrain_energies_round_trip(tmp_path):
    records, ds = _gradient_dataset()
    df = qt.total_energies(ds, SPEC)
    eps = {SPEC: {1: -10.0, 7: -20.0, 8: -30.0}}
    qt.write_cotrain_energies(df, df[:1], tmp_path, val=df[1:2], eps=eps)
    saved = json.loads((tmp_path / "reference.json").read_text())["eps"]
    store = CompactTEStore(tmp_path, "train", saved, sorted(saved), verify=True)
    batch = store.batch_continuous_cpu([2, 0, 1])
    for i, row in enumerate([2, 0, 1]):
        _, molecule, properties = records[row]
        atoms = batch["atom_dimer"] == i
        np.testing.assert_array_equal(batch["z"][atoms], molecule.atomic_numbers)
        np.testing.assert_allclose(
            batch["R"][atoms], molecule.geometry * 0.529177210903, atol=1e-8
        )
        # Forces are minus the gradient, and 1 Eh/bohr is 51.422 eV/angstrom.
        np.testing.assert_allclose(
            batch["forces"][atoms], -51.4220675 * properties["current gradient"], rtol=1e-6
        )
        assert batch["energy"][i].item() == pytest.approx(-27.2113862 * (1 + row))
    assert batch["charge"].tolist() == [1, 0, 1]
    assert batch["has_dipole"].tolist() == [False, True, False]
    np.testing.assert_allclose(batch["dipole"][1], [0.0529177, 0.1058354, 0.1587532], rtol=1e-5)
    assert batch["energy_ref"].tolist() == [-110.0, -50.0, -60.0]
    with pytest.raises(ValueError, match="already has a val split"):
        qt.write_cotrain_energies(df, df[:1], tmp_path, eps=eps)


def test_total_energies_need_gradients(monomers):
    with pytest.raises(ValueError, match="driver='gradient'"):
        qt.total_energies(monomers[1], SPEC)


def test_reference_energies_are_fitted_to_train(tmp_path):
    def rows(formulas, spec="low", offset=0.0):
        true = {1: -13.0 + offset, 6: -1030.0, 8: -2040.0}
        return pd.DataFrame(
            {
                "entry_name": f"{spec}{i}",
                "spec_name": spec,
                "Z": np.array(z),
                "R": np.random.default_rng(i).normal(size=(len(z), 3)),
                "TQ": 0,
                "molecular_multiplicity": 1,
                "energy": sum(true[a] for a in z),
                "forces": np.zeros((len(z), 3)),
                "dipole": np.full(3, np.nan),
            }
            for i, z in enumerate(formulas)
        )

    formulas = [[8, 1, 1], [6, 1, 1, 1, 1], [6, 8, 1, 1]]
    # Each level of theory has its own zero of energy.
    both = pd.concat([rows(formulas), rows(formulas, "high", offset=-1.0)])
    eps = qt.fit_reference(both)
    assert eps["low"] == pytest.approx({1: -13.0, 6: -1030.0, 8: -2040.0})
    assert eps["high"] == pytest.approx({1: -14.0, 6: -1030.0, 8: -2040.0})
    qt.write_cotrain_energies(both, both[4:], tmp_path)
    store = CompactTEStore(tmp_path, "test", eps, ["low", "high"])
    batch = store.batch_continuous_cpu([0, 1])
    assert batch["group_idx"].tolist() == [1, 1]
    np.testing.assert_allclose(batch["energy_ref"], batch["energy"])
    assert not batch["has_dipole"].any()

    missing = rows([*formulas, [8, 8]])
    missing.loc[3, "energy"] = np.nan  # such rows can still have forces
    assert qt.fit_reference(missing)["low"] == pytest.approx(eps["low"])

    with pytest.warns(UserWarning, match="only 1 independent formulas"):
        qt.fit_reference(rows([[8, 1, 1]] * 3))
    with pytest.raises(ValueError, match=r"test has elements \[6\] without"):
        qt.write_cotrain_energies(rows([[8, 1, 1], [1, 1]]), rows([[6, 1, 1]]), tmp_path)
    assert len(CompactTEStore(tmp_path, "test", eps, ["low", "high"])) == 2


def test_rewriting_files_replaces_processed_data(monomers, dimers, fsapt, tmp_path):
    def sizes():
        common = dict(
            ds_root=str(tmp_path), ds_spec_type="qca", ignore_database_null=False
        )
        ap2 = dict(atom_model=AtomModel().model, ds_skip_compile=True, **common)
        return (
            len(AtomModel(**common).dataset),
            [len(d) for d in APNet2_AM_Model(**ap2).dataset],
            [len(d) for d in APNet2_AM_Model(ds_type="fsapt_energies", **ap2).dataset],
        )

    waters = qt.mbis_monomers(monomers[1], SPEC)
    sapt = qt.sapt_dimers(dimers, SPEC)
    qt.write_monomers(waters, tmp_path)
    qt.write_dimers(sapt[:4], sapt[4:], tmp_path)
    qt.write_fsapt_fragments(fsapt[:9], fsapt[9:], tmp_path)
    assert sizes() == (10, [4, 2], [9, 3])
    qt.write_monomers(waters[:5], tmp_path)
    qt.write_dimers(sapt[:2], sapt[2:3], tmp_path)
    qt.write_fsapt_fragments(fsapt[:3], fsapt[3:5], tmp_path)
    assert sizes() == (5, [2, 1], [3, 2])


def test_fragment_indices_become_monomer_indices(fsapt, tmp_path):
    """Dimer atoms are 1-based, so monomer B's first atom is nA + 1."""
    path = tmp_path / "fsapt.pkl"
    fsapt.to_pickle(path)
    *_, frag1, frag2 = util.load_dimer_dataset(
        path, columns=["F-Total"], return_qcel_mols=False, return_fragment_indices=True
    )
    assert frag1[0] == [0, 1, 2]
    assert frag2[:3] == [[0, 1, 2], [3, 4], [0, 1, 2, 3, 4]]


def _fsapt_model(fsapt, root):
    qt.write_fsapt_fragments(*qt.split_by_entry(fsapt, test_fraction=0.25), root)
    torch.manual_seed(0)
    return APNet2_AM_Model(
        atom_model=AtomModel().model,
        ds_root=str(root),
        ds_spec_type="qca",
        ds_type="fsapt_energies",
        ignore_database_null=False,
        ds_skip_compile=True,
    )


def test_ap2_fragment_energies_match_the_pair_table(fsapt, tmp_path):
    """Batched fragment sums equal sums over predict_qcel_mols' pair energies,
    and disjoint fragments add up to the dimer."""
    model = _fsapt_model(fsapt, tmp_path)
    data = [model.dataset[1][i] for i in range(len(model.dataset[1]))]
    batch = ap3_fused_fsapt_collate_update(data).to(model.device)
    model.model.eval()
    with torch.no_grad():
        outputs = model.model(batch)
    fragments = sum_fragment_pairs(batch, *outputs[1:4]).cpu().numpy()

    test_entry = qt.split_by_entry(fsapt, test_fraction=0.25)[1]["entry_name"][0]
    molecule = _dimer(0.1 * int(test_entry.removeprefix("dimer")))
    dimer, pairs = model.predict_qcel_mols([molecule], return_pairs=True)
    for item, energy in zip(data, fragments):
        expected = pairs[0][:, item.frag1_ind][:, :, item.frag2_ind].sum((1, 2))
        np.testing.assert_allclose(energy, expected, rtol=1e-4, atol=1e-5)
    sizes = [len(item.frag2_ind) for item in data]
    parts = fragments[[sizes.index(3), sizes.index(2)]].sum(0)
    np.testing.assert_allclose(parts, fragments[sizes.index(5)], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(parts, dimer[0], rtol=1e-4, atol=1e-5)


def test_ap2_finetunes_on_fsapt_fragments(fsapt, tmp_path):
    model = _fsapt_model(fsapt, tmp_path)
    assert isinstance(model.dataset[0], ap3_fused_fsapt_module_dataset_lmdb)
    assert [len(d) for d in model.dataset] == [9, 3]
    model.model(model.example_input())  # materialize the lazy first layers
    model.freeze_parameters_except_readouts()
    embed = model.model.embed_layer.weight.detach().clone()
    readout = model.model.readout_layer_exch[0].weight.detach().clone()
    model.train(
        n_epochs=3,
        lr=1e-3,
        skip_compile=True,
        dataloader_num_workers=0,
        pretrain_test_loss=False,
    )
    assert torch.equal(embed, model.model.embed_layer.weight)
    assert not torch.equal(readout, model.model.readout_layer_exch[0].weight)


@pytest.mark.parametrize("option", [{"world_size": 2}, {"transfer_learning": True}])
def test_unsupported_fsapt_training_options_raise(fsapt, tmp_path, option):
    with pytest.raises(NotImplementedError, match="F-SAPT"):
        _fsapt_model(fsapt, tmp_path).train(n_epochs=1, **option)


def test_adding_a_round_of_data_after_training(monomers, dimers, tmp_path):
    """Collect, split, train, collect more, extend, and continue training."""
    common = dict(ds_root=str(tmp_path), ds_spec_type="qca", ignore_database_null=False)
    fit = dict(n_epochs=1, skip_compile=True, dataloader_num_workers=0)

    def train_round(number, atom_start=None, pair_start=None):
        atom = AtomModel(pre_trained_model_path=atom_start, **common)
        atom.train(model_path=str(tmp_path / f"am{number}.pt"), batch_size=2, **fit)
        pair = APNet2_AM_Model(
            atom_model=atom.model,
            pre_trained_model_path=pair_start,
            ds_skip_compile=True,
            **common,
        )
        start = pair_start and {
            k: v.clone() for k, v in pair.model.state_dict().items()
        }
        pair.train(
            model_path=str(tmp_path / f"ap{number}.pt"), pretrain_test_loss=False, **fit
        )
        return pair, [len(d) for d in atom.dataset], [len(d) for d in pair.dataset], start

    thirds = {"train": 0.5, "val": 0.25, "test": 0.25}
    waters = qt.mbis_monomers(monomers[1], SPEC)
    qt.write_monomers(**splits.split(waters[:4], "entry", thirds), root=tmp_path)
    first = qt.sapt_dimers(dimers, SPEC, [f"dimer{i}" for i in range(4)])
    qt.write_dimers(**splits.split(first, "entry", thirds), root=tmp_path)
    assert train_round(0)[1:3] == ([2, 1], [2, 1])

    old = qt.read_split(tmp_path)
    # Four entries are collected again, as when a whole dataset is read anew.
    new = qt.sapt_dimers(dimers, SPEC)
    qt.write_dimers(**splits.extend(old, new, "entry"), root=tmp_path)
    atoms = qt.read_split(tmp_path, "monomers")
    atoms = splits.extend(atoms, waters, "entry", thirds, of="total")
    qt.write_monomers(**atoms, root=tmp_path)
    pair, atom_sizes, pair_sizes, start = train_round(
        1, str(tmp_path / "am0.pt"), str(tmp_path / "ap0.pt")
    )
    assert (atom_sizes, pair_sizes) == ([4, 3], [4, 1])
    saved = torch.load(tmp_path / "ap0.pt", weights_only=True)["model_state_dict"]
    assert start.keys() == saved.keys()
    assert all(torch.equal(start[k].cpu(), saved[k]) for k in saved)

    parts = qt.read_split(tmp_path)
    for name in ("val", "test"):
        assert list(parts[name]["entry_name"]) == list(old[name]["entry_name"])
    train = parts["train"]
    assert set(train.loc[train["round"] == 1, "entry_name"]) == {"dimer4", "dimer5"}

    molecules, labels = util.load_dimer_dataset(
        tmp_path / "raw" / "dimers_qca_test.pkl",
        columns=["Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"],
    )
    assert np.shape(pair.predict_qcel_mols(molecules, batch_size=1)) == labels.shape


@pytest.mark.parametrize("kind", ["dimers", "fsapt", "monomers"])
def test_val_picks_the_checkpoint_when_written(kind, monomers, dimers, fsapt, tmp_path):
    """The models take val as their second dataset, and test without a val."""
    rows, write, options = {
        "dimers": (qt.sapt_dimers(dimers, SPEC)[:4], qt.write_dimers, {}),
        "fsapt": (fsapt, qt.write_fsapt_fragments, {"ds_type": "fsapt_energies"}),
        "monomers": (qt.mbis_monomers(monomers[1], SPEC)[:4], qt.write_monomers, None),
    }[kind]
    names = rows["entry_name"].unique()
    parts = {
        split: rows[rows["entry_name"].isin(chosen)]
        for split, chosen in {
            "train": names[:1], "val": names[1:2], "test": names[2:4]
        }.items()
    }
    common = dict(ds_root=str(tmp_path), ds_spec_type="qca", ignore_database_null=False)

    def second_dataset():
        if options is None:
            return AtomModel(**common).dataset[1]
        model = APNet2_AM_Model(
            atom_model=AtomModel().model, ds_skip_compile=True, **options, **common
        )
        return model.dataset[1]

    write(train=parts["train"], test=parts["test"], root=tmp_path)
    data = second_dataset()
    assert len(data) == len(parts["test"])
    del data
    write(**parts, root=tmp_path)
    data = second_dataset()
    assert len(data) == len(parts["val"])
    item, row = data[0], parts["val"].iloc[0]
    coordinates = (item.R, row["R"]) if options is None else (item.RB, row["RB"])
    np.testing.assert_allclose(*coordinates, atol=1e-5)
    # Leaving val out again would silently train and test on another split.
    with pytest.raises(ValueError, match="already has"):
        write(train=parts["train"], test=parts["test"], root=tmp_path)


@pytest.mark.parametrize("model_class", [APNet3_AtomType_Model, APNet3D3_AtomType_Model])
def test_ap3_models_use_the_fsapt_val_split(model_class, fsapt, tmp_path):
    qt.write_fsapt_fragments(
        train=fsapt[:3], val=fsapt[3:6], test=fsapt[6:], root=tmp_path
    )
    model = model_class(
        pre_trained_model_path=AP3_PATH,
        ds_root=str(tmp_path),
        ds_spec_type="qca",
        ds_type="fsapt_energies",
        ignore_database_null=False,
        use_precomputed_classical=False,
        ds_skip_compile=True,
        use_GPU=False,
    )
    assert [len(d) for d in model.dataset] == [3, 3]
    np.testing.assert_allclose(model.dataset[1][0].RB, fsapt["RB"][3], atol=1e-5)


@pytest.mark.parametrize("ds_class_type", ["pt", "lmdb"])
@pytest.mark.parametrize(
    "model_class, checkpoint, precomputed",
    [
        (APNet3_AtomType_Model, AP3_PATH, False),
        (APNet3_AtomType_Model, AP3_PATH, True),
        (APNet3D3_AtomType_Model, AP3_PATH, False),
        (APNet3D3_AtomType_Model, AP3_PATH, True),
        (APNet3_Variant_Model, None, False),  # the checkpoint does not fit it
    ],
)
def test_ap3_models_keep_the_written_dimer_split(
    model_class, checkpoint, precomputed, ds_class_type, dimers, tmp_path
):
    """They used to pool every split and draw a new one, test dimers included."""
    df = qt.sapt_dimers(dimers, SPEC)

    def splits_read():
        model = model_class(
            pre_trained_model_path=checkpoint,
            ds_root=str(tmp_path),
            ds_spec_type="qca",
            ds_class_type=ds_class_type,
            ignore_database_null=False,
            use_precomputed_classical=precomputed,
            ds_skip_compile=True,
            use_GPU=False,
        )
        assert isinstance(model.dataset, list)
        return [sorted(float(item.RB[0, 2]) for item in d) for d in model.dataset]

    def written(rows):
        return pytest.approx(sorted(r[0, 2] for r in rows["RB"]), abs=1e-5)

    qt.write_dimers(train=df[:2], test=df[2:4], root=tmp_path)
    assert splits_read() == [written(df[:2]), written(df[2:4])]
    # Adding data must replace what the models cached, and val must be used.
    qt.write_dimers(train=df[:3], val=df[4:], test=df[3:4], root=tmp_path)
    assert splits_read() == [written(df[:3]), written(df[4:])]


@pytest.mark.parametrize("precomputed", [False, True])
def test_ap3d3_trains_on_qca_dimers(precomputed, dimers, tmp_path, capsys):
    df = qt.sapt_dimers(dimers, SPEC)
    qt.write_dimers(train=df[:3], val=df[3:4], test=df[4:], root=tmp_path)
    model = APNet3D3_AtomType_Model(
        pre_trained_model_path=AP3_PATH,
        ds_root=str(tmp_path),
        ds_spec_type="qca",
        ignore_database_null=False,
        use_precomputed_classical=precomputed,
        ds_skip_compile=True,
        use_GPU=False,
    )
    before = [p.detach().clone() for p in model.model.parameters()]
    model.train(n_epochs=1, lr=1e-4, skip_compile=True, dataloader_num_workers=0)
    assert "Training on 3 samples, Testing on 1 samples" in capsys.readouterr().out
    after = list(model.model.parameters())
    assert all(torch.isfinite(p).all() for p in after)
    assert any(not torch.equal(a, b) for a, b in zip(before, after))


def test_rewriting_dimers_keeps_the_fsapt_cache(dimers, fsapt, tmp_path):
    df = qt.sapt_dimers(dimers, SPEC)
    qt.write_dimers(df[:4], df[4:], tmp_path)
    qt.write_fsapt_fragments(fsapt[:9], fsapt[9:], tmp_path)
    open_dataset = _split_all_dataset(ap3_fused_fsapt_module_dataset_lmdb, tmp_path)
    qt.write_dimers(df[:2], df[2:3], tmp_path)
    assert Path(open_dataset.lmdb_path).exists()
    assert len(open_dataset) == 12


@pytest.mark.parametrize("dataset_class", SAPT_DATASETS)
def test_each_split_can_be_loaded(dataset_class, dimers, tmp_path):
    df = qt.sapt_dimers(dimers, SPEC)
    options = dict(spec_type="qca", atom_model=AtomModel(), skip_compile=True)
    qt.write_dimers(df[:3], df[3:4], tmp_path)
    with pytest.raises(FileNotFoundError, match="dimers_qca_val"):
        dataset_class(str(tmp_path), split="val", **options)
    qt.write_dimers(train=df[:3], val=df[3:4], test=df[4:], root=tmp_path)
    sizes = {
        split: len(dataset_class(str(tmp_path), split=split, **options))
        for split in ("train", "val", "test", "all")
    }
    assert sizes == {"train": 3, "val": 1, "test": 2, "all": 6}


def test_atom_model_keeps_a_written_monomer_split(monomers, tmp_path):
    waters = qt.mbis_monomers(monomers[1], SPEC)
    qt.write_monomers(waters[:7], tmp_path, test=waters[7:])
    options = dict(ds_root=str(tmp_path), ds_spec_type="qca", ignore_database_null=False)
    for reprocess in (False, True):
        train, test = AtomModel(ds_force_reprocess=reprocess, **options).dataset
        positions = [item.R.numpy() for item in (*train, *test)]
        np.testing.assert_allclose(positions, np.stack(waters["R"]), atol=1e-5)
        assert (len(train), len(test)) == (7, 3)
    # Testing mode reads one file for every split, so it must stay one dataset.
    waters.to_pickle(tmp_path / "raw" / "testing.pkl")
    model = AtomModel(ds_testing=True, ds_max_size=10, **options)
    assert not isinstance(model.dataset, list)
    # Writing everything to one file would make AtomModel draw a new split.
    with pytest.raises(ValueError, match="pass test="):
        qt.write_monomers(waters, tmp_path)


def test_interrupted_write_keeps_the_old_split(dimers, tmp_path):
    df = qt.sapt_dimers(dimers, SPEC)
    qt.write_dimers(df[:4], df[4:], tmp_path)
    unpicklable = df[4:].assign(note=[lambda: None] * 2)
    with pytest.raises((AttributeError, pickle.PicklingError)):
        qt.write_dimers(df[:2], unpicklable, tmp_path)
    assert [len(d) for d in qt.read_split(tmp_path).values()] == [4, 2]


HF, MP2 = "HF/jun-cc-pVDZ/CP", "MP2/jun-cc-pVDZ/CP"


def _manybody(energies, shift=0.0):
    """Stand-in for a qcportal manybody dataset; `energies` in kcal/mol."""
    records = [
        SimpleNamespace(
            initial_molecule=_dimer(0.1 * int(name[5:]) + shift),
            properties={
                "results": {"cp_corrected_interaction_energy": energy / HARTREE}
            },
        )
        for name, energy in energies.items()
    ]
    return SimpleNamespace(
        name="fake",
        specification_names=[SPEC],
        iterate_records=lambda entry_names, specification_names, status: (
            (name, SPEC, record)
            for name, record in zip(energies, records)
            if entry_names is None or name in entry_names
        ),
    )


def _levels(n=6, shift=0.0):
    """HF - MP2 is 0.5 + i for dimer i."""
    return qt.combine_levels(
        {
            HF: qt.interaction_energies(
                _manybody({f"dimer{i}": -1.0 for i in range(n)}, shift), SPEC
            ),
            MP2: qt.interaction_energies(
                _manybody({f"dimer{i}": -1.5 - i for i in range(n)}, shift), SPEC
            ),
        }
    )


def test_interaction_energies_units_and_missing_correction():
    ds = _manybody({"dimer0": -2.0})
    row = qt.interaction_energies(ds, SPEC).iloc[0]
    assert row["IE"] == pytest.approx(-2.0)
    assert (row["TQA"], row["TQB"]) == (0, 1)
    with pytest.raises(ValueError, match="nocp"):
        qt.interaction_energies(ds, SPEC, bsse="nocp")


def test_combine_levels_matches_dimers_by_name(dimers, capsys):
    """A level can be a SAPT total; dimers without every level are left out."""
    sapt = qt.sapt_dimers(dimers, SPEC)  # dimer0 to dimer5
    ie = qt.interaction_energies(_manybody({"dimer4": -4.0, "dimer1": -1.0}), SPEC)
    df = qt.combine_levels({"SAPT0": sapt, MP2: ie.iloc[::-1]})
    assert list(df["entry_name"]) == ["dimer1", "dimer4"]
    np.testing.assert_allclose(df[MP2], [-1.0, -4.0])
    np.testing.assert_allclose(df["SAPT0"], -2.5)
    assert "SAPT0: left out 4 dimers" in capsys.readouterr().out


def test_combine_levels_needs_the_same_geometry():
    levels = [
        qt.interaction_energies(_manybody({"dimer0": -1.0}, shift), SPEC)
        for shift in (0.0, 0.01)
    ]
    with pytest.raises(ValueError, match="different dimer or geometry"):
        qt.combine_levels(dict(zip((HF, MP2), levels)))
    # The orientation does not matter.
    turned = levels[0].copy()
    for column in ("RA", "RB"):
        turned[column] = [R[:, [2, 0, 1]] + 5.0 for R in turned[column]]
    assert len(qt.combine_levels({HF: levels[0], MP2: turned})) == 1
    with pytest.raises(ValueError, match="two levels"):
        qt.combine_levels({HF: levels[0]})


def test_combine_levels_names_a_level_without_rows():
    done = qt.interaction_energies(_manybody({"dimer0": -1.0}), SPEC)
    for levels in ({HF: done, MP2: done.iloc[:0]}, {MP2: pd.DataFrame(), HF: done}):
        with pytest.raises(ValueError, match=f"{re.escape(MP2)}.* has no rows"):
            qt.combine_levels(levels)


def test_write_levels_rejects_missing_energies(tmp_path):
    df = _levels()
    df.loc[2, MP2] = np.nan
    with pytest.raises(ValueError, match="train has dimers without"):
        qt.write_levels(df.iloc[:4], df.iloc[4:], tmp_path)


def _dapnet2(root, seed=0, **options):
    """A dAPNet2 on a small random backbone."""
    torch.manual_seed(seed)
    backbone = APNet2Model(atom_model=AtomModel(use_GPU=False).model, use_GPU=False)
    backbone.model(**backbone.example_input())  # sets the lazy layers' sizes
    return dAPNet2Model(
        apnet2_model=backbone,
        ds_root=str(root),
        ds_spec_type="qca",
        ds_m1=HF,
        ds_m2=MP2,
        ignore_database_null=False,
        use_GPU=False,
        **options,
    )


def _label(dataset):
    return [round(float(y), 4) for batch in dataset for y in batch.y]


def test_dapnet2_trains_on_the_difference_of_two_levels(tmp_path):
    df = _levels()
    qt.write_levels(df.iloc[:3], df.iloc[4:], tmp_path, val=df.iloc[3:4])
    model = _dapnet2(tmp_path)
    train, selection = model.dataset
    assert _label(train) == [0.5, 1.5, 2.5]
    assert _label(selection) == [3.5]  # val picks the epoch
    path = tmp_path / "dap2.pt"
    model.train(
        n_epochs=8, lr=1e-3, model_path=str(path), skip_compile=True,
        dataloader_num_workers=0,
    )
    molecules, _ = util.load_dimer_dataset(
        tmp_path / "raw" / "levels_qca_test.pkl", columns=[HF, MP2]
    )
    loaded = dAPNet2Model(
        apnet2_model=model.apnet2_model, pre_trained_model_path=str(path), use_GPU=False
    )
    assert np.isfinite(loaded.predict_qcel_mols(molecules, batch_size=2)).all()


def test_dapnet2_accepts_batches_without_short_range_pairs(tmp_path):
    far = _levels(shift=30.0)
    qt.write_levels(far.iloc[:4], far.iloc[4:], tmp_path)
    model = _dapnet2(tmp_path)
    assert model.dataset[0][0].h_AB.shape[0] == 0
    model.train(
        n_epochs=1, lr=1e-3, skip_compile=True, dataloader_num_workers=0
    )  # fmt: skip
    molecules, _ = util.load_dimer_dataset(
        tmp_path / "raw" / "levels_qca_test.pkl", columns=[HF, MP2]
    )
    np.testing.assert_array_equal(model.predict_qcel_mols(molecules, batch_size=2), 0)


def test_dapnet2_features_follow_the_files_and_the_backbone(tmp_path):
    df = _levels()
    qt.write_levels(df.iloc[:4], df.iloc[4:], tmp_path)
    first = _dapnet2(tmp_path).dataset[0][0].h_AB
    assert torch.equal(_dapnet2(tmp_path).dataset[0][0].h_AB, first)
    other = _dapnet2(tmp_path, seed=1).dataset[0][0].h_AB
    assert not torch.allclose(other, first)
    # New rows replace the stored features and labels.
    qt.write_levels(df.iloc[1:4], df.iloc[4:], tmp_path)
    train = _dapnet2(tmp_path).dataset[0]
    assert _label(train) == [1.5, 2.5, 3.5]
    assert train[0].h_AB.shape[0] == first.shape[0] * 3 // 4


def test_dapnet2_qca_files_need_a_backbone(tmp_path):
    df = _levels()
    qt.write_levels(df.iloc[:4], df.iloc[4:], tmp_path)
    with pytest.raises(ValueError, match="needs apnet_model"):
        dAPNet2Model(
            ds_root=str(tmp_path), ds_spec_type="qca", ds_m1=HF, ds_m2=MP2,
            ignore_database_null=False, use_GPU=False,
        )


def test_dapnet2_feature_key_needs_weights_and_follows_the_cutoffs():
    atom_model = AtomModel(use_GPU=False).model
    keys = set()
    for r_cut in (5.0, 4.0):
        torch.manual_seed(0)
        backbone = APNet2Model(atom_model=atom_model, r_cut=r_cut, use_GPU=False)
        with pytest.raises(ValueError, match="no weights yet"):
            _feature_key(backbone)
        backbone.model(**backbone.example_input())
        keys.add(_feature_key(backbone))
        assert _feature_key(backbone) in keys
    assert len(keys) == 2

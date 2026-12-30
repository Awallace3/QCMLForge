"""A folder of QCSchema results can replace a QCArchive dataset."""

import json

import numpy as np
import pytest
import qcelemental as qcel

from qcmlforge import qca_training as qt
from qcmlforge import qcschema

WATER = "O 0.0 0.0 0.0\nH 0.76 0.0 0.5\nH -0.76 0.0 0.5"
DIMER = f"0 1\n{WATER}\n--\n1 1\nNa 0.0 0.0 -2.5"
TERMS = {"total": -4e-3, "elst": -5e-3, "exch": 3e-3, "ind": -1e-3, "disp": -1e-3}


def _result(text=DIMER, source="qcvars", keywords=None, version=1, **extras):
    """A psi4 SAPT0 result as QCEngine (qcvars) or QCArchive would store it."""
    molecule = qcel.models.Molecule.from_data(text + "\nunits angstrom", dtype="psi4")
    names = {f"sapt {term} energy": value for term, value in TERMS.items()}
    if source == "qcvars":
        names = {name.upper(): value for name, value in names.items()}
    specification = {
        "model": {"method": "SAPT0", "basis": "jun-cc-pVDZ"},
        "keywords": keywords or {},
    }
    result = {
        "success": True,
        "molecule": json.loads(molecule.json()),
        "return_result": TERMS["total"],
        "extras": {source: names, **extras},
    }
    if version == 2:
        return result | {"input_data": {"specification": specification}}
    return result | specification


def _write(folder, **results):
    for name, result in results.items():
        (folder / f"{name}.json").write_text(json.dumps(result))


@pytest.mark.parametrize("source", ["qcvars", "extra_properties"])
@pytest.mark.parametrize("version", [1, 2])
def test_folder_replaces_a_dataset(source, version, tmp_path):
    _write(
        tmp_path,
        b=_result(source=source, version=version),
        a=_result(source=source, version=version),
    )
    ds = qcschema.load_folder(tmp_path)
    assert ds.specification_names == ["sapt0/jun-cc-pvdz"]
    df = qt.sapt_dimers(ds, "sapt0/jun-cc-pvdz")
    assert list(df["entry_name"]) == ["a", "b"]
    row = df.iloc[0]
    assert row["Elst_aug"] == pytest.approx(-5e-3 * qt.HARTREE_TO_KCALMOL)
    assert (list(row["ZA"]), list(row["ZB"])) == ([8, 1, 1], [11])
    assert (row["TQA"], row["TQB"]) == (0, 1)
    np.testing.assert_allclose(
        np.linalg.norm(row["RA"][0] - row["RB"][0]), 2.5, atol=1e-6
    )
    assert len(qt.sapt_dimers(ds, "sapt0/jun-cc-pvdz", ["b"])) == 1


@pytest.mark.parametrize("version", [1, 2])
def test_gradients_of_other_programs(version, tmp_path):
    """They fill the standard fields and leave out psi4's variables."""
    gradient = np.arange(12.0).reshape(4, 3)
    result = _result(version=version) | {
        "return_result": gradient.ravel().tolist(),
        "properties": {"return_energy": -2.0},
        "extras": {},
    }
    inputs = result["input_data"]["specification"] if version == 2 else result
    inputs["driver"] = "gradient"
    _write(tmp_path, a=result)
    ds = qcschema.load_folder(tmp_path)
    row = qt.total_energies(ds, "sapt0/jun-cc-pvdz").iloc[0]
    assert row["energy"] == pytest.approx(-2 * qt.HARTREE_TO_EV)
    np.testing.assert_allclose(row["forces"], -51.4220675 * gradient, rtol=1e-6)
    assert np.isnan(row["dipole"]).all()


def test_unfinished_and_other_files_are_skipped(tmp_path, capsys):
    failed = {"success": False, "error": {}, "input_data": {}}
    _write(tmp_path, good=_result(), failed=failed, other=[1, 2])
    (tmp_path / "cut.json").write_text('{"success": true, "mol')
    ds = qcschema.load_folder(tmp_path)
    assert ds.entry_names == ["good"]
    assert "Skipped 3 files" in capsys.readouterr().out


def test_folder_without_results_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no finished QCSchema results"):
        qcschema.load_folder(tmp_path)


def test_monomers_are_not_taken_as_dimers(tmp_path, capsys):
    _write(tmp_path, dimer=_result(), monomer=_result(f"0 1\n{WATER}"))
    df = qt.sapt_dimers(qcschema.load_folder(tmp_path), "sapt0/jun-cc-pvdz")
    assert list(df["entry_name"]) == ["dimer"]
    assert "Skipped 1 records: not 2 fragment(s)" in capsys.readouterr().out


def test_mixed_keywords_give_a_warning(tmp_path):
    _write(tmp_path, a=_result(), b=_result(keywords={"freeze_core": True}))
    with pytest.warns(UserWarning, match="2 different sets of keywords"):
        qcschema.load_folder(tmp_path)


def test_saved_entry_name_and_attributes_are_restored(tmp_path):
    entry = {"name": "a/b c", "attributes": {"fragments_a": {"OH": [1, 2]}}}
    _write(tmp_path, a_b_c=_result(source="extra_properties", qca_entry=entry))
    (found,) = qcschema.load_folder(tmp_path).iterate_entries()
    assert found.name == "a/b c"
    assert found.attributes == entry["attributes"]


FIELD = [[-0.8, 0.0, 0.0, -9.0], [0.4, 1.0, 0.0, -9.5], [0.4, -1.0, 0.0, -9.5]]
KEYWORDS = {"function_kwargs": {"external_potentials": {"B": FIELD}}}
NUMBERS = {"B": [8, 1, 0]}


def test_input_extras_become_attributes_of_the_entry():
    pytest.importorskip("qcportal")
    result = _result()
    atomic_input = {
        "molecule": result["molecule"],
        "driver": "energy",
        "model": result["model"],
        "keywords": {"freeze_core": "true", **KEYWORDS},
        "extras": {"external_atomic_numbers": NUMBERS},
    }
    entry = qcschema.singlepoint_entry("a", atomic_input, {"role": "cx"})
    assert entry.additional_keywords == KEYWORDS  # freeze_core: specification
    assert entry.attributes == {"external_atomic_numbers": NUMBERS, "role": "cx"}
    assert not entry.molecule.extras


@pytest.mark.parametrize("where", ["qcengine", "qcarchive"])
@pytest.mark.parametrize("version", [1, 2])
def test_charges_and_their_elements_are_read_back(where, version, tmp_path, recwarn):
    numbers = {"external_atomic_numbers": NUMBERS}
    extras = numbers if where == "qcengine" else {
        "qca_entry": {"name": "a", "attributes": numbers}
    }  # fmt: skip
    result = _result(keywords=KEYWORDS, version=version, **extras)
    if (where, version) == ("qcengine", 2):  # only the input has them
        del result["extras"]["external_atomic_numbers"]
        result["input_data"]["specification"]["extras"] = numbers
    _write(tmp_path, a=result, b=_result(version=version))
    df = qcschema.external_potentials(qcschema.load_folder(tmp_path))
    assert not recwarn.list  # a field is no other level of theory
    assert list(df["entry_name"]) == ["a", "b"]
    assert list(df["external_potentials"]) == [{"B": FIELD}, None]
    assert list(df["external_atomic_numbers"]) == [NUMBERS, None]


def test_counterpoise_monomers_have_no_external_potentials(tmp_path, capsys):
    ghosted = _result(keywords=KEYWORDS)
    ghosted["molecule"]["real"] = [True, True, True, False]
    _write(tmp_path, cx=_result(), prot=ghosted, monomer=_result(f"0 1\n{WATER}"))
    df = qcschema.external_potentials(qcschema.load_folder(tmp_path))
    assert list(df["entry_name"]) == ["cx"]
    assert "Skipped 2 entries" in capsys.readouterr().out

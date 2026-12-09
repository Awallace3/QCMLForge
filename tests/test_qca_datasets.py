import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from qcmlforge import qca_datasets as qd

H2KCAL = qd.HARTREE_TO_KCALMOL
CDK2_SYSTEMS = Path.home() / "projects/lilly/example-fsapt-psi4/cdk2_qm1res/systems"


class FakeDataset:
    """Stores what an example creates; `make_record` plays the managers."""

    def __init__(self, dataset_type, make_record):
        self.dataset_type = dataset_type
        self.make_record = make_record
        self.entries, self.specifications = [], {}
        self.tag = self.status_checked = None

    def add_entries(self, entries):
        self.entries.extend(entries)

    def add_specification(self, name, specification):
        self.specifications[name] = specification

    def submit(self, tag, specification_names=None):
        self.tag = tag
        self.submitted_specs = specification_names

    def status_table(self):
        self.status_checked = True
        return "status table"

    def iterate_records(self, status, specification_names=None):
        assert status == "complete"
        for entry in self.entries:
            for name, spec in self.specifications.items():
                if specification_names and name not in specification_names:
                    continue
                record = self.make_record(entry, spec)
                if record is not None:
                    yield entry.name, name, record


class FakeClient:
    def __init__(self, make_record=lambda entry, spec: None):
        self.make_record = make_record
        self.datasets = []

    def add_dataset(self, dataset_type, name, description, existing_ok):
        assert existing_ok
        ds = FakeDataset(dataset_type, self.make_record)
        self.datasets.append(ds)
        return ds


def _run(example, make_record, **kwargs):
    client = FakeClient(make_record)
    df = example(client, tag="test-tag", **kwargs)
    (ds,) = client.datasets
    assert ds.tag == "test-tag" and ds.status_checked
    return ds, df


def test_dft_lifecycle_energy_and_gradient():
    def make_record(entry, spec):
        natom = len(entry.molecule.symbols)
        if spec.driver == "gradient":
            props, result = {"return_energy": -1.0}, np.ones(3 * natom)
        else:
            props = {"return_energy": -1.0, "mbis charges": [[0.1]] * natom}
            result = -1.0
        return SimpleNamespace(
            properties=props,
            return_result=result,
            specification=spec,
            molecule=entry.molecule,
        )

    ds, df = _run(qd.dft_singlepoint_example, make_record)
    assert [e.name for e in ds.entries] == ["ALA-ALA-c00", "ALA-ALA-c01"]
    assert {s.driver for s in ds.specifications.values()} == {"energy", "gradient"}
    assert all(e.molecule.get_molecular_formula() == "C9H17N3O3" for e in ds.entries)
    assert len(df) == 4 and set(df["natoms"]) == {32}
    is_grad = df["gradient"].notna()
    grad = df[is_grad]
    assert all(g.shape == (32, 3) for g in grad["gradient"])
    assert grad["mbis_charges"].isna().all()
    energy = df[~is_grad]
    assert all(len(q) == 32 for q in energy["mbis_charges"])


def test_saptdft_lifecycle_components_in_kcal():
    terms = {"total": -0.24, "elst": -0.22, "exch": 0.02, "ind": -0.03, "disp": -0.01}
    props = {f"sapt {t} energy": v for t, v in terms.items()}
    props |= {"sapt dft grac shift a": 0.078, "sapt dft grac shift b": 0.077}

    ds, df = _run(
        qd.saptdft_singlepoint_example,
        lambda entry, spec: SimpleNamespace(properties=props),
    )
    (spec,) = ds.specifications.values()
    assert spec.method == "sapt(dft)-d4(i)"
    assert spec.keywords["USE_CUEST"] is True
    for entry in ds.entries:
        assert list(entry.molecule.fragment_charges) == [0.0, 0.0]
        assert len(entry.molecule.symbols) == 38
    assert len(df) == 2
    for term, value in terms.items():
        assert df[term].tolist() == pytest.approx([value * H2KCAL] * 2)
    assert df["grac_shift_a"].tolist() == [0.078, 0.078]


def test_manybody_lifecycle_reads_cp_ie():
    def make_record(entry, spec):
        ie = -0.0073 if entry.name.endswith("0.90") else -0.0078
        return SimpleNamespace(
            properties={"results": {"cp_corrected_interaction_energy": ie}}
        )

    ds, df = _run(qd.manybody_ie_example, make_record)
    assert ds.dataset_type == "manybody"
    (spec,) = ds.specifications.values()
    assert spec.program == "qcmanybody"
    assert [b.value for b in spec.bsse_correction] == ["cp"]
    assert spec.levels[1].keywords["guess"] == "SAD"
    for entry in ds.entries:
        assert entry.initial_molecule.get_molecular_formula() == "H4O2"
        assert len(entry.initial_molecule.fragments) == 2
    assert df["cp_ie"].tolist() == pytest.approx([-0.0073 * H2KCAL, -0.0078 * H2KCAL])
    assert df["benchmark"].tolist() == [-4.57, -4.88]


def test_manybody_before_completion_returns_empty_frame():
    _, df = _run(qd.manybody_ie_example, lambda entry, spec: None)
    assert df.empty


def _write_system(root: Path, name: str, field) -> Path:
    """A minimal SPARCLE-QC qca.json: two-atom complex, protein-owned field."""
    mol = {
        "symbols": ["He", "Ne"],
        "geometry": [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],
        "molecular_charge": 0.0,
        "molecular_multiplicity": 1,
    }
    record = {"meta": {"name": name}}
    for role, real, rows in (
        ("cx", [True, True], field),
        ("lig", [True, False], []),
        ("prot", [False, True], field),
    ):
        record[role] = {
            "molecule": {**mol, "real": real},
            "external_potential": rows,
        }
    system = root / name
    system.mkdir()
    (system / "qca.json").write_text(json.dumps(record))
    return system


def test_qmmm_lifecycle_field_placement_and_ie(tmp_path):
    field = [[0.5, 1.0, 2.0, 3.0], [-0.5, -1.0, -2.0, -3.0]]
    dirs = [_write_system(tmp_path, n, field) for n in ("sysA", "sysB")]
    energies = {"sysA-cx": -3.0, "sysA-lig": -1.0, "sysA-prot": -1.99}

    def make_record(entry, spec):  # sysB is still running
        if entry.name not in energies:
            return None
        return SimpleNamespace(properties={"return_energy": energies[entry.name]})

    ds, df = _run(qd.cdk2_qmmm_example, make_record, system_dirs=dirs)
    assert [e.name for e in ds.entries] == [
        f"{s}-{r}" for s in ("sysA", "sysB") for r in ("cx", "lig", "prot")
    ]
    for entry in ds.entries:
        potentials = entry.additional_keywords.get("function_kwargs", {}).get(
            "external_potentials"
        )
        assert potentials == (None if entry.name.endswith("-lig") else {"B": field})
    assert list(ds.entries[1].molecule.real) == [True, False]
    (spec_name, spec), = ds.specifications.items()
    assert spec.keywords["USE_CUEST"] is True
    assert ds.submitted_specs == [spec_name]
    assert df["system"].tolist() == ["sysA"]
    assert df["ie"].tolist() == pytest.approx([-0.01 * H2KCAL])


@pytest.mark.skipif(
    not (CDK2_SYSTEMS / "cdk2_0000/qca.json").exists(),
    reason="CDK2 SPARCLE-QC systems are only on the developer workstation",
)
def test_qmmm_real_cdk2_systems_build():
    ds, df = _run(
        qd.cdk2_qmmm_example,
        lambda entry, spec: None,
        system_dirs=[CDK2_SYSTEMS / "cdk2_0000", CDK2_SYSTEMS / "cdk2_0001"],
    )
    assert len(ds.entries) == 6 and df.empty
    cx = ds.entries[0]
    rows = cx.additional_keywords["function_kwargs"]["external_potentials"]["B"]
    assert len(rows) > 1000 and all(len(row) == 4 for row in rows)
    assert sum(cx.molecule.real) == 45 + 17  # ligand + one QM residue

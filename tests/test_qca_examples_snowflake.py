"""Run every qca_datasets example end to end on a throwaway QCFractal server.

The examples' own specifications run at STO-3G with stock conda-forge psi4
settings (the ``upstream_psi4=True`` default) on a FractalSnowflake. With 2
cores for each of the 20 workers (a 48-core workstation) it takes about a
minute; wB97M-V's VV10 term in the manybody example is the critical path. This
needs the optional server stack from ``examples/qca/environment.yml`` (qcfractal,
qcfractalcompute, psi4, qcmanybody, and PostgreSQL on PATH); without it the
module is skipped. The "qcarchive" job of GitHub CI has that environment.

    conda activate qcml-qca
    python -m pytest tests/test_qca_examples_snowflake.py -v
"""

import os
import pickle
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qcfractal")
pytest.importorskip("qcfractalcompute")
pytest.importorskip("psi4")
pytest.importorskip("qcmanybody")

from qcfractal.snowflake import FractalSnowflake  # noqa: E402
from qcfractalcompute.config import (  # noqa: E402
    FractalComputeConfig,
    FractalServerSettings,
    LocalExecutorConfig,
)
from qcfractalcompute.process_targets import QCFComputeThread  # noqa: E402

from qcmlforge import qca_datasets as qd  # noqa: E402
from qcmlforge import qca_training as qt  # noqa: E402
from qcmlforge import qcschema  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_splinter_fsapt as splinter  # noqa: E402

pytestmark = [
    pytest.mark.qcarchive,
    pytest.mark.skipif(
        shutil.which("pg_ctl") is None,
        reason="FractalSnowflake needs PostgreSQL's pg_ctl on PATH",
    ),
]


def _run_all(client):
    """One pass over every example: the first submits, the second collects."""
    return {
        "dft": qd.dft_singlepoint_example(client, basis="sto-3g"),
        "saptdft": qd.saptdft_singlepoint_example(client, basis="sto-3g"),
        "mbis": qd.mbis_monomer_example(client, basis="sto-3g"),
        "fsapt": qd.fsapt_example(client, basis="sto-3g"),
        "manybody": qd.manybody_ie_example(client, basis="sto-3g"),
        "manybody_hf": qd.manybody_ie_example(client, method="HF", basis="sto-3g"),
        "qmmm": qd.qmmm_example(client, basis="sto-3g"),
    }


N_CORES = (
    len(os.sched_getaffinity(0))
    if hasattr(os, "sched_getaffinity")
    else os.cpu_count() or 1
)
N_WORKERS = min(20, N_CORES)  # 25 records plus 12 manybody children
CORES_PER_WORKER = min(4, N_CORES // N_WORKERS)


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    # The snowflake's built-in workers get 1 core each, so start it without
    # them and attach our own manager: more cores per worker, and a 1 s
    # heartbeat so the manybody children are claimed as soon as they exist.
    # Services (the manybody records) iterate every second instead of 10.
    snowflake = FractalSnowflake(
        compute_workers=0, extra_config={"service_frequency": 1}
    )
    base = tmp_path_factory.mktemp("qca_manager")
    manager = QCFComputeThread(
        FractalComputeConfig(
            base_folder=str(base),
            cluster="qcmlforge_test",
            update_frequency=1,
            server=FractalServerSettings(
                fractal_uri=snowflake.get_uri(), verify=False
            ),
            executors={
                "local": LocalExecutorConfig(
                    max_workers=N_WORKERS,
                    cores_per_worker=CORES_PER_WORKER,
                    memory_per_worker=2,
                    compute_tags=["*"],
                    scratch_directory=str(base),
                )
            },
        )
    )
    ready = threading.Event()
    manager.start(ready)
    ready.wait()
    try:
        client = snowflake.client()
        _run_all(client)
        assert snowflake.await_results(timeout=1200), "records did not finish"
        errors = [
            f"{r.id}: {r.error['error_message'][-500:]}"
            for r in client.query_records(status="error")
        ]
        assert not errors, "\n".join(errors)
        frames = _run_all(client)
        frames["client"] = client
        yield frames
    finally:
        manager.stop()
        snowflake.stop()


def test_dft_energy_gradient_and_mbis(frames):
    df = frames["dft"]
    assert len(df) == 4
    natoms = {"water_dimer": 6, "benzene": 12}
    for row in df.itertuples():
        assert row.natoms == natoms[row.entry]
        assert np.isfinite(row.energy)
        if row.specification.endswith("grad"):
            assert row.gradient.shape == (row.natoms, 3)
        else:
            assert row.mbis_charges.sum() == pytest.approx(0.0, abs=1e-3)
    energies = df.groupby("entry")["energy"]
    assert (energies.max() - energies.min()).max() < 1e-8  # same SCF both specs


def test_saptdft_components_sum_to_total(frames):
    df = frames["saptdft"].set_index("entry")
    assert sorted(df.index) == ["ammonia_dimer", "water_dimer"]
    parts = df[["elst", "exch", "ind", "disp"]].sum(axis=1)
    np.testing.assert_allclose(parts, df["total"], atol=1e-6)
    assert (df["total"] < 0).all()
    assert df[["grac_shift_a", "grac_shift_b"]].notna().all().all()


def test_manybody_cp_interaction_energies(frames):
    df = frames["manybody"].set_index("entry")
    assert sorted(df.index) == ["ammonia_dimer", "water_dimer"]
    assert (df["cp_ie"] < 0).all()


def test_two_levels_of_theory_become_training_labels(frames, tmp_path):
    """The same dimers at two levels, paired and written for dAPNet2."""
    ds = frames["client"].get_dataset(
        "manybody", "Example: wB97M-V CP interaction energies (S22)"
    )
    names = [f"psi4/{method}/sto-3g/CP" for method in ("HF", "wB97M-V")]
    df = qt.combine_levels({name: qt.interaction_energies(ds, name) for name in names})
    assert list(df["entry_name"]) == ["ammonia_dimer", "water_dimer"]
    for name, example in zip(names, ("manybody_hf", "manybody")):
        expected = frames[example].set_index("entry").loc[df["entry_name"], "cp_ie"]
        np.testing.assert_allclose(df[name], expected)
    assert (abs(df[names[0]] - df[names[1]]) > 0.1).all()
    qt.write_levels(df.iloc[:1], df.iloc[1:], tmp_path)
    assert list(qt.read_split(tmp_path, "levels")) == ["train", "test"]


def test_qmmm_interaction_energies(frames):
    df = frames["qmmm"].set_index("system")
    assert sorted(df.index) == ["benzene_dimer", "water_dimer"]
    assert np.isfinite(df[["cx", "lig", "prot", "ie"]]).all().all()
    assert df.loc["water_dimer", "ie"] < 0


def _dataset(frames, name):
    return frames["client"].get_dataset("singlepoint", name)


def test_mbis_training_rows_reproduce_the_scf_dipole(frames):
    """Charges and dipoles, in the written geometry's frame, rebuild the
    molecular dipole, so units, frame and atom order all agree. The tolerance
    covers the MBIS quadrature error of psi4's default grid."""
    ds = _dataset(frames, "Example: HF MBIS multipoles (monomers)")
    df = qt.mbis_monomers(ds, "hf/sto-3g MBIS").set_index("entry_name")
    assert len(df) == len(frames["mbis"]) == 9
    for name, _, record in ds.iterate_records(status="complete"):
        row = df.loc[name]
        multipoles = row["cartesian_multipoles"]
        positions = row["R"] / qt.BOHR_TO_ANGSTROM
        dipole = multipoles[:, 0] @ positions + multipoles[:, 1:4].sum(axis=0)
        np.testing.assert_allclose(dipole, record.properties["scf dipole"], atol=1e-3)


def test_sapt_training_rows_match_the_example(frames):
    ds = _dataset(frames, "Example: SAPT(PBE0) (S22)")
    df = qt.sapt_dimers(ds, "saptdft_dhf/sto-3g").set_index("entry_name")
    expected = frames["saptdft"].set_index("entry").loc[df.index]
    for column, term in {"Elst_aug": "elst", "Disp_aug": "disp"}.items():
        np.testing.assert_allclose(df[column], expected[term])


def test_total_energies_and_forces(frames, tmp_path):
    ds = _dataset(frames, "Example: PBE0 energy and gradient (S22)")
    df = qt.total_energies(ds, "pbe0/sto-3g grad")
    computed = frames["dft"].dropna(subset="gradient").set_index("entry")
    for row in df.itertuples():
        gradient = computed.loc[row.entry_name, "gradient"]
        np.testing.assert_allclose(row.forces, -51.4220675 * gradient, rtol=1e-6)
        assert row.energy == pytest.approx(27.2113862 * computed.loc[row.entry_name, "energy"])
        # No net force or torque, so forces and geometry are in one frame. The
        # tolerance covers the DFT grid.
        np.testing.assert_allclose(row.forces.sum(axis=0), 0, atol=5e-3)
        np.testing.assert_allclose(np.cross(row.R, row.forces).sum(axis=0), 0, atol=5e-3)
    assert abs(np.concatenate(list(df["forces"]))).max() > 0.5
    saved = qcschema.load_folder(qcschema.save_dataset(ds, tmp_path, "pbe0/sto-3g grad"))
    found = qt.total_energies(saved, *saved.specification_names)
    pd.testing.assert_frame_equal(
        found.drop(columns="spec_name"), df.drop(columns="spec_name"), check_exact=True
    )


def test_fsapt_training_rows_sum_to_the_dimer(frames):
    ds = _dataset(frames, "Example: F-SAPT0 (ethanol dimers)")
    df = qt.fsapt_fragments(ds, "fisapt0/sto-3g")
    assert df.groupby("entry_name").size().to_dict() == {
        "ethanol_methylamine": 5,  # 2 x 2 pairs plus All/All
        "ethanol_water": 3,
    }
    dimers = frames["fsapt"].set_index("entry")
    columns = {
        "F-Electrostatics": "elst",
        "F-Exchange": "exch",
        "F-Induction": "ind",
        "F-Dispersion": "disp",
        "F-Total": "total",
    }
    for entry, group in df.groupby("entry_name"):
        pairs = group[group["Frag1"] != "All"]
        total = group[group["Frag1"] == "All"]
        for column, term in columns.items():
            assert pairs[column].sum() == pytest.approx(dimers.loc[entry, term], abs=1e-4)
            assert total[column].item() == pytest.approx(dimers.loc[entry, term], abs=1e-4)


@pytest.mark.parametrize(
    "name, spec, collect",
    [
        ("Example: HF MBIS multipoles (monomers)", "hf/sto-3g MBIS", qt.mbis_monomers),
        ("Example: SAPT(PBE0) (S22)", "saptdft_dhf/sto-3g", qt.sapt_dimers),
        ("Example: F-SAPT0 (ethanol dimers)", "fisapt0/sto-3g", qt.fsapt_fragments),
    ],
)
def test_saved_qcschema_files_give_the_same_rows(frames, tmp_path, name, spec, collect):
    ds = _dataset(frames, name)
    expected = collect(ds, spec).drop(columns="spec_name")
    saved = qcschema.load_folder(qcschema.save_dataset(ds, tmp_path, spec))
    found = collect(saved, *saved.specification_names).drop(columns="spec_name")
    pd.testing.assert_frame_equal(found, expected, check_exact=True)


def test_written_files_avoid_the_pandas_3_string_dtype(frames, tmp_path):
    ds = _dataset(frames, "Example: SAPT(PBE0) (S22)")
    dimers = qt.sapt_dimers(ds, "saptdft_dhf/sto-3g")
    for path in qt.write_dimers(*qt.split_by_entry(dimers), tmp_path):
        df = pd.read_pickle(path)
        assert df.columns.dtype == object
        assert df["entry_name"].dtype == object


def test_fsapt_partition_must_cover_every_atom(frames):
    ds = _dataset(frames, "Example: F-SAPT0 (ethanol dimers)")
    partial = {
        name: {**parts, "fragments_a": {"Methyl": [1, 4, 5, 6]}}
        for name, parts in qd.FSAPT_FRAGMENTS.items()
    }
    with pytest.raises(ValueError, match="exactly one fragment"):
        qt.fsapt_fragments(ds, "fisapt0/sto-3g", fragments=partial)


def test_fsapt_fragment_name_all_is_rejected(frames):
    ds = _dataset(frames, "Example: F-SAPT0 (ethanol dimers)")
    named_all = {
        name: {**parts, "fragments_a": {"All": list(range(1, 10))}}
        for name, parts in qd.FSAPT_FRAGMENTS.items()
    }
    with pytest.raises(ValueError, match="named 'All'"):
        qt.fsapt_fragments(ds, "fisapt0/sto-3g", fragments=named_all)


def test_fsapt_fragments_takes_a_partition_function(frames, tmp_path):
    """Saved QCSchema files need no fragment attributes to be partitioned."""
    ds = _dataset(frames, "Example: F-SAPT0 (ethanol dimers)")
    folder = qcschema.save_dataset(ds, tmp_path, "fisapt0/sto-3g")
    saved = qcschema.load_folder(folder)
    df = qt.fsapt_fragments(
        saved, "fisapt0/sto-3g", fragments=qt.functional_group_fragments
    )
    dimers = frames["fsapt"].set_index("entry")
    pairs = df[df["Frag1"] != "All"].groupby("entry_name")["F-Total"].sum()
    np.testing.assert_allclose(pairs, dimers.loc[pairs.index, "total"], atol=1e-4)


def test_splinter_labels_grow_without_moving_a_dimer(frames, tmp_path):
    ds = _dataset(frames, "Example: F-SAPT0 (ethanol dimers)")
    record = next(iter(ds.iterate_records(["ethanol_water"], ["fisapt0/sto-3g"])))[2]
    molecule = record.molecule
    row = {
        "props": {k: np.asarray(v) if np.size(v) > 1 else np.ravel(v)[0]
                  for k, v in record.properties.items()
                  if k.startswith(("fsapt", "sapt")) and np.size(v)},
        "Z": np.asarray(molecule.atomic_numbers),
        "R": np.asarray(molecule.geometry),
        "fragments": [np.asarray(atoms) for atoms in molecule.fragments],
        "q": list(molecule.fragment_charges),
        "mult": list(molecule.fragment_multiplicities),
    }
    records, root = tmp_path / "records", tmp_path / "root"
    records.mkdir()
    pd.DataFrame({"id": ["d01", "d11"]}).to_pickle(tmp_path / "test.pkl")
    args = SimpleNamespace(
        records=records, root=root, workers=2, splitter="entry",
        test_ids=tmp_path / "test.pkl",
    )

    def add_chunk(number, names):
        rows = {(name, splinter.SPECIFICATIONS[0]): row for name in names}
        (records / f"{number:04d}.pkl").write_bytes(pickle.dumps(rows))
        splinter.label(args)
        parts = qt.read_split(root, "fsapt")
        return {name: set(part["entry_name"]) for name, part in parts.items()}

    first = add_chunk(0, [f"d{i:02d}" for i in range(10)])
    assert first["test"] == {"d01"} and len(first["val"]) == 1
    grown = add_chunk(1, ["d10", "d11"])
    assert grown["train"] == first["train"] | {"d10"}
    assert grown["val"] == first["val"]
    assert grown["test"] == {"d01", "d11"}
    splinter.label(args)  # nothing new

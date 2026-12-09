"""Run every qca_datasets example end to end on a throwaway QCFractal server.

The examples' own specifications run at STO-3G with stock conda-forge psi4
settings (``upstream_psi4=True``) on a FractalSnowflake. With 2 cores for each
of the 20 workers (a 48-core workstation) it takes about a minute; wB97M-V's
VV10 term in the manybody example is the critical path. This needs the
optional server stack from ``examples/qca/environment.yml`` (qcfractal,
qcfractalcompute, psi4, qcmanybody, and PostgreSQL on PATH); without it the
module is skipped, so GitHub CI never runs it.

    conda activate qcml-qca
    python -m pytest tests/test_qca_examples_snowflake.py -v
"""

import os
import shutil
import threading

import numpy as np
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
        "saptdft": qd.saptdft_singlepoint_example(
            client, basis="sto-3g", upstream_psi4=True
        ),
        "manybody": qd.manybody_ie_example(client, basis="sto-3g"),
        "qmmm": qd.qmmm_example(client, basis="sto-3g", upstream_psi4=True),
    }


N_WORKERS = 20  # every task at once: 14 records plus 6 manybody children
CORES_PER_WORKER = max(1, min(4, (os.cpu_count() or 1) // N_WORKERS))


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
        assert snowflake.await_results(timeout=300), "records did not finish"
        errors = [
            f"{r.id}: {r.error['error_message'][-500:]}"
            for r in client.query_records(status="error")
        ]
        assert not errors, "\n".join(errors)
        yield _run_all(client)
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


def test_qmmm_interaction_energies(frames):
    df = frames["qmmm"].set_index("system")
    assert sorted(df.index) == ["benzene_dimer", "water_dimer"]
    assert np.isfinite(df[["cx", "lig", "prot", "ie"]]).all().all()
    assert df.loc["water_dimer", "ie"] < 0

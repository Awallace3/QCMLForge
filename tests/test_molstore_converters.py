"""Raw-layout converters on tiny synthetic fixtures."""

import tarfile

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("pyarrow")

from apnet_pt.molstore import schema
from apnet_pt.molstore.converters import convert, get_converter
from apnet_pt.molstore.store import MolStore


def _qm7x_group(g, n, seed):
    rng = np.random.default_rng(seed)
    g["atNUM"] = np.array([6] + [1] * (n - 1))
    g["atXYZ"] = rng.standard_normal((n, 3))
    g["ePBE0+MBD"] = np.array([-1000.0 - seed])
    g["eMBD"] = np.array([-0.1])
    g["totFOR"] = rng.standard_normal((n, 3))
    g["vDIP"] = np.array([0.1, 0.2, 0.3])
    g["hRAT"] = np.ones((n, 1))
    g["atC6"] = np.full((n, 1), 20.0)
    g["atPOL"] = np.full((n, 1), 8.0)


def _write_qm7x(raw):
    raw.mkdir()
    h5 = raw / "1000.hdf5.src"
    with h5py.File(h5, "w") as f:
        for i, conf in enumerate(["Geom-m1-i1-c1-opt", "Geom-m1-i1-c1-7",
                                  "Geom-m2-i1-c1-opt", "Geom-m2-i1-c1-3"]):
            mol = conf.split("-")[1][1:]
            _qm7x_group(f.require_group(mol).create_group(conf), 5, i)
    with tarfile.open(raw / "1000.xz", "w:xz") as tar:
        tar.add(h5, arcname="1000.hdf5")
    h5.unlink()
    (raw / "DupMols.dat").write_text("Geom-m2-i1-c1-opt\n")


def test_qm7x_unpacks_and_labels_subsets(tmp_path, monkeypatch):
    raw, out = tmp_path / "qm7x", tmp_path / "store"
    _write_qm7x(raw)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    conv = get_converter("qm7x", str(raw))
    assert conv.units() == ["1000"]
    assert convert(conv, str(out), log=lambda m: None) == {"1000": 4}
    assert not list(tmp_path.glob("qm7x-1000-*"))  # temp unpack removed
    index = MolStore(out).index
    subsets = sorted(map(str, index["subset"].to_pylist()))
    assert subsets == ["qm7x_dup", "qm7x_dup", "qm7x_neq", "qm7x_opt"]
    store = MolStore(out)
    f, rg = str(index["file"][0]), int(index["row_group"][0])
    rec = store.records(f, rg)[0]
    assert rec["theory"] == "pbe0+mbd" and rec["charge"] == 0
    assert rec["forces"].shape == (5, 3) and rec["mbd_c6"].shape == (5,)
    assert rec["has"] & schema.HAS_DIPOLE and rec["has"] & schema.HAS_MBD_A0
    assert rec["energy_disp"] == pytest.approx(-0.1)


def test_aqm_gas(tmp_path):
    raw, out = tmp_path / "aqm", tmp_path / "store"
    raw.mkdir()
    with h5py.File(raw / "AQM-gas.hdf5", "w") as f:
        _qm7x_group(f.create_group("1").create_group("Geom-m1-c1"), 4, 0)
        _qm7x_group(f.create_group("2").create_group("Geom-m2-c1"), 6, 1)
    conv = get_converter("aqm", str(raw))
    assert convert(conv, str(out), log=lambda m: None) == {"gas": 2}
    index = MolStore(out).index
    assert sorted(index["n_atoms"].to_pylist()) == [4, 6]
    assert set(map(str, index["subset"].to_pylist())) == {"aqm_gas"}


def _frame(symbols, charge=None, energy=-10.0, hirsh=True):
    props = "species:S:1:pos:R:3:forces:R:3" + (":hirsh_ratios:R:1" if hirsh else "")
    head = f'Properties={props} energy={energy} dipole="0.1 0.2 0.3"'
    if charge is not None:
        head += f" charge={charge}"
    lines = [str(len(symbols)), head + ' pbc="F F F"']
    for k, s in enumerate(symbols):
        extra = " 0.9" if hirsh else ""
        lines.append(f"{s} {k}.0 0.0 0.0 0.1 -0.1 0.0{extra}")
    return "\n".join(lines) + "\n"


def test_so3lr_blocks(tmp_path, monkeypatch):
    from apnet_pt.molstore.converters import so3lr

    monkeypatch.setattr(so3lr, "BLOCKS", [
        ("des15k", 0, 1), ("aqm", 1, 2), ("spice_dipeptides", 2, 3),
        ("qm7x", 3, 4), ("gems", 4, 6)])
    text = (_frame(["C", "O"], charge=-1) + _frame(["C", "H"]) +
            _frame(["N", "H"], charge=1) + _frame(["C", "H"]) +
            _frame(["O", "H", "H"], charge=0.0, hirsh=False) +
            _frame(["C", "S"], charge=0.0, hirsh=False))
    raw, out = tmp_path / "so3lr", tmp_path / "store"
    raw.mkdir()
    src = tmp_path / "so3lr_train.extxyz"
    src.write_text(text)
    with tarfile.open(raw / "so3lr_train.tar.gz", "w:gz") as tar:
        tar.add(src, arcname="so3lr_train.extxyz")
    conv = get_converter("so3lr", str(raw))
    assert conv.units() == ["des15k", "spice_dipeptides", "gems"]
    assert convert(conv, str(out), log=lambda m: None) == {
        "des15k": 1, "spice_dipeptides": 1, "gems": 2}
    store = MolStore(out)
    index = store.index
    by_subset = {str(s): (str(f), int(g)) for s, f, g in zip(
        index["subset"].to_pylist(), index["file"].to_pylist(),
        index["row_group"].to_pylist())}
    assert set(by_subset) == {"des15k", "spice_dipeptides",
                              "gems_bottomup", "gems_bottomup_water"}
    des = store.records(*by_subset["des15k"])[0]
    assert des["charge"] == -1 and des["atomic_numbers"].tolist() == [6, 8]
    assert des["positions"][1, 0] == 1.0 and des["forces"][0, 1] == pytest.approx(-0.1)
    assert des["hirshfeld_ratios"].tolist() == pytest.approx([0.9, 0.9])
    water = store.records(*by_subset["gems_bottomup_water"])[0]
    assert water["hirshfeld_ratios"] is None and water["dipole"] is not None

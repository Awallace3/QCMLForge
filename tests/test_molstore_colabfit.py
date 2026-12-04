"""ColabFit converters (OMol25, OPoly26) on tiny synthetic mirrors."""

import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from apnet_pt.molstore.converters import convert, get_converter
from apnet_pt.molstore.converters.colabfit import parse_opoly_name
from apnet_pt.molstore.store import MolStore

WATER_Z = [8, 1, 1]
WATER_R = [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]
OPOLY_META = json.dumps({"input": {"basis_set": "def2-TZVPD", "description":
                        "DFT calculation with ωB97M-V meta-GGA functional"}})


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_parse_opoly_name():
    m = parse_opoly_name("OPoly26-train__omers/fragmented/random_copolymers/"
                         "CHAOS_x_Hterm_frame_eq3_486_3_69_-2_2/orca.tar.zst")
    assert m == {"path": "omers/fragmented/random_copolymers",
                 "system": "CHAOS_x_Hterm_frame_eq3_486_3_69", "q": -2, "m": 2}
    with pytest.raises(ValueError):
        parse_opoly_name("OMol25_train_data0054_732177")


def test_opoly26_and_omol25_convert_and_slice(tmp_path):
    raw_p, raw_o, store = tmp_path / "opoly", tmp_path / "omol", tmp_path / "store"
    for k in range(3):
        _write(str(raw_p / "co" / f"co_{k}.parquet"), [{
            "names": [f"OPoly26-train__omers/solvated/sys{k}_{k - 1}_{1 + (k % 2)}/orca.tar.zst"],
            "atomic_numbers": WATER_Z + [1] * (k % 2), "positions": WATER_R + [[2, 0, 0]] * (k % 2),
            "energy": -2000.0 - k, "atomic_forces": [[0.1, 0, 0]] * (3 + k % 2),
            "metadata": OPOLY_META}])
    _write(str(raw_o / "co" / "co_0.parquet"), [{
        "names": ["OMol25_train_data0001_1"], "atomic_numbers": WATER_Z,
        "positions": WATER_R, "energy": -2079.0, "atomic_forces": [[0, 0, 0.1]] * 3,
        "property_metadata": json.dumps({"charge": 0, "spin": 1, "data_id": "elytes"})}])
    conv = get_converter("opoly26", str(raw_p))
    assert conv.units() == ["co_0", "co_1", "co_2"]
    assert convert(conv, str(store), units=["co_0", "co_2"]) == {"co_0": 1, "co_2": 1}
    convert(get_converter("omol25", str(raw_o)), str(store))
    idx = MolStore(store).index.to_pylist()
    by = {r["source"]: r for r in idx if r["source"] == "omol25"}
    assert by["omol25"]["subset"] == "elytes"
    po = sorted((r["charge"], r["multiplicity"]) for r in idx if r["source"] == "opoly26")
    assert po == [(-1, 1), (1, 1)]
    with pytest.raises(ValueError, match="unknown units"):
        convert(conv, str(store), units=["co_9"])


def test_opoly26_refuses_other_theory(tmp_path):
    _write(str(tmp_path / "co" / "co_0.parquet"), [{
        "names": ["OPoly26-train__omers/a/s_0_1/orca.tar.zst"], "atomic_numbers": WATER_Z,
        "positions": WATER_R, "energy": -1.0, "atomic_forces": [[0, 0, 0]] * 3,
        "metadata": json.dumps({"input": {"basis_set": "def2-SVP", "description": "B97M-V"}})}])
    with pytest.raises(ValueError, match="theory"):
        list(get_converter("opoly26", str(tmp_path)).rows("co_0"))

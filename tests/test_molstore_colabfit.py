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
    assert by["omol25"]["subset"] == "elytes__unknown"  # no source path in the metadata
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


def _omol_rows(n):
    cats = ["pdb_pockets_300K/p{i}_0_1/orca.tar.zst", "omol/solvated_protein/out/s{i}_0_1/step1/orca.tar.zst",
            "tm_react/r{i}_0_1/orca.tar.zst", "rna/r{i}_0_1/orca.tar.zst"]
    rows = []
    for i in range(n):
        c = i % 4
        z = WATER_Z + ([12] if (c == 3 and i % 8 == 3) else [])
        r = WATER_R + ([[3, 0, 0]] if len(z) == 4 else [])
        rows.append({"names": [f"OMol25_train_data0001_{i}"], "atomic_numbers": z, "positions": r,
                     "energy": -2079.0 - i, "atomic_forces": [[0, 0, 0.1]] * len(z),
                     "property_metadata": json.dumps({
                         "charge": 0, "spin": 1, "data_id": "biomolecules" if c != 2 else "metal_complexes",
                         "reference_source": None, "source": cats[c].format(i=i)})})
    return rows


def test_omol25_categories_and_keep_spec(tmp_path):
    from apnet_pt.molstore.converters.colabfit import omol_category
    from apnet_pt.molstore.keep import KeepSpec, keep_hash
    assert omol_category("omol/electrolytes/solvated_090624/x/step4/orca.tar.zst") == "electrolytes"
    assert omol_category("pdb_pockets_400K/5nx5_x/orca.tar.zst") == "pdb_pockets_400K"
    assert omol_category(None) == "unknown"
    raw, store = tmp_path / "omol", tmp_path / "store"
    _write(str(raw / "co" / "co_0.parquet"), _omol_rows(400))
    spec = {"name": "t", "rules": [
        {"subset": "*__tm_react", "fraction": 0.0},
        {"subset": "biomolecules__*", "contains_any": ["Mg"], "fraction": 1.0},
        {"subset": "biomolecules__pdb_pockets_*", "fraction": 1.0},
        {"subset": ["biomolecules__solvated_protein", "biomolecules__rna"], "fraction": 0.5}]}
    keep = KeepSpec(spec)
    convert(get_converter("omol25", str(raw), batch_rows=64, keep=keep), str(store))
    idx = MolStore(store).index.to_pylist()
    sub = {}
    for r in idx:
        sub.setdefault(r["subset"], []).append(r)
    assert "metal_complexes__tm_react" not in sub
    assert len(sub["biomolecules__pdb_pockets_300K"]) == 100
    mg = [r for r in sub["biomolecules__rna"] if r["n_atoms"] == 4]
    assert len(mg) == 50  # every Mg row kept by the earlier rule
    plain = sum(1 for r in sub["biomolecules__rna"] if r["n_atoms"] == 3)
    want = sum(1 for i in range(400) if i % 4 == 3 and i % 8 != 3
               and keep_hash("omol25", f"OMol25_train_data0001_{i}") < 0.5)
    assert plain == want and 10 < plain < 40
    solv = len(sub["biomolecules__solvated_protein"])
    assert 30 < solv < 70
    # the spec is pinned: a different one on the same store is refused
    spec2 = {**spec, "rules": spec["rules"][:3]}
    with pytest.raises(ValueError, match="keep spec"):
        convert(get_converter("omol25", str(raw), keep=KeepSpec(spec2)), str(store))
    src = json.loads((store / "sources.json").read_text())["omol25"]
    assert src["provenance"]["keep_spec_sha256"] == keep.digest()
    with pytest.raises(ValueError):
        KeepSpec({"rules": [{"subset": "x", "fraction": 2}]})
    with pytest.raises(ValueError):
        KeepSpec({"rules": [{"subst": "x", "fraction": 1}]})


def test_tagged_official_split_mirror_shares_store_and_reference(tmp_path):
    """An official validation mirror converts into the train store under a tag:
    distinct units and subsets, same source (one reference), and a quota with a
    fixed split puts all its rows there."""
    from apnet_pt.molstore.keep import KeepSpec
    from apnet_pt.molstore.subset import SubsetSpec, materialize
    raw_t, raw_v, store = tmp_path / "train", tmp_path / "val", tmp_path / "store"
    _write(str(raw_t / "co" / "co_0.parquet"), _omol_rows(200))
    val_rows = _omol_rows(40)
    for r in val_rows:
        r["names"] = [r["names"][0].replace("train", "val")]
    _write(str(raw_v / "co" / "co_0.parquet"), val_rows)
    keep = KeepSpec({"name": "k", "rules": [{"subset": "biomolecules__*", "fraction": 1.0}]})
    convert(get_converter("omol25", str(raw_t), keep=keep), str(store))
    tagged = get_converter("omol25", str(raw_v), keep=keep, tag="official_val")
    assert tagged.units() == ["official_val-co_0"]
    convert(tagged, str(store))
    assert (store / "omol25" / ".tagged_official_val.json").exists()
    src = json.loads((store / "sources.json").read_text())["omol25"]
    assert "tagged_mirror:official_val" not in src["provenance"]  # train entry kept
    idx = MolStore(store).index.to_pylist()
    subs = {r["subset"] for r in idx}
    assert "biomolecules__rna" in subs and "official_val__biomolecules__rna" in subs
    assert {r["source"] for r in idx} == {"omol25"}
    with pytest.raises(ValueError):
        get_converter("omol25", str(raw_v), tag="bad__tag")
    spec = SubsetSpec.from_dict({
        "name": "s", "seed": 3, "val_fraction": 0.2, "test_fraction": 0.0,
        "min_dist": 0.1, "quotas": [
            {"name": "tr", "n": 60, "select": {"subset": "biomolecules__*"}},
            {"name": "te", "n": 20, "split": "test",
             "select": {"subset": "official_val__biomolecules__*"}}]})
    rep = materialize(MolStore(store), spec, tmp_path / "out", log=lambda m: None)
    assert rep["per_quota"]["te"] == {"test": 20}
    assert "test" not in rep["per_quota"]["tr"]
    assert set(rep["per_quota"]["tr"]) <= {"train", "val"}
    ref = json.loads((tmp_path / "out" / "reference.json").read_text())
    assert list(ref["eps"]) == ["omol25|wb97m-v/def2-tzvpd"]
    with pytest.raises(ValueError):
        SubsetSpec.from_dict({"name": "x", "quotas": [{"name": "q", "n": 1, "select": {}, "split": "dev"}]})


def test_opoly_val_names_parse():
    m = parse_opoly_name("OPoly26-val__omers/charged/sys_1_2/orca.tar.zst")
    assert m["path"] == "omers/charged" and m["q"] == 1 and m["m"] == 2

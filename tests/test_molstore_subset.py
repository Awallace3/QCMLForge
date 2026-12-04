"""Subset draw: deterministic, group-diverse, group-disjoint, validated."""

import json

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")

from apnet_pt.molstore import schema
from apnet_pt.molstore.store import MolStore
from apnet_pt.molstore.subset import SubsetSpec, materialize, quota_mask
from apnet_pt.molstore.writer import SourceInfo, UnitWriter, register_source

WATER = ([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
NACL = ([11, 17], [[0, 0, 0], [2.4, 0, 0]])
CS = ([55, 1], [[0, 0, 0], [2.4, 0, 0]])


def _store(root):
    register_source(root, SourceInfo("qm7x", ["pbe0+mbd"], "total"))
    rng = np.random.default_rng(0)
    with UnitWriter(root, "qm7x", "u", row_group=8) as w:
        for mol in range(20):
            for conf in range(5):
                p = np.asarray(WATER[1]) + 0.02 * rng.standard_normal((3, 3))
                f = np.zeros((3, 3))
                if mol == 3 and conf == 0:
                    p[1] = p[0] + 0.1          # collapsed geometry
                w.add("water", schema.make_row(
                    "qm7x", f"1000/m{mol}/c{conf}", WATER[0], p, theory="pbe0+mbd",
                    energy=-2070.0 + 0.1 * conf + 0.01 * mol, forces=f))
        for k in range(6):
            w.add("ions", schema.make_row("qm7x", f"1000/ion{k}/c0", *NACL,
                                          theory="pbe0+mbd", energy=-1.0,
                                          forces=np.zeros((2, 3)), multiplicity=2))
            w.add("heavy", schema.make_row("qm7x", f"1000/cs{k}/c0", *CS,
                                           theory="pbe0+mbd", energy=-1.0,
                                           forces=np.zeros((2, 3))))
    return MolStore(root)


def test_quota_mask_filters(tmp_path):
    ix = _store(tmp_path).index
    assert quota_mask(ix, {"multiplicity": [1]}).sum() == 106
    assert quota_mask(ix, {"max_z": 54}).sum() == 106
    assert quota_mask(ix, {"subset": "water", "require": ["energy", "forces"]}).sum() == 100


def test_materialize(tmp_path):
    store = _store(tmp_path / "src")
    spec = SubsetSpec.from_dict({"name": "t", "seed": 1, "val_fraction": 0.2,
                                 "test_fraction": 0.2, "quotas": [
                                     {"name": "w", "select": {"subset": "water",
                                                              "max_z": 54}, "n": 30}]})
    rep = materialize(store, spec, tmp_path / "out", log=lambda m: None)
    q = rep["quotas"]["w"]
    assert q["kept"] == 30 and q["groups"] == 20      # every molecule before repeats
    assert set(rep["group_overlap"].values()) == {0}
    from apnet_pt.molstore.subset import group_of
    assert group_of("so3lr", "train/0000001", composition=(2, 0, 3)) == \
        group_of("so3lr", "train/0009999", composition=(2, 0, 3))
    out = MolStore(tmp_path / "out")
    assert out.index.num_rows == 30
    subsets = set(map(str, out.index["subset"].to_pylist()))
    assert all(s.split("__")[1] == "w" for s in subsets)
    sel = pa.parquet.read_table(tmp_path / "out" / "selection.parquet")
    assert "qm7x/1000/m3" not in [g for g, k in zip(sel["group"].to_pylist(),
                                   sel["key"].to_pylist()) if k.endswith("/c0")]
    rep2 = materialize(store, spec, tmp_path / "out2", log=lambda m: None)
    sel2 = pa.parquet.read_table(tmp_path / "out2" / "selection.parquet")
    assert sel2["key"].to_pylist() == sel["key"].to_pylist()   # deterministic
    ref = json.loads((tmp_path / "out" / "reference.json").read_text())
    assert "qm7x|pbe0+mbd" in ref["eps"]

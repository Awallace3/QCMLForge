"""Canonical molstore: writer -> store round trip, selection, mixing, collate."""

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")

from apnet_pt.molstore import schema
from apnet_pt.molstore.reference import fit_reference
from apnet_pt.molstore.sampler import MixtureSampler, Stage, select, split_mask
from apnet_pt.molstore.store import MolStore
from apnet_pt.molstore.torch_data import collate
from apnet_pt.molstore.writer import SourceInfo, UnitWriter, register_source

WATER = ([8, 1, 1], [[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
METHANE = ([6, 1, 1, 1, 1], [[0, 0, 0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63],
                             [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]])
NACL = ([11, 17], [[0, 0, 0], [2.4, 0, 0]])
EPS = {1: -13.6, 6: -1030.0, 8: -2040.0, 11: -4400.0, 17: -12500.0}


def _energy(z):
    return float(sum(EPS[int(a)] for a in z))


def _write_store(root, n_per=50):
    register_source(root, SourceInfo("toy", ["pbe0+mbd"], "total"))
    rng = np.random.default_rng(0)
    with UnitWriter(root, "toy", "unit0", row_group=16) as w:
        for i in range(n_per):
            for subset, (z, pos) in (("water", WATER), ("methane", METHANE)):
                p = np.asarray(pos) + 0.01 * rng.standard_normal((len(z), 3))
                w.add(subset, schema.make_row(
                    "toy", f"{subset}-{i}", z, p, theory="pbe0+mbd",
                    energy=_energy(z), forces=np.zeros((len(z), 3))))
            z, pos = NACL
            w.add("ions", schema.make_row(
                "toy", f"ion-{i}", z, pos, theory="wb97m-v", charge=0,
                forces=np.ones((2, 3))))
    return MolStore(root)


def test_round_trip_and_index(tmp_path):
    store = _write_store(tmp_path)
    index = store.index
    assert index.num_rows == 150
    assert set(index["subset"].to_pylist()) == {"water", "methane", "ions"}
    rec = store.records(*_first_block(store, "water"))[0]
    assert rec["atomic_numbers"].tolist() == [8, 1, 1]
    assert rec["positions"].shape == (3, 3)
    assert rec["energy"] == pytest.approx(_energy([8, 1, 1]))
    assert rec["has"] & schema.HAS_FORCES and not rec["has"] & schema.HAS_DIPOLE
    ion = store.records(*_first_block(store, "ions"))[0]
    assert ion["energy"] is None and ion["forces"].shape == (2, 3)
    assert (tmp_path / "toy" / ".units" / "unit0.done").exists()
    assert MolStore(tmp_path).index.num_rows == 150  # served from cache


def _first_block(store, subset):
    rows = store.index.filter(pa.compute.equal(
        pa.compute.cast(store.index["subset"], pa.string()), subset))
    return str(rows["file"][0]), int(rows["row_group"][0])


def test_selectors(tmp_path):
    index = _write_store(tmp_path).index
    assert select(index, {"elements_subset_of": ["H", "O"]}).sum() == 50
    assert select(index, {"contains_any": ["Na"]}).sum() == 50
    assert select(index, {"subset": ["wat*", "meth*"],
                          "exclude": {"subset": "water"}}).sum() == 50
    assert select(index, {"theory": "wb97m-v"}).sum() == 50
    assert select(index, {"min_atoms": 4}).sum() == 50


def test_split_is_disjoint_and_stable(tmp_path):
    index = _write_store(tmp_path).index
    val, train = split_mask(index, "val", 0.2), split_mask(index, "train", 0.2)
    assert not (val & train).any() and (val | train).all()
    assert 10 < val.sum() < 50
    assert (split_mask(index, "val", 0.2) == val).all()


def test_rate_weights_set_draw_frequencies(tmp_path):
    store = _write_store(tmp_path)
    stage = Stage.from_dict({"name": "s", "val_fraction": 0.0, "components": [
        {"name": "water", "select": {"subset": "water"}, "weight": 3.0},
        {"name": "rest", "select": {"exclude": {"subset": "water"}}, "weight": 1.0},
    ]})
    sampler = MixtureSampler(store, stage, "train")
    assert sampler.probabilities == pytest.approx([3 * 50 / 250, 100 / 250])
    it = iter(sampler)
    draws = [next(it)["component"] for _ in range(4000)]
    assert draws.count("water") / 4000 == pytest.approx(0.6, abs=0.03)


def test_val_sweep_visits_each_row_once_and_shards_partition(tmp_path):
    store = _write_store(tmp_path)
    stage = {"name": "s", "val_fraction": 1.0,
             "components": [{"name": "all", "select": {}}]}
    keys = [r["key"] for r in MixtureSampler(store, stage, "val")]
    assert sorted(keys) == sorted(set(keys)) and len(keys) == 150
    parts = [{r["key"] for r in MixtureSampler(store, stage, "val", k, 3)}
             for k in range(3)]
    assert sum(len(p) for p in parts) == 150 and set.union(*parts) == set(keys)


def test_component_labels_mask(tmp_path):
    store = _write_store(tmp_path)
    stage = {"name": "s", "val_fraction": 0.0, "components": [
        {"name": "f", "select": {"subset": "water"}, "labels": ["forces"]}]}
    rec = next(iter(MixtureSampler(store, stage, "train")))
    assert rec["energy"] is None and rec["forces"] is not None


def test_collate_and_reference(tmp_path):
    store = _write_store(tmp_path)
    recs = list(MixtureSampler(store, {"name": "s", "val_fraction": 1.0,
                "components": [{"name": "a", "select": {}}]}, "val"))
    ref = fit_reference(recs)  # 2 compositions, 3 elements: eps not unique
    for r in recs:
        if r["energy"] is not None:
            assert ref.record_energy(r) == pytest.approx(
                r["energy"], abs=1e-6)
    batch = collate(recs[:5] + recs[-5:], r_cut=3.0, reference=ref,
                    theories=["pbe0+mbd", "wb97m-v"])
    n = int(batch["n_atoms"].sum())
    assert batch["pos"].shape == (n, 3) and batch["batch"].shape == (n,)
    assert batch["has_energy"].tolist() == [r["energy"] is not None
                                            for r in recs[:5] + recs[-5:]]
    finite = batch["energy"][batch["has_energy"]]
    assert finite.abs().max() < 1e-3
    src, dst = batch["edge_index"]
    assert (batch["batch"][src] == batch["batch"][dst]).all()
    assert (src != dst).all()

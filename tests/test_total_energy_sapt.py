"""Continuous SAPT batches: AB/A/B layout, exact subtraction, store reader."""

import hashlib
import json

import numpy as np
import pytest
import torch

from apnet_pt.total_energy import DimerStore, batch_from_dimers, interaction
from apnet_pt.total_energy.sapt import structure_cost

WATER_Z = np.array([8, 1, 1])
WATER_R = np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
NA_Z, NA_R = np.array([11]), np.array([[0.0, 0.0, 0.0]])


def _dimers():
    return [
        {"zA": WATER_Z, "RA": WATER_R, "zB": WATER_Z, "RB": WATER_R + [2.9, 0, 0],
         "qA": 0, "qB": 0, "sapt_kcal": [-5.0, 4.0, -1.0, -1.5], "source": "splinter"},
        {"zA": NA_Z, "RA": NA_R + [0, 0, 2.4], "zB": WATER_Z, "RB": WATER_R,
         "qA": 1, "qB": 0, "sapt_kcal": [-20.0, 5.0, -4.0, -1.0], "source": "omol25"},
    ]


def test_subtract_layout():
    b = batch_from_dimers(_dimers(), mode="subtract")
    assert b["n"] == 6 and b["sapt_n"] == 2
    assert b["sapt_role"].tolist() == [0, 1, 2, 0, 1, 2]
    assert b["sapt_struct_dimer"].tolist() == [0, 0, 0, 1, 1, 1]
    assert b["n_atoms"].tolist() == [6, 3, 3, 4, 1, 3]
    assert b["charge"].tolist() == [0, 0, 0, 1, 1, 0]
    # every atom points at itself in AB, with identical coordinates
    ab = b["atom_ab_index"]
    assert torch.equal(b["R"][ab], b["R"])
    assert torch.equal(b["z"][ab], b["z"])
    assert b["atom_monomer"].tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1,
                                          0, 1, 1, 1, 0, 1, 1, 1]
    # structures are topology-free units: one unit each, all pairs, no diag_
    assert torch.equal(b["monomer"], b["atom_dimer"])
    assert b["ai"].numel() == 15 + 3 + 3 + 6 + 0 + 3
    assert not any(k.startswith("diag_") for k in b)
    assert b["sapt_min_dist"][1] == pytest.approx(2.4)
    assert b["num_unpaired_electrons"].tolist() == [0, 0, 0, 0, 0, 0]


def test_dimer_mode_is_ab_only():
    b = batch_from_dimers(_dimers(), mode="dimer")
    assert b["n"] == 2 and b["sapt_role"].tolist() == [0, 0]
    assert b["atom_monomer"].tolist() == [0, 0, 0, 1, 1, 1, 0, 1, 1, 1]


def test_interaction_cancels_atomic_terms_and_keeps_cross_pairs():
    b = batch_from_dimers(_dimers(), mode="subtract")
    n = int(b["n"])
    # per-atom additive energy (same value for an atom wherever it appears):
    # interaction exactly zero
    e_atom = torch.randn(b["z"].shape[0], dtype=torch.float64)[b["atom_ab_index"]]
    e = torch.zeros(n, dtype=torch.float64).index_add(0, b["atom_dimer"], e_atom)
    assert torch.allclose(interaction(e, b), torch.zeros(2, dtype=torch.float64),
                          atol=1e-12)
    # pairwise energy 1/r over every pair: interaction = sum over A-B pairs only
    r = (b["R"][b["ai"]] - b["R"][b["aj"]]).norm(dim=-1)
    e = torch.zeros(n, dtype=torch.float64).index_add(0, b["pair_dimer"], 1 / r)
    for d, dm in enumerate(_dimers()):
        ra, rb = np.asarray(dm["RA"], float), np.asarray(dm["RB"], float)
        ref = (1 / np.linalg.norm(ra[:, None] - rb[None], axis=-1)).sum()
        assert interaction(e, b)[d].item() == pytest.approx(ref, rel=1e-12)


def _write_store(root, split, dimers):
    d = root / split
    d.mkdir(parents=True)
    z = np.concatenate([np.r_[m["zA"], m["zB"]] for m in dimers])
    R = np.concatenate([np.r_[m["RA"], m["RB"]] for m in dimers]).astype(np.float64)
    nat = np.array([[len(m["zA"]), len(m["zB"])] for m in dimers])
    arrays = {"z": z.astype(np.int16), "R": R,
              "atom_offsets": np.r_[0, np.cumsum(nat.sum(1))].astype(np.int64),
              "natoms": nat.astype(np.int32),
              "charges": np.array([[m["qA"], m["qB"]] for m in dimers], np.int32),
              "targets": np.array([m["sapt_kcal"] for m in dimers], np.float64),
              "pickle_row": np.arange(len(dimers), dtype=np.int64)}
    files = {}
    for k, v in arrays.items():
        np.save(d / f"{k}.npy", v)
        data = (d / f"{k}.npy").read_bytes()
        files[k] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (d / "manifest.json").write_text(json.dumps({
        "format": "mastiff-classical-store-v1", "split": split,
        "dataset_id": "omol25-splinter-sapt0indu-d4i-pairval-v6cb", "files": files}))


def test_store_reader_pack_and_filter(tmp_path):
    _write_store(tmp_path, "val", _dimers())
    st = DimerStore(tmp_path, "val", verify=True,
                    source_tags=["splinter", "omol25"])
    assert len(st) == 2 and st.theory.endswith("d4i-disp")
    assert st.ids("omol25").tolist() == [1]
    b = st.batch(st.ids(), mode="subtract")
    assert torch.equal(b["sapt_kcal"], torch.tensor([[-5.0, 4.0, -1.0, -1.5],
                                                     [-20.0, 5.0, -4.0, -1.0]],
                                                    dtype=torch.float64))
    assert b["sapt_qA"].tolist() == [0.0, 1.0] and b["sapt_source"] == ["splinter", "omol25"]
    # budgets count all three structures
    assert structure_cost(3, 3, "subtract") == (12, 15 + 3 + 3)
    assert [len(c) for c in st.pack(st.ids(), max_atoms=12)] == [1, 1]
    assert [len(c) for c in st.pack(st.ids(), max_atoms=20)] == [2]
    # a corrupted array is refused when verifying
    np.save(tmp_path / "val" / "targets.npy", np.zeros((2, 4)))
    with pytest.raises(ValueError, match="manifest"):
        DimerStore(tmp_path, "val", verify=True)


def test_group_override_routes_heads():
    b = batch_from_dimers(_dimers(), group="so3lr|pbe0+mbd")
    assert set(b["group"]) == {"so3lr|pbe0+mbd"}
    assert b["sapt_source"] == ["splinter", "omol25"]

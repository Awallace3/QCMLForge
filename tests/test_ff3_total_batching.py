"""FF-3 total-energy batches: fragments, charges, intra/inter pairs, hops."""

import numpy as np
import pytest
import torch

from apnet_pt.ff2 import total_batching as tb

WATER = (np.array([8, 1, 1]), np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]))
ETHANE = (np.array([6, 6, 1, 1, 1, 1, 1, 1]),
          np.array([[0, 0, 0], [1.53, 0, 0], [-0.39, 1.03, 0], [-0.39, -0.51, 0.89],
                    [-0.39, -0.51, -0.89], [1.92, -1.03, 0], [1.92, 0.51, 0.89],
                    [1.92, 0.51, -0.89]]))


def _rec(z, pos, charge=0, energy=-1.0):
    return {"atomic_numbers": z, "positions": pos, "charge": charge,
            "energy": energy, "forces": np.zeros((len(z), 3)),
            "source": "toy", "theory": "x", "multiplicity": 1}


def _shift(pos, dx):
    return pos + np.array([dx, 0, 0])


def test_hops_ethane():
    z, pos = ETHANE
    top = tb.topology(z, pos, 0)
    assert top["frag"].max() == 0 and top["rule"] == tb.RULE_SINGLE
    i, j, h = top["intra"]
    hop = {(a, b): c for a, b, c in zip(i, j, h)}
    assert hop[(0, 1)] == 1          # C-C
    assert hop[(0, 5)] == 2          # C1 ... H on C2 (1-3)
    assert hop[(2, 5)] == 3          # H-C-C-H (1-4)
    assert len(top["inter"][0]) == 0


def test_dimer_and_ion_cluster_charges():
    z, pos = WATER
    dz = np.concatenate([z, z]); dpos = np.concatenate([pos, _shift(pos, 3.0)])
    top = tb.topology(dz, dpos, 0)
    assert top["frag"].tolist() == [0, 0, 0, 1, 1, 1]
    assert top["rule"] == tb.RULE_NEUTRAL
    assert len(top["inter"][0]) == 9 and len(top["intra"][0]) == 6
    # Na+ with two waters, total +1
    cz = np.concatenate([[11], z, z])
    cpos = np.concatenate([[[0, 0, 0]], _shift(pos, 2.4), _shift(pos, -3.0)])
    top = tb.topology(cz, cpos, 1)
    assert top["frag_charge"].tolist() == [1, 0, 0] and top["rule"] == tb.RULE_IONS
    # glycine-like zwitterion pair cannot be told apart: two charged polyatomics
    q, rule = tb.fragment_charges(np.array([6, 6, 8, 8]), np.array([0, 0, 1, 1]), 1)
    assert rule == tb.RULE_AMBIGUOUS and q.sum() == 1


def test_batch_layout_is_ff2_compatible():
    z, pos = WATER
    recs = [_rec(*ETHANE), _rec(np.concatenate([z, z]),
                                np.concatenate([pos, _shift(pos, 3.0)]))]
    b = tb.batch_from_records(recs, r_cut=5.0, mode="fragments")
    assert b["n"] == 2 and b["z"].shape == (14,)
    assert b["monomer"].tolist() == [0] * 8 + [1, 1, 1, 2, 2, 2]
    assert b["monomer_charge"].tolist() == [0.0, 0.0, 0.0]
    # trunk edges never cross monomers in the default scope
    src, dst = b["edges"]
    assert torch.equal(b["monomer"][src], b["monomer"][dst])
    assert torch.all(b["monomer"][b["ai"]] != b["monomer"][b["aj"]])
    assert torch.all(b["monomer"][b["intra_i"]] == b["monomer"][b["intra_j"]])
    assert b["ai"].numel() == 9 and b["intra_i"].numel() == 28 + 6
    assert "pol_k" in b and b["slots"].shape == (2, 8)
    wide = tb.batch_from_records(recs, r_cut=5.0, mode="fragments", edge_scope="structure")
    assert wide["edges"].shape[1] > b["edges"].shape[1]
    assert b["has_energy"].all() and b["has_forces"].all()


def test_prepare_keeps_ion_exemption():
    z, pos = WATER
    cz = np.concatenate([[11], z])
    cpos = np.concatenate([[[0, 0, 0]], _shift(pos, 2.4)])
    b = tb.batch_from_records([_rec(cz, cpos, charge=1)], r_cut=5.0, mode="fragments")
    assert b["atom_frag"].tolist() == [0, 1, 1, 1]
    assert b["monomer_charge"].tolist() == [1.0, 0.0]
    assert b["theory"] == ["x"]


def test_continuous_mode_has_no_topology():
    z, pos = WATER
    cz = np.concatenate([[11], z, z])
    cpos = np.concatenate([[[0, 0, 0]], _shift(pos, 2.4), _shift(pos, -3.0)])
    recs = [_rec(*ETHANE), _rec(cz, cpos, charge=1)]
    b = tb.batch_from_records(recs, r_cut=5.0, diagnostics=True)
    assert b["mode"] == "continuous"
    assert torch.equal(b["monomer"], b["atom_dimer"])          # one unit per structure
    assert b["monomer_charge"].tolist() == [0.0, 1.0]
    assert b["num_unpaired_electrons"].tolist() == [0, 0]
    assert b["dipole"].shape == (2, 3) and not b["has_dipole"].any()
    assert b["mbd_a0"].shape == (15,) and not b["has_mbd_a0"].any()
    assert b["ai"].numel() == 28 + 21                          # every pair i < j
    assert "intra_i" not in b and "charge_rule" not in b
    src, dst = b["edges"]
    assert torch.equal(b["atom_dimer"][src], b["atom_dimer"][dst])
    assert b["edges"].shape[1] > 0 and b["edge_same_frag"].all()
    assert b["diag_frag_charge"].tolist() == [0, 1, 0, 0]       # diagnostics only
    assert b["diag_hops"].shape == b["ai"].shape
    assert b["diag_hops"][:28].min() == 1 and b["diag_hops"][28:].max() == tb.MAX_HOPS
    plain = tb.batch_from_records(recs, r_cut=5.0)
    assert "diag_frag" not in plain and "diag_charge_rule" not in plain


def test_heavy_elements_get_diagnostics_and_batches():
    """Z > 54 (OMol25 metal complexes): continuous batches and diagnostics."""
    pt = (np.array([78, 17, 17]), np.array([[0, 0, 0], [2.3, 0, 0], [-2.3, 0, 0]]))
    b = tb.batch_from_records([_rec(*pt, charge=-1)], diagnostics=True)
    assert b["diag_frag"].tolist() == [0, 0, 0]       # Pt-Cl bonded (r_cov 1.36+1.02)
    assert b["z"].max() == 78

"""Regression tests for the single AP3(FF-3) inference checkpoint."""

from io import BytesIO

import numpy as np
import pytest
import qcelemental as qcel
import torch

from apnet_pt.ap3_ff3 import AP3FF3
from apnet_pt.ap3_ff3.batching import make_batch
from apnet_pt.ap3_ff3.charges import monomer_populations
from apnet_pt.ap3_ff3.head import envelope


def molecule(text):
    return qcel.models.Molecule.from_data(
        text + "\nunits angstrom\nno_reorient\nno_com"
    )


WATER = molecule(
    """0 1
O 0 0 0
H .7586 0 .5043
H -.7586 0 .5043
--
0 1
O 0 0 3
H .7586 0 3.5043
H -.7586 0 3.5043"""
)
SALT = molecule("1 1\nNa 0 0 0\n--\n-1 1\nCl 2.9 0 0")
FAR = molecule("0 1\nH 0 0 0\nH 0 0 .74\n--\n0 1\nH 8 0 0\nH 8 0 .74")


def test_component_cutoffs():
    values = envelope(torch.tensor([1.0, 2.5, 4.0, 5.0, 6.0]))
    assert (values > 0).tolist() == [
        [False] * 4,
        [True, True, False, True],
        [True, False, False, True],
        [False, False, False, True],
        [False] * 4,
    ]


def test_invalid_inputs():
    model = AP3FF3()
    assert model.predict_qcel_mols([]).shape == (0, 4)
    with pytest.raises(ValueError, match="two fragments"):
        model.predict_qcel_mols([molecule("0 1\nHe 0 0 0")])
    with pytest.raises(ValueError, match="30"):
        model.predict_qcel_mols([molecule("2 1\nZn 0 0 0\n--\n-1 1\nCl 2 0 0")])
    with pytest.raises(ValueError, match="batch_size"):
        model.predict_qcel_mols([WATER], batch_size=0)


def test_monomer_populations_and_layout():
    batch = make_batch([WATER, SALT, FAR], torch.ones(55))
    mon = batch["monomer"]
    i, j = batch["ai"], batch["aj"]
    assert torch.equal(mon[i] + 1, mon[j])
    assert batch["short_pairs"].numel() == 10
    z = batch["z"].double()
    totals = (
        torch.zeros(6, dtype=z.dtype).index_add(0, mon, z) - batch["monomer_charge"]
    )
    n, _, _ = monomer_populations(z, z.sqrt(), z.sqrt(), mon, totals)
    torch.testing.assert_close(torch.zeros_like(totals).index_add(0, mon, n), totals)


def test_reject_wrong_checkpoint(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"state_dict": {}}, bad)
    with pytest.raises(ValueError, match="SHA-256"):
        AP3FF3.from_pretrained(bad)


@pytest.mark.pretrained_models()
def test_pretrained_components_and_serialization():
    model = AP3FF3.from_pretrained()
    # Original frozen e50 + e49 scorer, CPU, mixed precision. Not reference QM.
    expected = np.array(
        [
            [-2.59276179, 2.81536042, -0.35929660, -1.35184933],
            [-115.984591, 5.44221203, -6.02556723, -1.53541405],
            [3.58686468e-4, 1.82417202e-9, -4.68666798e-7, -6.64815628e-4],
        ]
    )
    mols = [WATER, SALT, FAR]
    pred = model.predict_qcel_mols(mols, batch_size=3)
    np.testing.assert_allclose(pred, expected, rtol=0, atol=5e-5)
    swapped = molecule("-1 1\nCl 2.9 0 0\n--\n1 1\nNa 0 0 0")
    np.testing.assert_allclose(
        model.predict_qcel_mols([swapped])[0], expected[1], rtol=0, atol=5e-5
    )
    data = BytesIO()
    torch.save(model.state_dict(), data)
    data.seek(0)
    restored = AP3FF3()
    restored.load_state_dict(torch.load(data, weights_only=True))
    single = restored.predict_qcel_mols(mols, batch_size=1)
    np.testing.assert_allclose(single, pred, rtol=0, atol=5e-5)

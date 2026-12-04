"""Model-agnostic total-energy training: packing, forces, loss, resume."""

import numpy as np
import pytest
import torch

from apnet_pt.ff2 import total_batching as tb
from apnet_pt.ff2.so3lr_trunk import SO3LRTrunk
from apnet_pt.total_energy import (ElementShift, LossConfig, SO3LRAtomHead,
                                   SumEnergy, TrainConfig, Trainer,
                                   energy_and_forces, loss_terms, pack_records,
                                   pair_count)

WATER = (np.array([8, 1, 1]), np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]))


def _rec(n_water, seed, theory="x", subset="train__toy"):
    rng = np.random.default_rng(seed)
    z = np.concatenate([WATER[0]] * n_water)
    pos = np.concatenate([WATER[1] + np.array([3.0 * k, 0, 0]) for k in range(n_water)])
    pos = pos + 0.05 * rng.standard_normal(pos.shape)
    return {"atomic_numbers": z, "positions": pos, "charge": 0, "multiplicity": 1,
            "energy": -0.3 * n_water + 0.01 * rng.standard_normal(),
            "forces": 0.1 * rng.standard_normal(pos.shape),
            "source": "toy", "theory": theory, "subset": subset}


def _model(groups=("toy|x",)):
    torch.manual_seed(0)
    trunk = SO3LRTrunk.from_preset("so3lr-tauri-s-2606").double()
    return SumEnergy(nn=SO3LRAtomHead(trunk, list(groups), hidden=16),
                     shift=ElementShift(list(groups)))


def test_pack_respects_budgets():
    recs = [_rec(n, n) for n in (1, 5, 2, 8, 1, 1)]
    chunks = list(pack_records(recs, max_atoms=20, max_pairs=200))
    assert sum(len(c) for c in chunks) == len(recs)
    for c in chunks:
        n = [len(r["atomic_numbers"]) for r in c]
        assert len(c) == 1 or (sum(n) <= 20 and sum(pair_count(k) for k in n) <= 200)
    # a record over budget alone is its own batch
    assert [len(c) for c in pack_records([_rec(8, 0)], max_pairs=10)] == [1]


def test_untrained_model_predicts_reference_and_forces_are_gradients():
    model = _model()
    b = tb.batch_from_records([_rec(2, 0), _rec(3, 1)])
    out = energy_and_forces(model, b)
    assert torch.equal(out["energy"], torch.zeros(2, dtype=torch.float64))
    # perturb the zero head so forces are nonzero, then check -dE/dR by FD
    with torch.no_grad():
        model.terms["nn"].head[-1].weight.normal_(0, 0.1)
    out = energy_and_forces(model, b)
    i, a, h = 4, 1, 1e-5
    def e(dx):
        R = b["R"].clone(); R[i, a] += dx
        return float(model({**b, "R": R})["energy"].sum())
    fd = -(e(h) - e(-h)) / (2 * h)
    assert out["forces"][i, a].item() == pytest.approx(fd, rel=1e-5, abs=1e-8)


def test_diagnostics_never_reach_the_model():
    b = tb.batch_from_records([_rec(2, 0)], diagnostics=True)
    with pytest.raises(ValueError, match="diag_"):
        energy_and_forces(_model(), b)


def test_loss_masks_missing_labels():
    recs = [_rec(2, 0), _rec(2, 1)]
    recs[1]["energy"] = None
    recs[1]["forces"] = None
    b = tb.batch_from_records(recs)
    out = energy_and_forces(_model(), b)
    t = loss_terms(out, b, LossConfig())
    assert torch.isfinite(t["loss"])
    assert t["e_err"][1] == 0 and t["f_err"][6:].abs().sum() == 0


def test_training_reduces_loss_and_resumes_identically(tmp_path):
    train = [_rec(1 + k % 3, k) for k in range(12)]
    val = [_rec(2, 100 + k, subset="val__toy") for k in range(3)]
    cfg = TrainConfig(epochs=4, lr=3e-3, warmup_steps=2, max_atoms=12,
                      max_pairs=None, max_structures=None, log_every=1, ckpt_every=3)
    lc = LossConfig()

    def trainer(out, stop_at=None):
        tr = Trainer(_model(), train, val, None, out, cfg, lc, "cpu")
        if stop_at is not None:      # what SIGTERM does: flag, then save and return
            def stop(rec):
                if rec.get("step") == stop_at:
                    tr._stop = True
            tr.log_fn = stop
        tr.resume(out / "last.pt")
        return tr

    full = trainer(tmp_path / "a")
    assert full.fit() == "done"
    assert full.state["step"] == full.total_steps == sum(full.epoch_steps)
    hist = [h["loss"] for h in full.state["history"]]
    assert hist[-1] < hist[0]
    # interrupted mid-epoch, then resumed by a fresh trainer: same weights
    part = trainer(tmp_path / "b", stop_at=full.steps_per_epoch + 2)
    assert part.fit() == "interrupted"
    resumed = trainer(tmp_path / "b")
    assert resumed.state["step"] == full.steps_per_epoch + 2
    assert resumed.fit() == "done"
    for (k, v), (_, w) in zip(full.model.state_dict().items(),
                              resumed.model.state_dict().items()):
        assert torch.allclose(v, w, atol=1e-12), k

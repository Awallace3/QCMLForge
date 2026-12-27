"""Choosing what to compute next from the disagreement of several models."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import qcelemental as qcel

from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model
from qcmlforge import qca_training as qt
from qcmlforge import selection, splits

WATER = "O 0 0 0\nH 0.76 0 0.59\nH -0.76 0 0.59"
SPEC = "sapt0"


def _dimer(distance):
    h = distance + 0.59
    b = f"O 0 0 {distance}\nH 0.76 0 {h}\nH -0.76 0 {h}"
    return qcel.models.Molecule.from_data(
        f"0 1\n{WATER}\n--\n0 1\n{b}\nunits angstrom\nno_com\nno_reorient"
    )


def _dataset(molecules, status):
    """Stand-in for a qcportal dataset; `status` is that of submitted entries."""
    return SimpleNamespace(
        name="fake",
        specification_names=[SPEC, "other"],
        entry_names=list(molecules),
        detailed_status=lambda: [(n, s, state) for (n, s), state in status.items()],
        iterate_entries=lambda names: (
            SimpleNamespace(name=n, molecule=molecules[n]) for n in names
        ),
    )


@pytest.fixture
def pool():
    molecules = {f"w{i}": _dimer(2.8 + 0.4 * i) for i in range(5)}
    return selection.uncomputed_dimers(_dataset(molecules, {}), SPEC)


def test_uncomputed_dimers_are_entries_without_a_record(capsys):
    molecules = {name: _dimer(3.0) for name in ("new", "done", "failed", "elsewhere")}
    molecules["monomer"] = qcel.models.Molecule.from_data(WATER + "\nunits angstrom")
    ds = _dataset(
        molecules,
        {
            ("done", SPEC): "complete",
            ("failed", SPEC): "error",
            ("elsewhere", "other"): "complete",
        },
    )
    pool = selection.uncomputed_dimers(ds, SPEC)
    assert pool["entry_name"].tolist() == ["elsewhere", "new"]
    printed = capsys.readouterr().out
    assert "Skipped 1 entries" in printed
    assert "1 submitted entries are not complete" in printed
    np.testing.assert_allclose(pool["RB"][0][0], [0, 0, 3.0], atol=1e-6)
    with pytest.raises(ValueError, match="no specification"):
        selection.uncomputed_dimers(ds, "typo")


@pytest.fixture
def silent_model():
    """Returns one row per molecule, and accepts none, like the real models."""
    return SimpleNamespace(
        predict_qcel_mols=lambda molecules, batch_size: np.zeros((len(molecules), 4))
    )


def test_nothing_left_to_compute(pool, silent_model):
    """The last round ends with an empty choice, not with an error."""
    ds = _dataset({"done": _dimer(3.0)}, {("done", SPEC): "complete"})
    rest = selection.uncomputed_dimers(ds, SPEC)
    assert rest.empty and list(rest) == list(pool)
    for _ in range(2):  # once for val, once for test
        rest = splits.drop_groups(rest, pool, "system")
    predictions = selection.predict([silent_model] * 2, rest)
    assert predictions.shape == (2, 0, 4)
    with pytest.warns(UserWarning, match="only 0 of 3"):
        chosen = selection.select(
            rest, selection.disagreement(predictions), 3, max_per_group=1
        )
    assert chosen.empty and "entry_name" in chosen


def test_a_pool_of_unsupported_elements_has_no_scores(pool, silent_model):
    pool = pool.assign(ZB=[np.array([54, 1, 1])] * len(pool))
    predictions = selection.predict([silent_model] * 2, pool)
    assert predictions.shape == (2, len(pool), 4) and np.isnan(predictions).all()


def test_a_model_may_return_one_number_per_dimer(pool):
    model = SimpleNamespace(
        predict_qcel_mols=lambda molecules, batch_size: np.arange(len(molecules))
    )
    predictions = selection.predict([model] * 2, pool)
    assert predictions.shape == (2, 5, 1)


def test_pool_has_the_columns_that_splits_need(pool):
    parts = {"train": pool[:2], "test": pool[2:3]}
    assert splits.drop_groups(pool, parts["test"], "system").empty
    grown = splits.extend(parts, pool, "entry")
    assert len(grown["train"]) == 4


def test_disagreement_is_the_spread_of_each_term():
    predictions = np.zeros((2, 3, 4))
    predictions[:, 1, 0] = [1.0, -1.0]  # sample standard deviation sqrt(2)
    # Opposite shifts leave the total alone, but the models do disagree.
    predictions[:, 2, 0], predictions[:, 2, 1] = [1.0, -1.0], [-1.0, 1.0]
    np.testing.assert_allclose(
        selection.disagreement(predictions), [0.0, np.sqrt(2), 2.0]
    )


@pytest.mark.parametrize("shape", [(1, 5, 4), (5, 4)])
def test_disagreement_needs_several_models(shape):
    with pytest.raises(ValueError, match="at least 2"):
        selection.disagreement(np.zeros(shape))


def test_select_takes_the_highest_scores_first(pool, capsys):
    chosen = selection.select(pool, [0.1, np.nan, 3.0, 2.0, 0.5], 2)
    assert chosen["entry_name"].tolist() == ["w2", "w3"]
    assert chosen["score"].tolist() == [3.0, 2.0]
    assert "Skipped 1 rows" in capsys.readouterr().out


def test_select_never_takes_a_row_without_a_score(pool):
    with pytest.warns(UserWarning, match="only 4 of 5"):
        chosen = selection.select(pool, [1.0, np.nan, 1.0, 1.0, 1.0], 5)
    assert "w1" not in set(chosen["entry_name"])


def test_select_limits_each_group(pool):
    pool = pool.assign(kind=["a", "a", "a", "b", "b"])
    scores = [5.0, 4.0, 3.0, 2.0, 1.0]
    chosen = selection.select(pool, scores, 2, "kind", max_per_group=1)
    assert chosen["entry_name"].tolist() == ["w0", "w3"]
    with pytest.warns(UserWarning, match="only 1 of 2"):
        selection.select(pool, scores, 2, "system", max_per_group=1)


@pytest.mark.parametrize(
    "scores, n, limit", [([1.0], 1, None), ([1.0] * 5, 0, None), ([1.0] * 5, 1, 0)]
)
def test_select_rejects_bad_arguments(pool, scores, n, limit):
    with pytest.raises(ValueError):
        selection.select(pool, scores, n, max_per_group=limit)


@pytest.mark.pretrained_models("ap2_fused_ensemble")
def test_published_models_score_a_pool(pool):
    """Real models: rows line up, unsupported elements get no score."""
    models = [
        APNet2_AM_Model(use_GPU=False).set_pretrained_model(model_id=i) for i in (1, 2)
    ]
    strange = pool[:1].assign(entry_name="xenon")
    strange["ZB"] = [np.array([54, 1, 1])]
    mixed = pd.concat([pool[:1], strange, pool[1:]], ignore_index=True)
    predictions = selection.predict(models, mixed, batch_size=2)
    assert predictions.shape == (2, 6, 4)
    assert np.isnan(predictions[:, 1]).all()
    alone = models[1].predict_qcel_mols([_dimer(2.8 + 0.4 * 4)])
    np.testing.assert_allclose(predictions[1, 5], alone[0], atol=1e-4)
    scores = selection.disagreement(predictions)
    assert np.isnan(scores).tolist() == [False, True, False, False, False, False]
    assert (scores[[0, 2, 3, 4, 5]] > 0).all()
    chosen = selection.select(mixed, scores, 5)
    assert "xenon" not in set(chosen["entry_name"])


def test_no_pytorch_until_predict():
    code = (
        "import sys; from qcmlforge import selection; assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_collected_labels_match_the_pool(pool):
    """A chosen entry comes back from `sapt_dimers` as the same training row."""
    molecule = _dimer(2.8)
    terms = dict.fromkeys(("elst", "exch", "ind", "disp", "total"), 0.0)
    record = SimpleNamespace(
        molecule=molecule,
        properties={f"sapt {term} energy": value for term, value in terms.items()},
    )
    ds = SimpleNamespace(
        name="fake",
        specification_names=[SPEC],
        iterate_records=lambda **_: [("w0", SPEC, record)],
    )
    labelled = qt.sapt_dimers(ds, SPEC)
    for column in ("entry_name", "spec_name", "ZA", "RB", "TQA"):
        assert splits._same(pool[column][0], labelled[column][0])

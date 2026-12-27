"""Choose which dimers to compute next, by how much several models disagree.

>>> pool = uncomputed_dimers(ds, "sapt0")               # entries without a record
>>> pool = splits.drop_groups(pool, parts["test"], "system")
>>> scores = disagreement(predict(models, pool))        # kcal/mol
>>> chosen = select(pool, scores, 100, group="system", max_per_group=5)
>>> ds.submit(chosen["entry_name"].tolist(), specification_names="sapt0")

Train the models on the same split from different random weights, or finetune
different members of a published ensemble. Where the data pins the answer down they
agree; where it does not, they differ. Disagreement needs no labels, but it is not an
error bar: models that share a mistake agree on it.

It favors strong interactions, where errors in kcal/mol are large. Expect the largest
errors to fall, and not those of a typical dimer; see docs/growing-datasets.md.

The scores are a plain array with one value per row, so your own can replace
`disagreement`: anything where larger means "compute this first".
"""

import warnings
from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd

from . import splits
from .qca_training import _monomers, _table

POOL_COLUMNS = ["entry_name", "spec_name", "RA", "ZA", "TQA", "RB", "ZB", "TQB"]


def uncomputed_dimers(ds, specification_name: str) -> pd.DataFrame:
    """The dimers of `ds` that have no record for this specification yet.

    One row per dimer, with the columns of `qca_training.sapt_dimers` except the
    labels. Entries that were submitted, including those that failed, are left out.
    """
    if specification_name not in ds.specification_names:
        raise ValueError(
            f"{ds.name!r} has no specification {specification_name!r}; "
            f"available: {list(ds.specification_names)}"
        )
    submitted = {
        entry_name: status
        for entry_name, name, status in ds.detailed_status()
        if name == specification_name
    }
    unfinished = sum(status != "complete" for status in submitted.values())
    if unfinished:
        print(f"{unfinished} submitted entries are not complete; they stay out")
    names = [name for name in ds.entry_names if name not in submitted]
    rows, skipped = [], 0
    for entry in ds.iterate_entries(names) if names else ():
        if len(entry.molecule.fragments) != 2 or not np.all(entry.molecule.real):
            skipped += 1
            continue
        rows.append(
            {
                "entry_name": entry.name,
                "spec_name": specification_name,
                **_monomers(entry.molecule),
            }
        )
    if skipped:
        print(f"Skipped {skipped} entries that are not two real fragments")
    return _table(rows) if rows else pd.DataFrame(columns=POOL_COLUMNS)


def predict(models: Sequence, df: pd.DataFrame, batch_size: int = 16) -> np.ndarray:
    """Predictions of every model for every dimer, ``(n_models, n_dimers, n_terms)``.

    `models` are pairwise models of `apnet_pt`, or any objects with their
    ``predict_qcel_mols(molecules, batch_size=)``. Dimers with elements that
    `apnet_pt` does not support are NaN, whatever the model.
    """
    from apnet_pt.constants import z_to_elem  # imports PyTorch
    from apnet_pt.util import dimerdata_to_qcel

    supported = np.array(
        [z_to_elem.keys() >= {*row.ZA, *row.ZB} for row in df.itertuples()], dtype=bool
    )
    molecules = [
        dimerdata_to_qcel(row.RA, row.RB, row.ZA, row.ZB, int(row.TQA), int(row.TQB))
        for row in df[supported].itertuples()
    ]
    predictions = []
    for model in models:
        energies = np.asarray(model.predict_qcel_mols(molecules, batch_size=batch_size))
        if energies.ndim == 1:
            energies = energies[:, None]
        predictions.append(np.full((len(df), energies.shape[1]), np.nan))
        predictions[-1][supported] = energies
    return np.stack(predictions)


def disagreement(predictions: np.ndarray) -> np.ndarray:
    """How far apart the models are on each dimer, in the unit of `predictions`.

    The standard deviation over the models of each energy term, combined as the root
    of the sum of squares. Terms are compared one by one, because errors in
    electrostatics and exchange can cancel in the total.
    """
    predictions = np.asarray(predictions)
    if predictions.ndim != 3 or len(predictions) < 2:
        raise ValueError(
            "predictions must be (n_models, n_dimers, n_terms) for at least 2 "
            f"models, got shape {predictions.shape}"
        )
    return np.sqrt(predictions.var(axis=0, ddof=1).sum(axis=-1))


def select(
    df: pd.DataFrame,
    scores: Sequence[float],
    n: int,
    group: splits.Group = "system",
    max_per_group: int | None = None,
) -> pd.DataFrame:
    """The `n` rows of `df` with the highest scores, highest first.

    `max_per_group` limits the rows from each `group`, which is any group of
    `qcmlforge.splits`, so that geometries of one system cannot fill the list. Fewer
    than `n` rows come back if the limit or the pool runs out. Rows with a NaN score
    are never chosen. The scores are returned in a ``score`` column.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(df),):
        raise ValueError(f"got scores of shape {scores.shape} for {len(df)} rows")
    if n < 1 or (max_per_group is not None and max_per_group < 1):
        raise ValueError("n and max_per_group must be at least 1")
    order = np.argsort(-scores, kind="stable")  # NaN last
    order = order[~np.isnan(scores[order])]
    if len(order) < len(df):
        print(f"Skipped {len(df) - len(order)} rows without a score")
    if max_per_group is not None:
        keys, taken, kept = splits.group_keys(df, group), Counter(), []
        for row in order:
            if len(kept) == n:
                break
            if all(taken[key] < max_per_group for key in keys[row]):
                taken.update(keys[row])
                kept.append(row)
        order = np.array(kept, dtype=int)
    if len(order) < n:
        warnings.warn(f"only {len(order)} of {n} rows could be chosen", stacklevel=2)
    chosen = order[:n]
    return df.iloc[chosen].assign(score=scores[chosen]).reset_index(drop=True)

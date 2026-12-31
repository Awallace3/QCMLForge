# Split a dataset, and add data after training

```python
from qcmlforge import qca_training as qt, splits

df = qt.sapt_dimers(ds, "my spec")
parts = splits.split(df, "system")  # {"train": 80 %, "val": 10 %, "test": 10 %}
qt.write_dimers(**parts, root="data_qca")
```

Training keeps the epoch with the lowest loss on **val**, so test stays unseen.
For train/test only, pass `{"train": 0.9, "test": 0.1}`; test then picks the epoch
too, and its error is optimistic. The fractions must add up to 1. They are
approximate, because groups stay whole. `split` prints the actual ones and warns when
one is more than 5 percentage points off.

`seed` (42 by default) changes which groups go where. The same seed and the same rows
in the same order give the same split. `sapt_dimers` and the other collectors sort their
rows by entry name, so collecting the same records again gives the same order.

`python examples/qca/split/main.py` runs the main steps of this page on a small
table, without a server. Edit the settings at the top of its `main()` to try others.

## Choose or write a splitter

| Splitter | Rows that stay in one split |
|---|---|
| `"entry"` | the same entry name (what `split_by_entry` does) |
| `"system"` | the same pair of monomers, in any geometry |
| `"monomer"` | every val dimer has a monomer not in train, and every test dimer one in neither train nor val |
| a column name | the same value in that column, such as a SMILES string |

Monomers are recognized by formula and charge, so isomers count as one.

Your own splitter is a function that names the split of each row:

```python
import numpy as np

def largest_to_test(df, fractions, existing, seed):
    size = df["ZA"].map(len) + df["ZB"].map(len)
    rank = size.rank(method="first", pct=True)
    return np.where(rank > 1 - fractions["test"], "test", "train")

parts = splits.split(df, largest_to_test, {"train": 0.9, "test": 0.1})
```

`existing` holds the tables made so far: empty in `split`, and the current split in
`extend`. If you only want other groups, wrap a function that returns each row's
group. It then follows existing groups and fills the fractions like the built-ins:

```python
by_size = splits.by_group(lambda df: df["ZA"].map(len) + df["ZB"].map(len))
```

## Add data after training

When more records finish, add them to the split. Rows that are already in it never
move:

```python
parts = qt.read_split("data_qca")
have = {name for part in parts.values() for name in part["entry_name"]}
new = qt.sapt_dimers(ds, "my spec", [n for n in ds.entry_names if n not in have])
parts = splits.extend(parts, new, "system")
qt.write_dimers(**parts, root="data_qca")
```

Then train again with `pre_trained_model_path` set to the last checkpoint and a new
`model_path`. With a built-in splitter, a new row whose group is already in the split
joins it. The options decide where the rest go:

| Options | Unseen groups go to |
|---|---|
| none | train |
| `fractions` | each split, by its share of the new entries |
| `fractions, of="total"` | the splits that are below their share of all entries |

- **Compare rounds on the same rows.** `extend` numbers the additions in a `round`
  column, so `test[test["round"] == 0]` is the original test set.
- **Use one splitter throughout.** The files do not record which one was used.
- **Keep benchmarks out** with `splits.drop_groups(new, benchmark, "system")`.
- **Keep a published test set** with a splitter that sends its entries to test, such
  as `fixed_test` in `scripts/build_splinter_fsapt.py`. It works in `split` and
  `extend`.
- **Split related tables alike.** `splits.split_like(fragments, parts, "system")`
  gives F-SAPT rows the split of the SAPT dimers, so that finetuning does not see
  test dimers. With `"monomer"` it does the same for MBIS monomers and the atomic
  model.
- **Atomic models need a written split to grow.** `write_monomers(df, root)` lets
  `AtomModel` draw a random split, which changes when rows are added.
  `write_monomers(**parts, root=root)` fixes it.
- **Existing train/test data can gain a val split**: pass `fractions` with `"val"`
  to `extend`. A write that would leave out a split the folder already has raises.
- **Every write featurizes all rows again**, at roughly 1 ms per dimer.

## Let the models choose what to compute

Put every candidate into the QCArchive dataset, but submit only some of them. Train
several models on those, and compute next the dimers on which they disagree most:

```python
from qcmlforge import selection

pool = selection.uncomputed_dimers(ds, "my spec")  # entries without a record
pool = splits.drop_groups(pool, parts["test"], "system")  # and the same for val
predictions = selection.predict(models, pool)
scores = selection.disagreement(predictions)  # kcal/mol
chosen = selection.select(pool, scores, 100, group="system", max_per_group=5)
ds.submit(chosen["entry_name"].tolist(), specification_names="my spec")
```

When they finish, add them as above and continue training every model.
`examples/qca/select/main.py` runs one round from start to end.

- **Train the models on the same split**, from different random weights or from
  different published ones (`set_pretrained_model(model_id=1)`, `2`, ...).
- **Drop the val and test systems from the pool.** `extend` would send them to val or
  test, where they do not improve the model.
- **`max_per_group` spreads the choice** over more systems. In the test below it made
  no measurable difference.
- **Use your own score** in place of `disagreement`: any array with one number per
  row, where larger means "compute this first".
- **Disagreement is not an error bar.** It ranks dimers. Models that share a mistake
  agree on it.

### What to expect

**Disagreement finds the dimers that the models get wrong**, before any label exists:

![True error of the candidates, grouped by disagreement](images/selection-error.png)

**It lowers the largest errors, not the typical one.** Disagreement in kcal/mol is
largest for strong interactions, such as ions and close contacts, so those are what it
adds. If the typical dimer matters more to you, choose at random or use another score.

Both were tested on SAPT0 dimers of at most 16 atoms whose labels were hidden. Four
AP-Net2 models were trained from scratch on 300 random dimers, then twice on 200 more,
chosen from 2,500. Six random splits, each with its own 800 test dimers:

![Test error after training on random dimers or on those with the most disagreement](images/selection-training.png)

These are small models far from converged. The effect may differ when you finetune
published models on more data, so keep a test set and check.

## Score the test set

```python
from apnet_pt import util

molecules, labels = util.load_dimer_dataset(
    "data_qca/raw/dimers_qca_test.pkl",
    columns=["Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"],
)
errors = model.predict_qcel_mols(molecules, batch_size=16) - labels  # kcal/mol
```

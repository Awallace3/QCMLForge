# Examples: from QM data to model predictions

```text
QCFractal server ──┐
                   ├─> collect ─> split ─> write ─> train ─> predict
QCEngine *.json ───┘
```

Every script runs from top to bottom and has no command-line options. Edit the
settings at the top of `main()`, then run it from any folder. Each takes about a
minute and starts its own temporary QCArchive server, so nothing needs to be set up
beyond the environment:

```bash
conda env create -f examples/qca/environment.yml
conda activate qcml-qca
pip install -e .
python examples/qca/sapt/main.py
```

The examples use a few small molecules and small basis sets. They show the steps;
the trained models are not useful.

## Train a model

| Script | What it does | Change it for your own work |
|---|---|---|
| [`qca/sapt/main.py`](qca/sapt/main.py) | SAPT(PBE0) on two dimers, then trains AP-Net2 on the four components. **Start here.** | the dataset and specification passed to `sapt_dimers` |
| [`qca/atom_model/main.py`](qca/atom_model/main.py) | MBIS charges, dipoles and quadrupoles of nine monomers, then trains the atomic model | the dataset passed to `mbis_monomers` |
| [`qca/fsapt/main.py`](qca/fsapt/main.py) | F-SAPT0 on two dimers, then finetunes the published AP-Net2 on energies between functional groups | the atoms of each group, in the entry attributes, or pass `fragments=qt.functional_group_fragments` to choose them automatically |
| [`qca/add_data/main.py`](qca/add_data/main.py) | trains, computes more dimers, adds them without moving old ones, continues training, and scores both models on the same test set | `MONOMERS`, `distances`, and how new systems are divided |
| [`qca/select/main.py`](qca/select/main.py) | trains three models, computes only the candidates on which they disagree most, and continues training on those too | `add_dimers`, `n_next`, and the score passed to `select` |
| [`qca/cotrain/main.py`](qca/cotrain/main.py) | psi4 energies and forces of single molecules, SAPT0 components of dimers of *other* molecules, then trains one small network on both | the two datasets, and `SmallModel` |

`cotrain` is for data of two kinds. Energies and forces teach how atoms bond, SAPT
components teach how molecules interact, and the two datasets share no molecule. The
network needs both to get both right. Mean errors on the test geometries:

| Trained on | Forces (eV/Å) | SAPT components (kcal/mol) |
|---|---|---|
| nothing | 1.89 | 1.02 |
| energies and forces | 0.27 | 4.29 |
| SAPT components | 1.92 | 0.04 |
| both | 0.27 | 0.20 |

`select` starts from 16 of 60 candidates. Its models then chose these 8, mostly close
contacts:

![Disagreement of the three models on every candidate, and the eight they chose](../docs/images/selection-example.png)

## Prepare data

| Script | What it does | Change it for your own work |
|---|---|---|
| [`qca/split/main.py`](qca/split/main.py) | splits a small table by entry, system, monomer or your own function, then adds data to it; runs in a second, without a server | copy the splitter you want |
| [`qca/sapt/qcsc.py`](qca/sapt/qcsc.py) | saves a QCArchive dataset as QCSchema `*.json` files, and makes a training set from such a folder | `folder`, to use results that never were on QCArchive |

## Only compute

| Script | What it computes |
|---|---|
| [`qca/dft/main.py`](qca/dft/main.py) | PBE0 energies, MBIS charges and gradients |
| [`qca/interaction_energy/main.py`](qca/interaction_energy/main.py) | counterpoise-corrected wB97M-V interaction energies |
| [`qca/qmmm/main.py`](qca/qmmm/main.py) | B3LYP QM/MM interaction energies with point charges |

## Predict with a trained model

The training scripts save the best epoch under `data_qca/<task>/`. After
`qca/sapt/main.py`:

```python
import qcelemental as qcel

from apnet_pt.AtomPairwiseModels.apnet2_fused import APNet2_AM_Model

dimer = qcel.models.Molecule.from_data("""
0 1
O 0.000000 0.000000  0.000000
H 0.758602 0.000000  0.504284
H 0.260455 0.000000 -0.872893
--
0 1
O 3.000000 0.500000  0.000000
H 3.758602 0.500000  0.504284
H 3.260455 0.500000 -0.872893
""")
model = APNet2_AM_Model(pre_trained_model_path="data_qca/sapt/ap2.pt")
print(model.predict_qcel_mols([dimer]))  # elst, exch, ind, disp in kcal/mol
```

To predict with the published models instead, see
[Inference](../README.md#inference).

## Use QCEngine instead of a server

For a few calculations on one machine, run them directly and keep the results as
files. Give every dimer its own file name:

```python
from pathlib import Path

import qcelemental as qcel
import qcengine

from qcmlforge import qca_training as qt
from qcmlforge import qcschema, splits

folder = Path("results")
folder.mkdir(exist_ok=True)
for distance in [2.8, 3.0, 3.3, 3.7, 4.2]:
    dimer = qcel.models.Molecule.from_data(f"""
    0 1
    O 0.00 0.00 0.00
    H 0.76 0.00 0.59
    H -0.76 0.00 0.59
    --
    0 1
    O 0.00 0.00 {distance}
    H 0.76 0.00 {distance + 0.59}
    H -0.76 0.00 {distance + 0.59}
    """)
    job = {
        "molecule": dimer,
        "driver": "energy",
        "model": {"method": "sapt0", "basis": "jun-cc-pvdz"},
        "keywords": {"scf_type": "df", "freeze_core": True},
    }
    result = qcengine.compute(job, "psi4")
    (folder / f"water_{distance}.json").write_text(result.json())

ds = qcschema.load_folder(folder)
dimers = qt.sapt_dimers(ds, "sapt0/jun-cc-pvdz")
parts = splits.split(dimers, "entry", {"train": 0.6, "val": 0.2, "test": 0.2})
qt.write_dimers(**parts, root="data_qca/water")
```

Then train as in step 3 of `qca/sapt/main.py`, with `root = "data_qca/water"`.

## More

- [`qca/README.md`](qca/README.md): the specifications, using a real server and its
  workers, and known pitfalls.
- [`docs/growing-datasets.md`](../docs/growing-datasets.md): every way to split a
  dataset and add to it.

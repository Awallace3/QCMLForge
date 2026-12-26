# QCArchive examples

Each folder is one task. Its `main.py` does the whole task in order, without
command-line options: edit the settings at the top of `main()` and run it.

| Task | Script |
|---|---|
| Train an atomic multipole model on MBIS multipoles | `atom_model/main.py` |
| Train AP-Net2 on SAPT components | `sapt/main.py` |
| Finetune AP-Net2 on F-SAPT functional-group energies | `fsapt/main.py` |
| Prepare SAPT dimers for training with total energies | `cotrain/main.py` |
| Add data after training and continue | `add_data/main.py` |
| Choose how a dataset is split | `split/main.py` |
| Compute DFT energies, MBIS charges and gradients | `dft/main.py` |
| Compute counterpoise-corrected interaction energies | `interaction_energy/main.py` |
| Compute QM/MM interaction energies | `qmmm/main.py` |

Each takes about a minute, on a temporary local QCArchive server that is deleted
at the end (`split` needs no server). The molecules are few and the basis is
small, so they show the steps and say nothing about accuracy.

## Setup

```bash
conda env create -f examples/qca/environment.yml   # or, to update an older one:
# conda env update -f examples/qca/environment.yml
conda activate qcml-qca
pip install -e .                                   # from the repository root
python examples/qca/sapt/main.py
```

`sapt`, `fsapt` and `add_data` use published weights. They are read from a repository
checkout; elsewhere, set `QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1` to download them.

## Datasets

`qcmlforge.qca_datasets` has seven worked QCArchive examples, which the scripts
call. Each function runs the full dataset lifecycle against a QCFractal server: it
creates the dataset, adds the entries and a specification, submits, prints
`ds.status_table()`, and collects finished records into a pandas DataFrame.

The systems are small dimers, mostly from S22. What matters is the specifications, whose
keywords are copied from the group's production datasets.

| Example | Function | Systems | Specification |
|---|---|---|---|
| `dft` | `dft_singlepoint_example` | water dimer, benzene | PBE0 energy + MBIS charges, and gradient |
| `saptdft` | `saptdft_singlepoint_example` | water, ammonia dimers | SAPT(PBE0) with iterative GRAC; `-D4(I)`, CPKS, and cuEST with `upstream_psi4=False` |
| `mbis` | `mbis_monomer_example` | benzene and 8 dimer monomers | HF MBIS multipoles, for atomic-model training |
| `fsapt` | `fsapt_example` | ethanol with water, methylamine | F-SAPT0, with fragments in the entry attributes |
| `manybody` | `manybody_ie_example` | water, ammonia dimers | wB97M-V counterpoise interaction energy (qcmanybody) |
| `qmmm` | `qmmm_example` | water, benzene dimers + a TIP3P MM water | B3LYP QM/MM IE = E(cx) - E(lig) - E(prot) |
| `cdk2` | `cdk2_qmmm_example` | CDK2 protein-ligand systems from SPARCLE-QC | `qmmm_example` on real systems |

Every example takes `basis`. The default is the production basis, and
`basis="sto-3g"` gives a quick check.

`saptdft`, `qmmm` and `cdk2` take `upstream_psi4`, which defaults to `True`.
The specs then run on stock conda-forge psi4. `upstream_psi4=False`
gives the production specs:

- `saptdft` becomes SAPT(PBE0)-D4(I) with CPKS induction, einsums and cuEST.
- `qmmm` and `cdk2` build J/K on the GPU through cuEST.

Those specs need psi4 built with cuEST from the
[`saptdft_cuest`](https://github.com/Awallace3/psi4/tree/saptdft_cuest) branch
of Awallace3/psi4, served by a GPU compute manager. Stock psi4 rejects the
keywords. cuEST does not run on V100s.

## Test

This runs every dataset example on a temporary server. It finishes in about 50 s
on a 48-core workstation. It is skipped automatically when the server packages are
missing, so GitHub CI never runs it:

```bash
python -m pytest tests/test_qca_examples_snowflake.py -v
```

## Use an existing server

1. Export `QCF_URL`, `QCF_USERNAME`, and `QCF_PASSWORD`. Keep them out of code
   and git.
2. Call an example with `client = qd.get_client()` and
   `qd.dft_singlepoint_example(client, tag="my_tag")` to submit. Call it again
   later to collect.
3. Serve `my_tag` with a compute manager: fill in a copy of `manager.yml`,
   then run `qcfractal-compute-manager --config my_manager.yml`.

## Train on the records

`qcmlforge.qca_training` turns finished records into the files that the models
load with `ds_spec_type="qca"`:

| Records | Collect | Write | Train |
|---|---|---|---|
| MBIS multipoles | `mbis_monomers` | `write_monomers` | `AtomModel` |
| SAPT components | `sapt_dimers` | `write_dimers` | `APNet2_AM_Model` |
| F-SAPT fragment pairs | `fsapt_fragments` | `write_fsapt_fragments` | `APNet2_AM_Model(ds_type="fsapt_energies")` |
| SAPT components, for co-training | `sapt_dimers` | `write_cotrain_dimers` | your own loop over `MinimalDimerStore` ([docs](../../docs/cotrain-datasets.md)) |

Collecting F-SAPT needs psi4. The files hold only NumPy arrays, so you can also
collect in one environment and train in another.

For your own dataset:

```python
from qcmlforge import qca_datasets as qd, qca_training as qt, splits

ds = qd.get_client().get_dataset("singlepoint", "my SAPT dataset")
parts = splits.split(
    qt.sapt_dimers(ds, "my spec"), "system", {"train": 0.8, "val": 0.1, "test": 0.1}
)
qt.write_dimers(**parts, root="data_qca")
```

The models build their PyTorch dataset from these files when given
`ds_root="data_qca", ds_spec_type="qca"`. To use the dataset yourself:

```python
from torch.utils.data import DataLoader

from apnet_pt.AtomModels.ap2_atom_model import AtomModel
from apnet_pt.pt_datasets.ap2_fused_ds import (
    ap2_fused_collate_update,
    ap2_fused_module_dataset,
)

dataset = ap2_fused_module_dataset(
    root="data_qca", spec_type="qca", split="train",
    atom_model=AtomModel().model, skip_compile=True,
)
dataset[0].y  # [elst, exch, ind, disp] in kcal/mol
for batch in DataLoader(dataset, batch_size=16, collate_fn=ap2_fused_collate_update):
    batch.y  # (n_dimers, 4)
```

`train_models.py` reads the same files with `--spec_type_am qca` or
`--spec_type_ap qca`. Add `--ds_type fsapt_energies` to finetune
`APNet2-fused` on fragments.

- **One specification per call.** If a dataset spreads its records over several
  specifications, as `pdb13k SAPT(PBE0)-D4(I) dHF-ind` does, `pd.concat` the
  frames. Check that no entry appears twice.
- **Level of theory is up to you.** The label columns are always called
  `Elst_aug` and so on, whatever the basis.
- **Choose what the split keeps together.** `split_by_entry` lets conformers and
  scan points of one system land on both sides. `docs/growing-datasets.md` has
  stricter splits, shows how to use your own, and how to add data after training.
  `split/main.py` shows them on a small table, and `add_data/main.py` adds data
  after training.
- **Atomic models take monomers only.** `mbis_monomers` skips molecules with
  more than one fragment. The loaders skip molecules with elements they do not
  support.
- **F-SAPT fragments** list atoms from 1 over the whole dimer and must cover
  every atom. Cut through single bonds. Pass `fragments=` to repartition
  finished records without recomputing them.
- **F-SAPT training** runs on one process only.

## Subtleties

- **Activate the env.** `FractalSnowflake` finds PostgreSQL's `pg_ctl` on
  `PATH`. Calling the env's `python` by its path fails with "Postgresql tools
  cannot be found".
- **Snowflake workers get 1 core and 1 GiB each.** The test starts the
  snowflake with `compute_workers=0` and attaches its own `QCFComputeThread`
  with more cores per worker. Copy that pattern when you need speed.
- **Versions.** `client.server_info` lists the client and manager versions
  the server accepts. The group server runs 0.71 and accepts 0.50 to 1.00,
  so the repository's pinned `qcportal==0.59` connects. qcportal 0.71
  renamed `submit(tag=)` to `compute_tag` and warns on every call. The
  warning is harmless.
- **Specifications are keyed by name.** Re-adding a name with new keywords
  does not change existing records. That is why spec names include the basis
  and the `upstream_psi4` choice, and why each example submits and collects only
  its own spec names.
- **Entry names are keyed to molecules.** New molecules under old entry names
  need a new dataset.
- **Compute tags route records.** `compute_tags: ["*"]` claims everything.
  Give cuEST records a GPU-only tag.
- **Manybody records are server-side services.** The server expands each one
  into child singlepoints, so the server's env needs `qcmanybody`. Waits must
  cover children created after you submit.
- **Errors can look like retries.** Some servers reset errored records to
  `waiting`. Read `record.error["error_message"]` before changing anything,
  and use `ds.cancel_records(...)` to stop a bad spec.
- **QM/MM fields** ride in each entry's
  `additional_keywords["function_kwargs"]["external_potentials"]` as
  `[q, x, y, z]` rows in bohr. psi4's QCEngine runner passes them to
  `psi4.energy()`. Keep the frame fixed (`no_com`/`no_reorient`, or
  `fix_com`/`fix_orientation`) so the charges stay aligned with the atoms. Make
  ghosted roles by masking `real`, which keeps atom order and frame. Keep
  cuEST QM regions small: CDK2's 206-atom region needed a 466 GB GPU
  workspace, and its one-residue region runs in seconds.
- **STO-3G SAPT(DFT) dispersion is not reproducible.** Identical runs on psi4
  1.11 gave -0.10, -0.003 and +0.02 kcal/mol for the ammonia dimer. In
  aug-cc-pV(D+d)Z three runs agreed to 1e-6. Use STO-3G only to check that
  things run.
- **Cost surprises.** wB97M-V's VV10 term makes even an STO-3G benzene dimer
  take minutes per core, so the manybody example uses ammonia. psi4's DF and
  SAPT scratch goes to the manager's `scratch_directory`, so put it on a big
  disk.

## Production servers

A snowflake has no authentication and is deleted on exit. For a real server,
follow the QCArchive docs:
[setup](https://docs.qcarchive.molssi.org/admin_guide/setup.html),
[server CLI](https://docs.qcarchive.molssi.org/admin_guide/cli_admin.html),
[compute managers](https://docs.qcarchive.molssi.org/admin_guide/managers/index.html),
[snowflake](https://docs.qcarchive.molssi.org/overview/snowflake.html),
[datasets](https://docs.qcarchive.molssi.org/user_guide/datasets/index.html).
In outline:

```bash
qcfractal-server --config server/qcf_config.yaml init-config
qcfractal-server --config server/qcf_config.yaml init-db
qcfractal-server --config server/qcf_config.yaml user add submitter --role submit
qcfractal-server --config server/qcf_config.yaml user add worker --role compute
qcfractal-server --config server/qcf_config.yaml start
```

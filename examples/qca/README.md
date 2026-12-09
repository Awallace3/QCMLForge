# QCArchive dataset examples

`qcmlforge.qca_datasets` holds four worked QCArchive examples. Each function
runs the full dataset lifecycle against a QCFractal server: create the
dataset, add two entries and a specification, submit, print
`ds.status_table()`, and collect finished records into a pandas DataFrame.

| Example | Function | Record type | Needs |
|---|---|---|---|
| `dft` | `dft_singlepoint_example` | singlepoint: PBE0/aug-cc-pVDZ energy + MBIS charges, and gradient | stock psi4 |
| `manybody` | `manybody_ie_example` | manybody: wB97M-V/def2-TZVPD counterpoise interaction energy | stock psi4, qcmanybody |
| `saptdft` | `saptdft_singlepoint_example` | singlepoint: SAPT(PBE0)-D4(I) with cuEST | cuEST psi4 build, GPU |
| `qmmm` | `cdk2_qmmm_example` | singlepoint: CDK2 QM/MM IE = E(cx) - E(lig) - E(prot), B3LYP/aug-cc-pVDZ with cuEST | cuEST psi4 build, GPU, SPARCLE-QC `qca.json` systems |

This directory contains:

| File | Purpose |
|---|---|
| `environment.yml` | Server, compute manager, psi4, and qcmanybody in one conda env |
| `run_examples.py` | Runs examples against a throwaway local server or an existing one |
| `manager.yml` | Compute manager template for an existing server |

## Quick start: a throwaway local server

```bash
conda env create -f examples/qca/environment.yml
conda activate qcml-qca
pip install --no-deps -e .          # from the repository root
python examples/qca/run_examples.py --snowflake dft manybody
```

`--snowflake` starts a `FractalSnowflake`. That is a temporary QCFractal server
with its own PostgreSQL database and two compute workers in the same process.
The script runs each example once to submit, waits for the workers, then runs
it again to collect the results. The database is deleted when the script exits.

Each snowflake worker is fixed at 1 core and 1 GiB (QCFractal 0.71), so
`dft` and `manybody` together take about 40 minutes on the default 2 workers.
The final "Deactivation failed ... Connection refused" line is harmless. It
appears because the server stops before the snowflake's own manager can sign
off. For anything bigger,
use one of two setups:

- Create `FractalSnowflake(compute_workers=0)`, then point your own
  `qcfractal-compute-manager` (see `manager.yml`) at `snowflake.get_uri()`.
- Use a real server.

## Using an existing server

1. Get an account from the server admin. Submitting needs the `submit` role,
   and running compute managers needs the `compute` role.
2. Export the connection settings. `get_client()` reads them, and they never
   belong in code or git:

   ```bash
   export QCF_URL=http://127.0.0.1:7777 QCF_USERNAME=... QCF_PASSWORD=...
   ```

3. Submit. Running the same command again later collects whatever has
   finished:

   ```bash
   python examples/qca/run_examples.py dft manybody --tag my_tag
   ```

4. Start a compute manager that serves `my_tag`. Copy `manager.yml`, fill in
   the server block, paths, and resources, then run
   `qcfractal-compute-manager --config my_manager.yml`.

## Subtleties

**Software and versions**

- QCFractal ships three packages: the server (`qcfractal`), the client
  (`qcportal`), and the compute manager (`qcfractalcompute`). The server
  accepts a range of client and manager versions, listed in
  `client.server_info` under `client_version_lower_limit` /
  `client_version_upper_limit` and `manager_version_*`. The group server runs
  0.71 and accepts clients and managers from 0.50 up to 1.00, so the
  `qcportal==0.59` pinned in the repository's `environment.yml` can still
  connect. This env solves to 0.71.
- The examples call `ds.submit(tag=...)` because the repository pins
  qcportal 0.59, where the argument is called `tag`. qcportal 0.71 renamed it
  to `compute_tag`. It still accepts `tag` but warns "'tag' is deprecated" on
  every call. The warning does no harm.
- `--no-deps` matters. `qca_datasets` needs only qcportal, qcelemental, and
  pandas, while a plain `pip install -e .` would also pull in PyTorch.
- `FractalSnowflake` finds `pg_ctl` and the other PostgreSQL tools on `PATH`.
  Activate the env. Calling `.../envs/qcml-qca/bin/python` directly fails with
  "Postgresql tools cannot be found".
- A manager claims a task only if the program it needs (`psi4`) can be
  imported in the manager's environment. With `use_manager_environment:
  true`, that is the env the manager runs from.
- Manybody records are server-side services. The server itself expands each
  one into child singlepoint records, so the server's env needs `qcmanybody`
  as well as the worker's. After submitting, the child records appear
  gradually, so wait for the whole queue to drain instead of a fixed list of
  record ids.
- `sapt(dft)-d4(i)`, the `SAPT_DFT_*` keywords in the `saptdft` spec, and
  `USE_CUEST` exist only in the group's development psi4 builds. Stock psi4
  rejects them, and those records end in errors. To try SAPT(DFT) on stock
  psi4, copy the function and use `method="sapt(dft)"` without those keywords.
  cuEST needs an NVIDIA GPU newer than V100.

**Datasets, specifications, and records**

- Every function is safe to re-run. `add_dataset(..., existing_ok=True)`
  returns the existing dataset, and entries, specifications, and records with
  the same names are reused rather than duplicated. That is why the same call
  both submits and collects.
- A specification is identified by its name. Re-adding a name with different
  keywords does not change the records that already exist. To change a
  setting, add a new specification name. For example, the QM/MM example moved
  to `b3lyp/aug-cc-pvdz/qmmm/cuest`. Submit and collect only that name, so
  records from older specifications on the same dataset never mix into the
  table.
- An entry name identifies its molecule. To change the molecules behind the
  same entry names, use a new dataset. The CDK2 example did this when its QM
  region shrank to one residue.
- Compute tags route records to managers. A manager with
  `compute_tags: ["*"]` claims everything. Use distinct tags such as
  `my_cpu` and `my_gpu` so that cuEST records go only to GPU managers.
- When a record fails, read `record.error["error_message"]` before changing
  anything. Some servers automatically reset errored records to `waiting`, so a
  record that keeps failing shows up as repeated failures in the manager log,
  not as a stable error. Use `ds.cancel_records(...)` to stop a bad
  specification from being retried.

**Compute resources**

- `memory_per_worker` (GiB) becomes psi4's memory, and `scratch_directory`
  is where density fitting and SAPT write files. Put scratch on a large, fast
  disk. A 4,000-basis-function DF SCF that does not fit in memory writes about
  0.5 TB.
- The QM/MM example passes the MM point charges through each entry's
  `additional_keywords["function_kwargs"]["external_potentials"]`, as rows of
  [q, x, y, z] in bohr. psi4's QCEngine harness forwards `function_kwargs` to
  `psi4.energy()`. The field goes on `cx` and `prot` but not on `lig`.
- Keep the QM region small for cuEST. With a 206-atom QM region (3,994 basis
  functions), cuEST asked for a 466 GB GPU workspace, which fails even on a
  141 GB H200. The one-residue regions (about 1,100 basis functions) ran in
  seconds per record.

## Running a production server

A snowflake is for testing only: it has no authentication, it is not
persistent, and it runs on a single machine. For a long-lived server, follow
the QCArchive documentation (formerly molssi.github.io/QCFractal):

- Server installation and setup:
  <https://docs.qcarchive.molssi.org/admin_guide/setup.html>
- Server CLI (`init-config`, `init-db`, `start`, `user add`, `backup`):
  <https://docs.qcarchive.molssi.org/admin_guide/cli_admin.html>
- Compute managers: <https://docs.qcarchive.molssi.org/admin_guide/managers/index.html>
- Snowflake: <https://docs.qcarchive.molssi.org/overview/snowflake.html>
- Datasets user guide: <https://docs.qcarchive.molssi.org/user_guide/datasets/index.html>

In outline:

```bash
qcfractal-server --config server/qcf_config.yaml init-config
qcfractal-server --config server/qcf_config.yaml init-db
qcfractal-server --config server/qcf_config.yaml user add submitter --role submit
qcfractal-server --config server/qcf_config.yaml user add worker --role compute
qcfractal-server --config server/qcf_config.yaml start
```

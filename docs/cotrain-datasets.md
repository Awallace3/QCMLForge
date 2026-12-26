# Joint total-energy and SAPT datasets

`apnet_pt.pt_datasets.cotrain` reads two existing NumPy stores without
converting them to a model-specific graph cache. Each step gets one
total-energy (TE) batch and zero or more SAPT batches. The streams need
not be the same size or describe the same molecules.

```python
import json
from pathlib import Path

import numpy as np

from apnet_pt.pt_datasets.cotrain import (
    CompactTEStore,
    MinimalDimerStore,
    plan_joint_epoch,
    shard_size_paired,
)

te_root, sapt_root = Path("te"), Path("sapt")
eps = json.loads((te_root / "reference.json").read_text())["eps"]
groups = sorted(eps)  # reuse exactly this order for validation
te = CompactTEStore(te_root, "train", eps, groups, verify=True)
sapt = MinimalDimerStore(sapt_root, "train")


def batches(store, seed, epoch, rank=0, world_size=1):
    rng = np.random.default_rng([seed, epoch])
    chunks = store.pack_ids(
        np.arange(len(store)), bucketed=True, rng=rng, shuffle_batches=False
    )
    return shard_size_paired(chunks, world_size, rank, rng)


te_batches = batches(te, seed=42, epoch=0)
sapt_batches = batches(sapt, seed=77042, epoch=0)
for te_ids, sapt_ids in plan_joint_epoch(te_batches, sapt_batches):
    structures = te.batch_continuous_cpu(te_ids)
    for ids in sapt_ids:
        graph, is_b, q_a, components, monomers = sapt.batch_continuous_cpu(ids)
        # Only graph is a model input. Keep fragment information for the loss.
```

The packing limits `max_atoms`, `max_pairs` and `max_structures` or
`max_dimers` apply to each batch. Pairs count **all** within-structure
`i < j`, not just neighbors. An oversized record forms a singleton; explicitly
filter it before packing if the limits are hard memory constraints.

For distributed training pass the same seed, epoch and world size on all
ranks; only `rank` differs. The sharder permutes adjacent groups of
size-sorted batches, repeating tail batches if needed for equal step counts.
After step `k` (counting from 1), each rank has consumed
`k * len(sapt_batches) // len(te_batches)` SAPT batches. Rebuild both lists
with the same settings and use `start_idx=k` to resume. Do not slice or
reshuffle the input lists before resuming.

## Both datasets from QCArchive

`qcmlforge.qca_training` writes each side from finished records. The two datasets
need no molecule in common, and each is split on its own:

```python
from qcmlforge import qca_datasets as qd, qca_training as qt, splits

client = qd.get_client()
ds = client.get_dataset("singlepoint", "my gradients")  # driver="gradient"
parts = splits.split(qt.total_energies(ds, "my DFT spec"), "system")
qt.write_cotrain_energies(**parts, root="te")  # te/{train,val,test}, te/reference.json

ds = client.get_dataset("singlepoint", "my SAPT dataset")
parts = splits.split(qt.sapt_dimers(ds, "my SAPT spec"), "system")
qt.write_cotrain_dimers(**parts, root="sapt")  # sapt/{train,val,test}
```

`examples/qca/cotrain/main.py` computes both with psi4 and trains a small network on
them. No model in `apnet_pt` reads these batches yet, so use the network and the two
loss functions there as a template for yours.

- **Reference energies** are fitted to the train split, one set per specification.
  The formulas must tell the elements apart: with n elements, at least n independent
  formulas. Otherwise the fit is arbitrary and `fit_reference` warns.
- **When you add data and continue training**, pass the old ones:
  `eps=json.loads(Path("te/reference.json").read_text())["eps"]`. A new fit would
  shift the energies that the model has learned.
- **If the datasets do share dimers**, keep a SAPT test dimer out of the TE train split,
  for example by dropping it with `splits.drop_groups(energies, sapt_test, "entry")` when
  both use the same entry names.

### Extend OMol25 with psi4

psi4 gradients can be added to a TE set from OMol25, which was computed with ORCA at
ωB97M-V/def2-TZVPD. Use `method="wb97m-v"`, `basis="def2-tzvpd"` and
`keywords={"scf_type": "df", "dft_radial_points": 99, "dft_spherical_points": 590}`.
For six OMol25 molecules of 3 or 4 atoms (H, N, O, F, Na, P, S, Cl; charges -1, 0 and +1),
recomputed at the stored geometries:

| | psi4 - OMol25 |
|---|---|
| Forces, mean absolute difference | 0.001-0.002 eV/Å |
| Forces, largest difference | 0.005 eV/Å |
| Total energy | +2 to +7 meV per molecule |

Larger molecules and heavier elements were not compared. To train on both, pass the
OMol25 reference energies as `eps`, under the psi4 specification's name.

## Split format

Each `<root>/<split>/manifest.json` has `format`, `split`, `records` and
`files`. A `files` key `z` describes `z.npy` with `bytes` and `sha256`;
likewise for each column below. The readers open arrays read-only, without
pickle. `verify=True` checks the size and SHA-256 of each consumed file
(default on for dimers, off for TE). Pass `expect_manifest_sha256` to pin
the manifest itself. `limit` selects a prefix **after** integrity checks.

For `N` records and `A` atoms both formats use `z` (A atomic numbers),
`R` (A × 3, Å) and `atom_offsets` (N + 1 integer offsets from 0 to A).

| Format | Additional columns |
| --- | --- |
| `ff4-compact-te-v1` | `forces` (A × 3, eV/Å), `dipole` (N × 3, e Å), and N values each of `natoms`, `charge`, `multiplicity`, `energy` (eV), `group_idx`, `subset_idx`, `has_dipole` (boolean) |
| `mastiff-classical-store-v1` | `natoms` and `charges` (N × 2, A then B), `targets` (N × 4, electrostatics, exchange, induction, dispersion in kcal/mol) |

The TE manifest also lists `groups` and `subsets`. `ref_eps` maps group
names to per-element reference energies in eV, indexed by atomic number
(integer or JSON string). Missing entries contribute zero. Use
`energy - energy_ref` for residual training. NaN labels are retained; select
valid energies and force vectors with `has_energy` and `has_forces` before
computing losses. Charged structures have `has_dipole=False`.

Both collators produce CPU tensors with float64 geometry, int64 indices,
all unordered pairs (`ai`, `aj`, `pair_dimer`), and directed `edges` for
distances strictly below `r_cut` (default 4.5 Å). `pair_near_idx` indexes
the unordered pairs. The graph contains only the **total** charge of each
structure. SAPT atoms must be contiguous, fragment A followed by B. The
external `is_b` mask, A charges and optional monomer layout
(`include_mon_layout=False` to omit) describe that partition without
changing the input graph.

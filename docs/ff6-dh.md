# FF6-DH SP ATM J2

One [QCMLForge](https://github.com/awallace3/qcmlforge) checkpoint supports
two different interaction-energy protocols. **Direct** gives four SAPT-like
components. **Three-pass** gives one interaction energy by subtracting
isolated-fragment energies at the same geometry. They need not agree.

## Inference

Use a QCMLForge build containing `apnet_pt.ff6_dh`. Set
`QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1` to allow noninteractive downloads
from [ff6-dh](https://huggingface.co/awallace3/qcmlforge/tree/main/ff6-dh).
Alternatively pass the directory containing both files to `from_pretrained`.

```python
import torch
from apnet_pt.ff6_dh import FF6DH, pack

model = FF6DH.from_pretrained()
batch = pack(
    [8, 1, 1, 8, 1, 1],
    [[0, 0, 0], [.96, 0, 0], [-.24, .93, 0],
     [2.9, .1, .2], [3.1, 1, .4], [3.6, -.4, .1]],
    counts=[[3, 3]], charges=[[0, 0]],
)
energy, forces = model.energy_forces(batch)  # absolute eV, eV/Å
with torch.no_grad():
    components = model.direct(batch)         # (B, 4) kcal/mol
    direct_ie = components.sum(-1)
    subtraction_ie = model.three_pass(batch) # (B,) kcal/mol
```

Concatenate atoms in A₀, B₀, A₁, B₁, … order. Use Å, integer formal
charges and positive atom counts. For total energy alone, use one count
and charge per structure, e.g. `counts=[6], charges=[0]`. Repack when
coordinates change: neighbor lists are built at packing time. To use a
GPU, move the model and positions tensor to the same device before packing.
Forces need autograd, not `torch.inference_mode()`.

`model(batch)` returns the training residual in eV. `model(batch, absolute=True)`
adds fitted per-element energies from `reference.json`, as does
`energy_forces` by default. The offsets cancel in three-pass scoring and
do not affect forces. Use `group=` in `pack` for one group or a list per batch:

* `omol25|wb97m-v/def2-tzvpd` (default): H through Xe except Ne.
* `opoly26|wb97m-v/def2-tzvpd`: H, Li, B, C, N, O, F, Na, Mg, Al, P, S, Cl,
  K, Ca, Fe, Ni, Cu, Zn, Br, Sr, I.

Missing absolute references raise an error; do not substitute another
group's baseline. Groups also select learned total-energy corrections.

## Precision for weak interactions

The default keeps the mixed precision used in training, mostly float32. For
distant dimers, or sums over many pairs such as crystal lattice energies, load
the same weights in float64:

```python
model = FF6DH.from_pretrained(dtype=torch.float64)
```

This covers the trunk, both heads, physics, kernel tables and reductions.
`model.double()` is equivalent. Reload the model to return to the default,
since `model.float()` also casts the parameters and references that are
normally float64. Pass `pack` float64 coordinates, because it cannot recover
digits already lost in float32.

Three-pass scoring benefits most because it subtracts total energies. Over
15,558 dimers in the 23 X23 crystals, the default shifts the three-pass
lattice sums from the original float64 implementation by 0.41 kJ/mol on
average and by up to 4.08 kJ/mol (hexamine). With float64 the largest shift is
1.2 × 10⁻⁶ kJ/mol. Direct sums shift by at most 0.0006 kJ/mol by default.
Float64 took roughly 2.5 times the CPU time of the default here.

![Shift of each X23 crystal sum from archived float64 values, for default and float64 inference](ff6-dh-precision.png)

These shifts measure numerical reproducibility. Float64 does not remove model
errors or guarantee that interactions vanish at dissociation.

## Comparison with the paper gallery

The figure compares CPU inference with the archived V100 predictions for
the full E49 checkpoint on the gallery's seven interaction-energy benchmarks.
Direct totals sum the four components (`I,SA`). Three-pass totals use
the OMol25 energy group (`S,T`). Each column uses the same dimers and
reference energies as its gallery counterpart.

![Interaction-energy MAEs and per-dimer differences for both FF6-DH protocols](ff6-dh-gallery.png)

## Fixed-site three-body diagnostic

`fixed_site_3b` applies the direct SAPT projection to explicit trimers. It
returns `induction`, `dispersion` and their sum, `total`, each `(B,)` in
kcal/mol. Fragments can differ in size, charge and order.

```python
from apnet_pt.ff6_dh.trimer import fixed_site_3b

# Concatenate A0, B0, C0, A1, B1, C1, ... Counts and charges are (B, 3).
with torch.no_grad():
    three_body = fixed_site_3b(model, z, positions, counts, charges)
three_body.induction, three_body.dispersion, three_body.total
```

* **Induction** predicts sites once on ABC, then combines the polarization
  energies of its subsets with those sites frozen:
  U(ABC) − U(AB) − U(AC) − U(BC) + U(A) + U(B) + U(C).
* **Dispersion** is the change in the A–B, A–C and B–C pair energies,
  including the learned residual, between ABC and each isolated dimer.
  It measures how the third fragment changes the predicted sites.

This is a diagnostic, not a trained trimer target. The total-energy
projection gives a **different** three-body quantity, from seven separate
`model(batch)` energies: ABC − AB − AC − BC + A + B + C. That total already
includes the native ATM term. `fixed_site_3b` never evaluates ATM. Do not add
the two results, and do not add native ATM to either.

![Default-precision fixed-site 3B against archived float64 predictions, and the distance dependence of a water trimer](ff6-dh-trimer.png)

The figure compares E49 on CPU with archived float64 predictions for 59,887
trimers from acetic acid, formamide and imidazole crystals. At the default
mixed precision the summed 3B energy has an MAE of 1.0 × 10⁻⁷ kcal/mol and a
maximum error of 1.1 × 10⁻⁵ kcal/mol. These are implementation differences,
not accuracy against quantum chemistry. Rounding does not shrink with distance
as fast as the energy does, and it accumulates in long sums: the formamide
crystal total shifts by 0.0029 kJ/mol over 48,064 trimers. For such sums, load
the model with [`dtype=torch.float64`](#precision-for-weak-interactions). It
matches the archive to within 10⁻¹³ kcal/mol on 2,935 of these trimers. The
"float64 override" in the figure is an earlier experiment that left some
constants in float32, so its errors are larger.

Removing one fragment sends the induction to zero, but can leave a small
constant dispersion residual because charge equilibration spans the whole
trimer: −7.8 × 10⁻⁵ kcal/mol for the water trimer shown. Float64 gives the
same plateau. It vanishes when all three fragments separate.

## Co-training

The Double-Helix trunk updates atom and bond features within 4.5 Å.
Both routes use topology screening, global charge equilibration, variational
polarization and a shared local pair correction. Direct scoring uses six
SAPT-specific projection rows, cross-fragment pairs and a polarization
difference with dimer properties held fixed. Its hybrid targets are
SAPT(PBE0) electrostatics and exchange, SAPT0 induction and D4 dispersion,
in that order. It is not an ab initio SAPT calculation. Three-pass uses
the total-energy rows for AB, A and B, including site-damped three-body
ATM dispersion (β = 1.2 bohr⁻¹ carbon reference, 10 Å cutoff), nuclear
repulsion and the group-specific energy head.

For a joint update, use `model.train()` and an optimizer over **all**
`model.parameters()`. For example, with residual energy labels in eV,
force labels in eV/Å and dimer labels in kcal/mol:

```python
def joint_loss(model, structures, dimers, y_e, y_f, y_sapt, y_ie):
    e, f = model.energy_forces(structures, absolute=False, create_graph=True)
    return ((e - y_e).square().mean() + (f - y_f).square().mean()
            + (model.direct(dimers) - y_sapt).abs().mean()
            + (model.three_pass(dimers) - y_ie).abs().mean())
```

This is illustrative, not the original training schedule. Choose loss
weights for your labels. `create_graph=True` includes the polarization
response needed to backpropagate force errors. Save `model.state_dict()`
and restore it strictly into `FF6DH()`; this includes both heads and the
reference. Bare construction starts with separate rows and no fitted reference.

## Scope and limitations

* Isolated, closed-shell singlets only, including each fragment. Electron
  parity is checked but cannot establish a singlet ground state.
* The dimer conserves total charge, **not** individual fragment charges.
  Opposite-sign ion pairs can have reversed predicted fragment charge
  signs and large interaction errors. Treat ionic and dissociation scans
  with particular caution.
* Ne is missing. Coverage is sparse for some elements through Xe;
  a reference entry does not establish predictive accuracy.
* Dense polarization and ATM scale cubically with padded system size.
  Batch similar sizes. The first call builds kernel tables, cached under
  `~/.cache/apnet_pt/kernels` (`APNET_KERNEL_CACHE` overrides; `0` disables
  disk caching). No guarantee of long-term MD stability.

## Release and attribution

`ff6-dh-sp-atm-j2-full-v1`, validation-selected epoch 49, seed 42,
step 537234. The model-only file contains the total-energy state, ordered
groups and active theory split (`A, B, D, C, eta_B, eta`); the architecture
is fixed in the package. SHA-256:

* `sp-atm-j2-e49.pt`: `ffe480e620aa80827ceff3fd04114da3657f025a0d5c44937add57f10a6f4e6f`
* `reference.json`: `a61520726e901720bfadc06185c2996fcf229a9f71de82b02f4c67fee56bf74c`

Training used subsets and derived targets from [OMol25](https://doi.org/10.48550/arXiv.2505.08762)
and [OPoly26](https://doi.org/10.48550/arXiv.2512.23117) (Levine et al.,
[dataset release](https://huggingface.co/facebook/OMol25)) and
[Splinter](https://doi.org/10.6084/m9.figshare.22196992.v1) (Spronk et al.).
Source datasets: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This release contains learned parameters and fitted energy offsets, not
source records or third-party model checkpoints.

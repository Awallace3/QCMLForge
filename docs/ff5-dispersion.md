# Optional atomic dispersion in FF5

FF5 defaults to its original pair dispersion. To test an additional
triple-dipole term on an existing checkpoint:

```python
from apnet_pt.total_energy import AtomicATM, FF5FullEnergy

model = FF5FullEnergy(groups=groups, **options)
model.load_state_dict(state_dict, strict=True)
model.te.many_body = AtomicATM(beta=1.5, cutoff=10.0)
model.to(device)
out = model(batch, exact_2nd_order=False)
```

Attach the module **before** creating the optimizer or wrapping the
total-energy model in `compile_ff4`. To load a checkpoint containing the
correction construct `FF5FullEnergy(..., many_body=AtomicATM())` first.
The total energy and `energy_physics` include `energy_mbd` (eV); this is
also included in the dispersion column of `components_kcal`. Do not add
it twice. `forward_physics` still exposes the underlying pair channels
and `forward_sapt` is unchanged.

`FF5FullEnergy(many_body=SiteATM(AtomicATM(beta=1.2, cutoff=10.0)))`
uses a per-edge exponent: the reference beta times the free-carbon pair
radius divided by the current pair radius. Both radii use the model's
current Becke–Johnson parameters; the site radius also depends on its
polarizabilities. They are recomputed on each forward, with gradients
through energies and forces. Use the same wrapper with `SparseATM` for
CPU inference. Construct the same wrapper before restoring these checkpoints;
the scalar exponent and cutoff are part of the kernel state.

Use continuous, nonperiodic batches with one undirected pair per `i < j`
in each structure. The 4.5 Å message-passing edge list is **not** the
dispersion list. The correction is independent of molecule labels. It can
change intramolecular conformer gaps and molecular dimer interactions.
For a three-molecule nonadditive energy, subtract subsystem energies.

## Models and units

The low-level modules take positions in bohr, positive `alpha_iso` and
dispersion `eta` in atomic units, and the FF5 layout. They return hartree
per structure. The switch ends at `cutoff` in angstrom, with a quintic
transition over the last 2 Å. `beta` is a **common** Tang–Toennies order-six
exponent in inverse bohr. These are experimental defaults, not calibrated
dispersion parameters or a reproduction of a specific D4 parameterization.

* `AtomicATM` uses the single-oscillator frequency `w = 4 eta / 3` implied
  by the FF5 pair combination rule. For each off-diagonal block define
  `Gij = sqrt(alpha_i w_i alpha_j w_j) / (w_i+w_j) * Tij` with `Tij` the
  damped dipole tensor `(I-3 uuᵀ)/r³` and `u` the unit displacement. Then
  `tr(diag(w) G³)/4` gives the exact unordered triple sum: each triangle
  has two orientations per center and the Cartesian trace gives three
  times the ATM angular factor. Compute one batched matrix product and
  contract with `G`, without building a triangle list. Work is cubic in
  the padded atom count; storage is quadratic. Bucket similar sizes.

  For `AtomicATM` and `SiteATM(AtomicATM(...))`, `compile_ff4` compiles
  the total-energy contribution separately, with dynamic atom, pair and
  padding dimensions. The `forward_te_and_forces` block reuses `G²`:
  writing `W` for the diagonal matrix repeating each site's frequency
  three times, the gradient with respect to symmetric `G` is
  `(W G² + G² W + G W G)/4`. Only `G W G` requires another matrix
  multiplication. The explicit frequency derivative and the pullback
  through `G` both remain differentiable when training against forces.
  Custom modules and subclasses retain their own forward and autograd
  paths. The optimization does not turn the GPU calculation into a
  sparse method or change its asymptotic scaling.
* `SparseATM` computes the same finite-cutoff expression on Linux CPUs.
  Replace `AtomicATM()` with `SparseATM()` after loading the checkpoint.
  Construction uses PyTorch's extension cache and requires Ninja, a C++20
  compiler and OpenMP; ordinary FF5 and `AtomicATM` never trigger a build.
  The eager kernel scans input pairs, rejects out-of-range edges, then
  intersects forward neighbors to visit each closed triangle once. A full
  input list still costs quadratic time to scan. Supplying unique int64
  pairs that cover the cutoff reduces this to linear in the number of
  supplied pairs plus the cost of checking two-edge paths. No periodic
  images or persistent neighbor list are managed by this module.

  Energy and the optional first derivatives use double accumulation, then
  return to the input dtype. The reverse pass weights each site's stored
  coordinate, polarizability and frequency derivatives by its structure's
  cotangent. For `create_graph=True` the pullback uses the differentiable
  dense reference instead. Compiled forwards, non-CPU tensors and
  `cutoff=None` also use the dense implementation. For GPU-only use,
  instantiate `AtomicATM` directly.
* `AngularDispersion` forms four radial channels times angular orders
  0–2. At each center it subtracts repeated-neighbor self products.
  The work is linear in the number of supplied pairs, still quadratic
  for a complete FF5 list. **Its 12 readout weights start at zero** and
  must be fit. `features` exposes a per-structure design matrix.
* `oscillator_energy(xyz, alpha, eta)` is a double-precision offline
  reference for one structure. It subtracts the exact shift of each
  two-site restriction from the coupled zero-point shift, not the sum
  of molecular dimer energies. It rejects unstable spectra. Compare it
  with ATM; do not add both full corrections.

All variants leave FF5's learned baseline in place. Neither pair subtraction
nor damping guarantees the baseline has not absorbed the same physics.
Revalidate the corrected energies and forces before using them for dynamics.

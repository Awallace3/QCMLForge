# Periodic three-body dispersion in OpenMM

`PeriodicATM` replaces **only** the finite ATM term. Leave pair dispersion,
electrostatics and polarization to the base force field. In particular, neither
charge PME nor LJPME computes ATM. Do not add this force to a base that already
includes ATM. Use the exponent and cutoff of the intended Hamiltonian.

```python
from apnet_pt.total_energy import AtomicATM, OpenMMATM, PeriodicATM, SiteATM

# te: the FF5 total-energy module. z: atomic numbers in OpenMM particle order.
# periodic_sites must evaluate the periodic site model with current positions
# and cell; the isolated-cluster FF5 forward is not a periodic site model.
def sites(xyz_bohr, cell_bohr):
    at = periodic_sites(xyz_bohr, cell_bohr)
    alpha, eta = at["alpha_iso"], at["eta"]  # dispersion eta, not hardness
    dg = te.dispersion_globals()
    return alpha, eta, dict(
        z=z, r42=te.r42.to(alpha), alpha_free=te.alpha_free.to(alpha),
        a1=dg["a1"].to(alpha), a2=dg["a2"].to(alpha),
    )

term = PeriodicATM(SiteATM(AtomicATM(beta=1.2, cutoff=10)), skin=1)
adapter = OpenMMATM(term, sites)
system.addForce(adapter.as_force(force_group=4))  # before creating Context
```

`sites` is a required application callback, **not** a trained periodic FF5
implementation supplied by this adapter. Keep its outputs on the same device
and attached to the coordinates. If site parameters are deliberately fixed,
return the saved tensors instead. For a constant exponent use `AtomicATM`
directly and return `{}` in place of the site dict. Use one instance per
trajectory. The adapter uses OpenMM 8.5+ `PythonForce` and converts nm to bohr
and hartree to kJ/mol; it is not a native GPU plugin. For a shared PyTorch
front end, call `term(xyz_bohr, cell_bohr, alpha, eta, **site)` inside the
total energy instead. It returns hartree **per cell**. Use row cell vectors.

## Choose the solver

* `PeriodicATM(..., method="sparse")`: eager CPU inference, first derivatives,
  local C++ build with Ninja/OpenMP. The edge switch spans the last 2 Å.
  The neighbor skin is in Å and only caches topology. The kernel keeps a
  half-list ordered by `(basis index, lattice image)` and streams triangles
  without storing a triplet tensor. For a path `i → j → k` it accepts only
  the `i → k` copy with `s_ik = s_ij + s_jk`. Three separately wrapped short
  distances can form a winding loop rather than a triangle. Conversely, a
  triangle may contain multiple images of the same basis atom.
* `PeriodicATM(..., method="fft")`: dense, differentiable small-cell check
  of the **same switched** energy. Transform the image-resolved dipole
  blocks and average `tr(W G(q)^3)/4`. Each closed path survives the average;
  a nonzero winding vanishes. Along reciprocal direction `i`, use more grid
  points than `3 R_cut ||cell⁻¹[:,i]||`, the largest possible winding.
* `BlochATM(SiteATM(AtomicATM(1.2, cutoff=None)), ...)`: a **different**,
  unswitched long-range reference for small cells. Use `mesh=None` for
  direct Ewald or e.g. `mesh=32` for order-eight smooth particle mesh
  interpolation. The mesh represents each site's integer-harmonic phase,
  with an exact Bloch twist. This retains a dense matrix per wave vector;
  it is not an O(N log N) many-body solver. Converge `real_shell`,
  `reciprocal_shell`, Ewald `split` (bohr⁻¹), `mesh`, and the even `bz`
  midpoint grid for each cell. Do not infer convergence from PME agreement
  at one `bz`. Compare to longer explicit image cutoffs.

The Ewald reference subtracts the long-range dipole tensor of `erf(a r)/r`
from the TT6-damped real-space tensor, restores it in reciprocal space at
`2π(h+q) cell⁻ᵀ`, and removes the on-site `4a³/(3√π)` identity. Sum these
**before** cubing; adding independent real and reciprocal ATM energies loses
mixed triangles. Estimate the omitted contribution by **subtracting** the
switched energy from the converged full value on the same sites. Adding the
full value on top of the switched term double-counts its near field.

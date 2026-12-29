# FF7: spin-aware double helix

`apnet_pt.total_energy.FF7` is an experimental, from-scratch potential.
Use the continuous FF4 batch layout with explicit `num_unpaired_electrons`
equal to **multiplicity minus one**, not the multiplicity or a parity flag.
Each unit has one charge and spin constraint. The training target for spin
is a signed atomic **population difference**, not a vector in real space.
Electronic spin is unrelated to spherical-harmonic degree.

```python
import torch
from apnet_pt.total_energy import FF7, continuous_dimer_batch

model = FF7(["example"], variant="C", extension="F", kernel_mode="exact")
batch, is_b, _ = continuous_dimer_batch(
    torch.tensor([8, 8]), torch.tensor([[0., 0., 0.], [0., 0., 1.21]]),
    torch.tensor([[1, 1]]), torch.zeros(1, 2), r_cut=4.5,
)
batch["num_unpaired_electrons"] = torch.tensor([2])  # triplet O2
batch["group_idx"] = torch.tensor([0])
batch["R"].requires_grad_()
out = model(batch)
force = -torch.autograd.grad(out["energy"].sum(), batch["R"], create_graph=True)[0]
```

The example uses arbitrary initial weights. Total energy is in eV relative
to the caller's reference, coordinates in Å, forces in eV/Å. No independent
force head. Use eager autograd, not `compile_ff4`: the specialized block
pullback does not carry the electronic-state dependencies.

### Variants

All variants have three coupled scalar/bond and angular updates at 4.5 Å.
They retain the continuous electrostatics, equilibration, polarization,
short-range component corrections and site ATM of the Wave I energy model.
The 4.5 Å radius is not a truncation of the physical electrostatics.

* **A** adds a normalized learned affine function of Q and M−1 to every
  atom at initialization. It does not predict atomic spins.
* **B** predicts a prior and independent positive susceptibilities for
  atomic charge and spin after the second update. The projected values and
  squared spin feed the third update. **C** uses identical equations; the
  trainer adds a masked signed atomic spin loss. No population label is
  passed to the forward method.
* **D** adds to C a bounded on-site coefficient times spin squared and
  a smooth local pair coefficient times the spin product. `energy_spin`
  is included in total energy but not in SAPT exchange.
* **E** adds a learned local cross-susceptibility to C, bounded to 80% of
  the geometric mean of the two diagonal entries. This preserves positive
  definiteness. It does not change the final electrostatic solver.

Writing \(p_i\) for the predicted prior, \(W_i\) for the 2×2 susceptibility,
and \(t=(Q,M-1)\), the solution within each unit is

\[
 u_i=p_i+W_i\left(\sum_j W_j\right)^{-1}\left(t-\sum_j p_j\right).
\]

`latent_charge` and `spin` are the columns of \(u\); `q` is the **physical**
charge. Singlets can have opposite signed local spins. Total conservation
does **not** imply fragment conservation: two distant fragments assigned a
single total can still exchange charge or spin via this constraint. A
spin multiplicity alone does not specify a broken-symmetry electronic state.

### Optional extensions

Select one `extension` or omit for the local control. F adds a four-head
scalar attention pass after layer two with a quintic switch over 9–11 Å.
G instead learns each head's outer radius between 10 and 12 Å, starting at
11 Å. H adds a zero-initialized bias to F from the charge product, spin
product and sum of squared spins (uniform shares for A). These passes reuse
the all-pairs graph, so their current implementation costs quadratic work.
I adds local radial sums and squared vector moments at initialization. J
adds a zero-initialized local attention bias from projections of angular
fields onto the bond. I and J do not include F.

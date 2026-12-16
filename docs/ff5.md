# FF5: Spin-S attention with Wave I readouts

`FF5FullEnergy` is a from-scratch force field. It uses three 32-channel
degree-two [spin Gaunt](ff4-spin.md) layers with four scalar query/key
heads at 4.5 Å. It keeps Wave I's G2 topology, bond-flow QEq, signed
hardness, screened electrostatics, NLH, exchange, polarization, charge
transfer, dispersion and total-energy readouts. `FF4WaveI` is the matched
from-scratch SO3krates control. Neither constructor loads weights.

```python
import torch
from apnet_pt.total_energy import FF5FullEnergy, energy_and_forces

torch.manual_seed(42)
model = FF5FullEnergy(groups=["omol25|wb97m-v/def2-tzvpd"], head_seed=43)
te = energy_and_forces(model, te_batch, create_graph=True)
physics, sapt = model.forward_sapt(dimer_batch, atom_is_b, mon_layout=layout)
```

Use `r_cut=4.5` in the continuous batch builders. Positions are in Å,
total energies in eV, forces in eV/Å and `sapt["pred"]` in kcal/mol.
For a shared-readout baseline without the split, the same bare trunk is
available via `FF4FullEnergy.from_scratch("spin2_attn", ...)`.

## Training and checkpoint contract

1. Train the shared projection in the SAPT-only stage (Wave I: six epochs).
   Start a fresh joint AdamW optimizer over **all** model parameters,
   including `model.sapt_rows`. The trunk is `model.te.so3lr_trunk`;
   private rows use the head learning rate. Clear gradients with
   `set_to_none=True`. Rows are registered but dormant until the fork.
2. Before each zero-based joint epoch, call
   `model.start_joint_epoch(epoch, optimizer)`. At epoch index 25, after
   25 completed joint epochs, this copies the current `A`, `B`, `D`, `C`,
   `eta_B` and `eta` projection rows, biases and Adam moments. It consumes
   no RNG. Beta and alpha rows, hidden layers, physics and trunk stay shared.
3. Always use `model(batch)` for TE/forces and `model.forward_sapt(...)`
   for dimer supervision. Add `model.tie_loss(epoch)` **once per optimizer
   step** to the joint loss. It is the squared distance between private
   and shared rows times 1.0 at index 25, 0.5 at 30 and zero from 35
   through the end of Wave I's 50 joint epochs.
4. Save `model.state_dict()` and the model options, group ordering and
   optimizer/scheduler state for training. The wrapper's state includes
   both readouts, the split flag and schedule. Loading requires the same
   schedule and backbone. `model.te.state_dict()` alone omits SAPT rows.

The split is represented by an explicit SAPT projection, not a second
trunk or a temporary swap of parameters. The TE graph stays independent
of private rows. `compile_ff4` targets `model.te`, **not** the wrapper
or private SAPT path. For distributed training, account for dormant and
task-specific gradients; do not assume a DDP-wrapped TE call synchronizes
the separate SAPT method. The local paired pilot exercises eager training.

## Alternative scratch trunks

`FF4FullEnergy.from_scratch` also accepts two attention variants. The
`spin2_wide_attn` trunk doubles the propagated Spin-S channels (32 to 64)
and widens the three scalar update MLPs (64 to 544). It keeps 32 radial
filters, four attention heads and the 128-dimensional adapter interface.
This concentrates additional capacity at nodes instead of tripling the
size of every edge message.

`so3krates_tp` adds one local tensor product to the outputs of the three
ordinary SO3krates layers. The same gated cutoff and radial basis apply.
For each of 16 channels, lift the scalar output and multiply the natural
degree 1 and 2 features by a learned scalar. Contract this degree 0–2
representation with the corresponding edge harmonics and the real Gaunt
coefficients. Weight each channel by a linear radial filter, sum over
neighbors, and project back as a residual to the scalar and degree 1–2
outputs. Higher degrees pass through unchanged. No axial channels are
needed because the output has only natural parity. A shared `head_seed`
keeps the downstream projections identical at initialization.

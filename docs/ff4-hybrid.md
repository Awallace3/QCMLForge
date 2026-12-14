# FF4: a dual-range backbone from scratch

```python
from apnet_pt.total_energy import FF4FullEnergy

model = FF4FullEnergy.from_scratch("hybrid", groups=groups, head_seed=43)
```

Use `"so3krates"` for the three-layer control. Set `torch.manual_seed` before
each construction to reproduce the trunk. `head_seed` isolates the downstream
CPU initializers so different trunk sizes do not change the FF4 head draws.
Neither route reads a model checkpoint. Both default to `topo_bond_flow` and
no charge embedding. Other FF4 switches must be supplied separately. Batch
with `r_cut=model.r_cut_topo` (default 4.5 Å); a shorter neighbor list silently
loses interactions. The member name `so3lr_trunk` is retained for compatibility.

## Relation to PEANUT

Based on [Picha et al., v1](https://arxiv.org/pdf/2612.01844v1), §2 and
Appendix B, and the [authors' implementation](https://github.com/AnnaPicha/peanut/tree/21c9572444f84b65ac6378d2657c692f9773bf1c).
This is an independent PyTorch implementation for FF4, not a weight port.

For distance `r`, outer radius `R`, and stage radius `a`, use
`t=clip((a-r)/(0.2a),0,1)` and `c_a=(1-r/(2R)) t³(10-15t+6t²)`.
This is Eq. (2) in reverse coordinates, C² at `0.8a` and `a`. The **same**
outer radius appears in both linear factors. Use 32 equispaced Gaussians
`exp(-10(r-μ)²)` over `[0,R]`. The paper's 17 Gaussians with width 1 are
illustrative, not the trained configuration.

* Start with 32 element scalars `s` and 32 zero polar vectors `v`. For two
  local passes at 3 Å add the sum of incoming messages
  `Δs=A s_j + B (v_j·u_ij)`, `Δv=(C s_j) u_ij + D v_j`, where `u` points
  from receiver to sender. A shared radial MLP (32→64→64→4096) supplies
  the four 32×32 matrices times `c_3/8`. These are the four allowed
  parity-preserving `0e+1o` paths for harmonics through degree one.
* Project all scalar products `s⊗s` and `v vᵀ/√3` linearly to 32 invariants.
  Twice add `Σ_j c_R MLP([h_j, φ_ij])` with separate 64→64→32 MLPs.
  This includes **all** edges inside `R`, not just the outer shell.
* Unlike the paper's energy MLP, FF4 requires 128 invariant channels and
  real spherical blocks of degrees 1–4. RMS-normalize and project the final
  scalars. In parallel, sum `c_3 g_l([s_j,φ_ij]) Y_lm(u_ij)` using local
  scalar gates and the package harmonic convention. This side output feeds
  the unchanged topology and multipole adapters; it is not propagated by
  the scalar passes. No SO3LR charge prediction is synthesized.

The paper used `R=8 Å`; the default here matches the 4.5 Å FF4 graph rather
than extending topology or truncating an 8 Å switch. Cartesian normalization,
initialization, element vocabulary, spin handling (element only for hybrid),
adapter outputs, explicit physics and supervised objectives differ from
standalone PEANUT. Forces are negative energy gradients. Eager execution
prunes the local edge list; compiled execution masks the dense tensor products
to avoid dynamic output shapes, so it does not realize the short-list saving.

## Depthwise variant

`FF4FullEnergy.from_scratch("hybrid_depthwise", ...)` uses the `uvu`
connection of [SpinGTP, Appendix E.1](https://arxiv.org/pdf/2607.01408v2).
With a single edge basis per degree, Eq. (34) restricts each radial matrix
above to a diagonal. The radial network emits 4×32 rather than 4×32×32
weights per short edge. Fan-in scaling changes from `1/√64` to `1/√2`.
All four angular paths remain, but cross-channel mixing moves out of the
edge contraction; the node Gram projection and scalar layers are still
dense. This is a capacity change, **not** an exact faster dense product.
At degree one the geometry already reduces to a dot product and vector
scaling. This option does not introduce spin frames, higher degrees, FFTs,
or the authors' Triton kernels.

For intermediate mixing, pass `group_size=4` or `group_size=8` to
`FF4FullEnergy.from_scratch("hybrid", ...)`. Each of the four edge
matrices consists of `32/g` independent `g×g` blocks, with the same
channel partition across local passes. This takes `128g` filter outputs
per edge, scaled by `1/√(2g)`. Any positive divisor of 32 works. The
endpoints 1 and 32 select the original depthwise and dense operations.

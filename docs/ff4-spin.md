# Single-range spin Gaunt messages in FF4

`FF4FullEnergy.from_scratch("spin3", head_seed=43, groups=groups)` constructs
an experimental trunk with three equivariant blocks. Set `torch.manual_seed`
first. Select `spin2`, `spin3`, `spin4` for maximum propagated degree 2,
3 or 4, or `spin2_attn` and `spin3_attn` for the query/key ablation.
See [FF5](ff5.md) for the Wave I split. Use a complete neighbor
list through `r_cut_topo` (default 4.5 Å). Only the element is embedded;
neither pretrained parameters nor a charge prior are read. Keep FF4's
explicit long-range physics. No second scalar-only message-passing stage.

## Which spin tensor product?

This is a restricted real formulation of the spin-weighted Gaunt product
in [Liang et al., §§3.2–3.5 and Appendix E.1](https://arxiv.org/pdf/2607.01408v2),
not their full architecture, edge-frame basis or Triton implementation.
Spin here describes the transformation of tangent components under rotation
of their local frame, not unpaired electrons.

Let `Y_a` be orthonormal real harmonics in FF4 order, `D_a` the surface
gradient of `Y_a` divided by `sqrt(l(l+1))` for nonzero `l`, and `u` the
unit sphere normal. The two tables (input a, edge b, output c) are

```
E = ∫ Y_c Y_a Y_b dΩ
O = ∫ Y_c u·(D_a × D_b) dΩ
```

In an oriented tangent frame write `D± = (Dθ ± i Dφ)/sqrt(2)`. Then
`u·(D_a × D_b) = i (D_a+ D_b- − D_a- D_b+)`. These are the two
opposite-spin products with total spin zero. Their difference retains
odd degree sums, including polar × polar → axial, without evaluating
singular edge frames. Ordinary scalar Gaunt alone cannot generate this
path. We store natural parity `(-1)^l` for degrees 0..L and the opposite
parity for 1..L. `E` preserves the bank, `O` switches banks. The lookup
uses deterministic double-precision spherical quadrature at construction;
it is a fixed basis, not learned state. It does not propagate independent
copies for all spin labels or a pseudoscalar.

The edge functions are `sqrt(16π²/(L+1)²) (1 + a_l(r)) Y_b(u_ij)` with
learned degree factors. Precontract these against the packed table once
per directed edge (Eqs. 8–9) and reuse that matrix across three updates.
Each layer multiplies the sender's 32 channels by that matrix, applies
32 depthwise radial weights and the same C² cutoff as the hybrid with
both radii equal, sums at receivers, then mixes channels at nodes. This
factorizes the instruction weights rather than fitting one filter per
angular path. The scalar update and gates see angular power, not individual
magnetic components. FF4 gets 128 scalar features and one natural-parity
feature per degree 1..4; degrees above L use a gated harmonic readout.

## Attention control

For the attention variants, four heads of eight channels multiply the edge
weights by `1 + mean(RMSNorm(Q_i) * RMSNorm(K_j))`. This invariant factor
lies in [0,2]. It adds 6,144 trainable parameters without changing the
initial draws of the common layers. It tests receiver-dependent gating,
not the entire SO3krates layer: the latter has separate signed scalar/value
and harmonic attentions with radial and spherical-difference filters.
Neither uses a neighbor softmax. A tensor product specifies how angular
signals combine; it does not itself select neighbors by receiver content.

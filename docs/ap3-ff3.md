# AP-Net3 on FF-3 D (Tauri-L QEq)

**Noncommercial weights only.** The [checkpoint](https://huggingface.co/awallace3/qcmlforge/tree/main/ap3-ff3)
is distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
not the repository's MIT default. It includes the feature and partial-charge
layers of [SO3LR Tauri-L-2606](https://github.com/general-molecular-simulations/so3lr/tree/900a0f04fcf09a3c5d56c6ea33f76f542333f487/so3lr/models/so3lr-tauri-l-2606)
© 2026 Adil Kabylda, converted to PyTorch and combined with the QCMLForge
adapter, force field and AP-Net3 head. Retain attribution and indicate
changes when sharing. Provided without warranty; see the [upstream notices](https://github.com/general-molecular-simulations/so3lr/blob/900a0f04fcf09a3c5d56c6ea33f76f542333f487/NOTICES.md).

```python
from apnet_pt.ap3_ff3 import AP3FF3

model = AP3FF3.from_pretrained()  # or pass a local copy of the checkpoint
components = model.predict_qcel_mols(dimers, batch_size=8)
total = components.sum(axis=1)
```

Pass a list of two-fragment QCElemental molecules with integral fragment
charges and lowest-spin fragments. The output is an `(n, 4)` array in
kcal/mol: electrostatics, exchange, induction (polarization plus charge
transfer), dispersion. Set `QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1` for
noninteractive download. Keep the checkpoint's mixed precision. Reduce batch
size for larger dimers: the induced-dipole solve uses a dense matrix.

The frozen FF-3 base uses a Tauri charge prior, covalent-component charge
flow and damped net multipoles for induction. Two AP-Net3 message passes
correct electrostatics, exchange and dispersion within 5, 4 and 6 Å,
respectively. Induction has no neural residual. The training target is
SAPT(PBE0)-D4(I) with SAPT0 induction, not a coupled-cluster energy.

## Selection and limits

One SPLINTER + OMol25 v6cb fit (438,943 training and 15,067 validation
dimers). Base seed 42, epoch 50 by validation Huber loss; head seed 1,
epoch 49 by validation total MAE (0.2708 kcal/mol). We compared variants
retrospectively, **not** on a blind test. The selected head improved QUID
and JSCH over the unfrozen 4 Å head but gave up some accuracy on the v5
test and S66×8. The Tauri-M alternative did better on PLA15.

| Dimer benchmark | Total MAE (kcal/mol) |
|---|---:|
| SPLINTER + OMol25 **v5** test (48,123; not v6cb test) | 0.3804 |
| SAPT10k vs SAPT2+(3) (9,948) | 0.3846 |
| S66×8 vs CCSD(T)/CBS (528) | 0.2655 |
| QUID equilibrium vs LNO-CCSD(T) (42) | 0.5456 |
| JSCH-2005 vs CCSD(T)/CBS (102) | 0.6977 |
| PLA15 protein–ligand complexes (15) | 5.2216 |

The interface accepts H, Li, B, C, N, O, F, Na, Mg, P, S, Cl, K, Ca and Br
(elements with trained offsets). It rejects other elements, including Zn,
Si and I. Coverage does not imply reliable ion energetics. In particular,
MIPC first-shell cluster errors were large: Mg²⁺ 12.72 (9) and Ca²⁺ 39.89
(10) kcal/mol MAE, using inferred ligand charges. Do not use for metal
coordination, binding free energies, total molecular energies, forces or MD.
The port was checked on CPU for fixed-geometry dimer inference.

## Checkpoint identity

QCMLForge v2 model-only checkpoint, SHA-256
`e7bdefdddb403c69ae6458eff7b87e0cd0479bdb6051dc1be67962e9a84edff5`.
The original base (`5f8436af9c60cc594481eb29fd89f3fb443353476aa8989731ee2016291191f9`)
matches the frozen tensors in the selected AP3 snapshot
(`3124740df72bbc11f9138ddee4d4d1116dcae01b4b45abd3f57a98affd976bca`).
Tauri-L `params.pkl` SHA-256:
`0b5998bfd45929f344dd55174f542a4cfde6582458749477fcb6ad9e1d1d3d64`.

# Release notes

## 1.0.0

Changes since 0.1.0, the previous version on PyPI. The 0.1.0 wheel cannot be
imported, because it is missing `dftd3.data`. Versions 0.1.1 and 0.1.2 were
never published on PyPI.

### What is stable

These keep their names, arguments and output layout throughout 1.x:

- **AP-Net2 inference**
  - `apnet_pt.pretrained_models`: `apnet2_model_predict`,
    `apnet2_model_predict_pairs` and `atom_model_predict`, which predicts the
    atomic multipoles AP-Net2 uses.
  - `apnet_pt.AtomPairwiseModels.apnet2.APNet2Model`: creating it with
    `pre_trained_model_path`, `atom_model_pre_trained_path` and `use_GPU`, then
    calling `predict_qcel_mols`.
  - `apnet_pt.hf_pretrained`: `apnet2_weight_sets`, `apnet2_weight_set_size` and
    `resolve_apnet2_weights`.
  - `apnet_pt.constants.ALLOWED_ELEMENTS`.
- **dAP-Net2 inference**
  - `apnet_pt.pretrained_models`: `dapnet2_model_predict` and
    `dapnet2_levels_of_theory_pretrained`.

Predicted energies are not frozen. If the default weights change, the release
notes will say so.

Everything else may change in any release. This includes training, dataset
tools, the MCP server, AP-Net3 and FF6-DH, which is experimental. The AP-Net3
code is in the package, but 1.0.0 does not release or support an AP-Net3 model.

### Predicted energies change

**The default AP-Net2 weights are new.** They were retrained with the paper's
settings and a corrected atomic model. On the paper's 150 000-dimer Splinter
test set, the ensemble's mean absolute error in the total energy falls from
0.470 to 0.204 kcal/mol. The paper reports 0.201.

| Water dimer from the README, kcal/mol | Total | Elst | Exch | Ind | Disp |
|---|---:|---:|---:|---:|---:|
| 0.1.0 default, from source | -1.123 | -2.049 | 2.492 | -0.572 | -0.994 |
| 1.0.0 with `weights="qcmlforge_v1"` | -1.123 | -2.049 | 2.492 | -0.572 | -0.994 |
| 1.0.0 default | -2.673 | -3.415 | 2.331 | -0.614 | -0.974 |

**A bug in the atomic model is fixed.** If any monomer in a batch had an atom
with no neighbor within 5 Å in its own monomer, such as Na⁺, the dipoles and
quadrupoles of the atoms after it were assigned to the wrong atoms. Electrostatic
energies were then wrong, including those of *other dimers in the same batch*.
For example, with the old weights the water dimer above changed from -1.12 to
-1.89 kcal/mol when it was evaluated together with a Na⁺-water dimer. It no
longer does.

`weights="qcmlforge_v1"` therefore reproduces 0.1.0 only for batches without
such atoms. Compare energies only if they come from the same version and
weight set.

**Atomic charges are conserved in double precision.** This matters for
monomers with hundreds of atoms, where rounding moved electrostatic energies by
about 0.01 kcal/mol.

`apnet2_model_predict_pairs` still uses the older fused ensemble by default. Its
totals do not match the new `apnet2_model_predict` default. Pass
`ap2_fused=False` to use the new weights.

### Other breaking changes

- **Weights are downloaded, not packaged.** The wheel shrinks from 69 MB to
  1.2 MB. Weights come from
  [Hugging Face](https://huggingface.co/awallace3/qcmlforge) on first use. Set
  `QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1` in scripts and batch jobs; without it, a
  non-interactive run raises `RuntimeError`.
- **PyTorch 2.14 or 2.15 is required**, with torch-geometric 2.7 or newer.
  0.1.0 required PyTorch 2.7.0.
- **Python 3.14 is not supported**, because QCElemental's v1 `Molecule` does not
  run on it. Use 3.12 or 3.13.
- **The `dftd3` package is now `qcml_dftd3`.**
- **dAP-Net2 models were replaced.** Predictions differ from 0.1.0. The sign has
  not changed: the output is E(m1) - E(CCSD(T)/CBS/CP), so subtract it from the
  m1 energy.
- **File names for levels of theory containing `+` changed.** `SAPT2+` and
  `SAPT2` used to share one file. Rename or regenerate cached dAP-Net2 targets
  and checkpoints for these levels.

### New

- The package is still MIT licensed, and now ships `LICENSE-THIRD-PARTY.txt` with
  the notices for code and data from other projects.
- `weights="ap2_tf_paper"` selects the ensemble published with the AP-Net2
  paper, converted from TensorFlow. See
  [the weight sets](apnet2-pretrained-weights.md).
- dAP-Net2 models for 80 levels of theory, up from 6.
- Training on QCArchive data: collect finished records, split them without
  leaking related systems, and add data later without moving existing rows. See
  [growing datasets](growing-datasets.md) and the
  [examples](https://github.com/Awallace3/QCMLForge/blob/main/examples/README.md).
- Training on total energies, forces and SAPT components together. See
  [co-training datasets](cotrain-datasets.md).
- Optional [Weights & Biases tracking](wandb.md): `pip install "qcmlforge[tracking]"`.
- MCP tools that estimate dAP-Net2 errors and Psi4 timings. The server needs
  `pip install "qcmlforge[mcp]"` and Psi4 from conda-forge.
- `info()` prints a model's architecture.
- Experimental: [FF6-DH](ff6-dh.md), a model for total energies, forces and
  SAPT components. It is under development and unpublished, and may change in any
  release.

### Fixed

- Models run correctly on CUDA and with `torch.compile`, including batches with
  one molecule.
- `apnet2_model_predict_pairs(ap2_fused=False)` averages all five ensemble
  members. Before, it counted member 0 twice and skipped member 1.
- In the AP-Net3 code, which is not stable, atom-pair energies with D3 no longer
  count classical terms more than once, and `apnet3_model_predict_pairs`
  explains that its checkpoints are only available in a source checkout.

### Known limitations

- `predict_qcel_mols` does not check its input. It returns numbers for elements
  outside `apnet_pt.constants.ALLOWED_ELEMENTS`, ignores multiplicity and
  truncates fractional charges.
- Loading a model prints messages to standard output.
- The batching bug described above is still present in `AtomHirshfeldModel`, and
  the unsupported AP-Net3 induced-dipole models share the affected code. Batch monomers that
  contain isolated atoms separately when you use these models directly.

API reference
=============

.. _stable-inference:

What is stable
--------------

The following APIs keep their names, arguments and output layout
throughout 1.x. Predicted energies are not frozen. Changes to default
weights are recorded in the `release notes <https://github.com/Awallace3/QCMLForge/blob/main/docs/release-notes.md#what-is-stable>`_.

**AP-Net2 inference**

* :py:func:`~apnet_pt.pretrained_models.apnet2_model_predict` for dimer
  energies, :py:func:`~apnet_pt.pretrained_models.apnet2_model_predict_pairs`
  for pair contributions and :py:func:`~apnet_pt.pretrained_models.atom_model_predict`
  for atomic multipoles.
* Constructing :py:class:`~apnet_pt.AtomPairwiseModels.apnet2.APNet2Model`
  with ``pre_trained_model_path``, ``atom_model_pre_trained_path`` and
  ``use_GPU``, then calling
  :py:meth:`~apnet_pt.AtomPairwiseModels.apnet2.APNet2Model.predict_qcel_mols`.
* :py:func:`~apnet_pt.hf_pretrained.apnet2_weight_sets`,
  :py:func:`~apnet_pt.hf_pretrained.apnet2_weight_set_size` and
  :py:func:`~apnet_pt.hf_pretrained.resolve_apnet2_weights` for selecting
  and locating checkpoints.
* :py:data:`apnet_pt.constants.ALLOWED_ELEMENTS`.

**dAP-Net2 inference**

* :py:func:`~apnet_pt.pretrained_models.dapnet2_model_predict` and
  :py:func:`~apnet_pt.pretrained_models.dapnet2_levels_of_theory_pretrained`.

Full package reference
----------------------

Everything else may change in any release, including training, dataset
tools, the MCP server, AP-Net3 and experimental FF6-DH. The package
includes AP-Net3 code, but 1.0.0 does not release or support an AP-Net3
model. The pages below group objects by their defining module, not their
import aliases.

.. toctree::
   :maxdepth: 2

   AP-Net <autoapi/apnet_pt/index>
   QCArchive and QCSchema <autoapi/qcmlforge/index>
   Dispersion <autoapi/qcml_dftd3/index>
   Estimation tools <autoapi/qcml_mcp/index>

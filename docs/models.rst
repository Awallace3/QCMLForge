AP-Net models
=============

Single member or ensemble?
--------------------------

Use :py:func:`apnet_pt.pretrained_models.apnet2_model_predict` for
ensemble predictions. To inspect one member, load its **matching** atom
and pair checkpoints. Reuse ``dimer`` from :doc:`getting_started`.

.. code-block:: python

   from apnet_pt import APNet2Model
   from apnet_pt.hf_pretrained import resolve_apnet2_weights

   paths = resolve_apnet2_weights(0)
   model = APNet2Model(
       atom_model_pre_trained_path=paths["atom"],
       pre_trained_model_path=paths["pair"],
       use_GPU=False,
   )
   components, pairs = model.predict_qcel_mols([dimer], return_pairs=True)
   assert components.shape == (1, 4)
   assert pairs[0].shape == (4, 3, 3)
   np.testing.assert_allclose(pairs[0].sum(axis=(1, 2)), components[0], atol=1e-5)

Unlike the ensemble function, the harness returns **no total column**.
The pair axes are component, atom in A and atom in B. These array indices
start at zero. Named group dictionaries for the ensemble pair helper
instead count from one across the entire dimer.

Other prediction targets
------------------------

* :py:class:`apnet_pt.AtomModels.ap2_atom_model.AtomModel` exposes atomic
  hidden states as well as multipoles. Its ``model`` is the PyTorch module;
  the harness accepts QCElemental molecules.
* AP-Net3 uses learned atom-type parameters. Its experimental group
  prediction helper needs local test checkpoints, not AP-Net2 weights.
* :py:func:`apnet_pt.pretrained_models.dapnet2_model_predict` estimates
  a signed error rather than SAPT components. For published checkpoints
  the label is source minus reference. Subtract the predicted error from
  the source interaction energy in kcal/mol.

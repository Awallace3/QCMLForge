AP-Net models
=============

Single member or ensemble?
--------------------------

Use :py:func:`apnet_pt.pretrained_models.apnet2_model_predict` for
ensemble predictions. To inspect one member, load its **matching** atom
and pair checkpoints. Reuse ``dimer`` from :doc:`getting_started`.

.. code-block:: python

   from apnet_pt.AtomPairwiseModels.apnet2 import APNet2Model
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

Correct a source energy with dAP-Net2
-------------------------------------

dAP-Net2 estimates the signed error **source minus reference** in kcal/mol.
For the published checkpoints the reference is CCSD(T)/CBS/CP. Choose
the source level that matches your calculation, including its counterpoise
convention:

.. code-block:: python

   from apnet_pt.pretrained_models import (
       dapnet2_levels_of_theory_pretrained,
       dapnet2_model_predict,
   )

   source = "MP2/aug-cc-pVTZ/CP"
   assert source in dapnet2_levels_of_theory_pretrained()
   errors = dapnet2_model_predict(
       [dimer], m1=source, m2="CCSD(T)/CBS/CP", compile=False, use_GPU=False
   )
   assert errors.shape == (1,)

**Subtract** ``errors[0]`` from the MP2 interaction energy for this geometry,
not from the AP-Net2 ensemble prediction. The dAP-Net2 models changed in
1.0.0, but the sign convention did not.

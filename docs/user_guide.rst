User guide
==========

Predict interaction energies
----------------------------

Continue in the same Python session with the water dimer from
:doc:`getting_started`. This is the geometry used in the 1.0.0 release notes.

.. code-block:: python

   from apnet_pt.pretrained_models import apnet2_model_predict

   energy = apnet2_model_predict([dimer], compile=False, use_GPU=False)
   assert energy.shape == (1, 5)
   total, elst, exch, indu, disp = energy[0]
   assert np.isclose(total, elst + exch + indu + disp, atol=1e-5)
   print(energy.round(4))
   # [[-2.6726 -3.4155  2.331  -0.6142 -0.9739]]

The first column is already the total in kcal/mol. Summing all five
columns counts it twice. The other columns are electrostatics, exchange,
induction and dispersion. Rows follow input order, even when the last
batch is smaller than ``batch_size``.

Inspect the monomers
--------------------

.. code-block:: python

   from apnet_pt.pretrained_models import atom_model_predict

   monomers = [dimer.get_fragment([i]) for i in (0, 1)]
   q, mu, quad = atom_model_predict(monomers, compile=False, use_GPU=False)
   assert q[0].shape == (3,) and mu[1].shape == (3, 3)
   assert quad[0].shape == (3, 3, 3)
   assert abs(q[0].sum()) < 1e-5

Each list holds one array per molecule. The first axis is always the
atom axis. Passing the whole dimer instead models one graph with one
charge constraint, not two independent monomers.

Choose checkpoints
------------------

The default ``weights="qcmlforge"`` uses five matched atom/pair models.
For the converted paper ensemble, specify ``weights="ap2_tf_paper"``.
The 1.0.0 default weights were retrained with a corrected atomic model.
``weights="qcmlforge_v1"`` selects the older weights, but does not restore
the 0.1.0 batching bug for isolated atoms. Record both the package version
and the weight set when comparing predictions. See the
`release notes <https://github.com/Awallace3/QCMLForge/blob/main/docs/release-notes.md#predicted-energies-change>`_
for a comparison on this dimer.

The fused AP-Net2 route has only legacy weights. In particular, pass
``ap2_fused=False`` to
:py:func:`apnet_pt.pretrained_models.apnet2_model_predict_pairs`
to use the same default ensemble as the energy example.

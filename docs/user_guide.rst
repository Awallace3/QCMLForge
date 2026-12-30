User guide
==========

Predict interaction energies
----------------------------

Use the water dimer from :doc:`getting_started`. The first call may prompt
to download weights from the ``awallace3/qcmlforge`` Hugging Face repository.
For unattended runs, set ``QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1`` before
starting Python to allow downloads, or ``0`` to require local files.

.. code-block:: python

   from apnet_pt.pretrained_models import apnet2_model_predict

   energy = apnet2_model_predict([dimer], compile=False, use_GPU=False)
   assert energy.shape == (1, 5)
   total, elst, exch, indu, disp = energy[0]
   assert np.isclose(total, elst + exch + indu + disp, atol=1e-5)

The first column is already the total in kcal/mol. Summing all five
columns counts it twice. The other columns are electrostatics, exchange,
induction and dispersion. Rows follow input order, even when the last
batch is smaller than ``batch_size``.

Inspect the monomers
--------------------

.. code-block:: python

   from apnet_pt import atom_model_predict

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
Use ``weights="qcmlforge_v1"`` only to reproduce the earlier ensemble.
The fused AP-Net2 route has only legacy weights. In particular, pass
``ap2_fused=False`` to
:py:func:`apnet_pt.pretrained_models.apnet2_model_predict_pairs`
to use the same default ensemble as the energy example.

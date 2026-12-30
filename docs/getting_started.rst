Getting started
===============

Install the package from a checkout in a fresh environment. Choose a
PyTorch build suitable for your machine before installing QCMLForge if
you need a specific CPU or CUDA build.

.. code-block:: bash

   python3.12 -m venv .venv
   . .venv/bin/activate
   python -m pip install -e .

Build a water dimer
-------------------

The line ``--`` separates the two molecules. Each ``0 1`` declares a
neutral singlet. Keep the fragment boundary: the model constructs different
edges within and between molecules.

.. code-block:: python

   import numpy as np
   import qcelemental as qcel
   from apnet_pt.util import qcel_to_dimerdata

   dimer = qcel.models.Molecule.from_data("""
   0 1
   O  0.000  0.000  0.000
   H  0.957  0.000  0.000
   H -0.240  0.927  0.000
   --
   0 1
   O  2.950  0.000  0.000
   H  3.430  0.758  0.332
   H  3.430 -0.758  0.332
   units angstrom
   no_com
   no_reorient
   """)

   ra, rb, za, zb, qa, qb = qcel_to_dimerdata(dimer)
   assert ra.shape == rb.shape == (3, 3)
   assert np.isclose(np.linalg.norm(ra[0] - rb[0]), 2.95)

QCElemental stores geometry in bohr even though the input was in ångströms.
The converter returns ångströms, atomic numbers and the **mean** charge per
atom of each fragment. Do not convert the geometry a second time.
This example needs no weights. Continue with the same ``dimer`` in the
:doc:`user_guide`.

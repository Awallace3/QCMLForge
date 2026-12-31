Getting started
===============

Install QCMLForge |release| with **Python 3.12 or 3.13**:

.. code-block:: bash

   pip install qcmlforge

QCMLForge uses PyTorch 2.14 or 2.15. For a CPU-only installation on
Linux, install the CPU build of PyTorch **before** QCMLForge. To work
on the source code, see the :doc:`developer_guide`.

Weights are not bundled with the package. The first prediction downloads
them from `Hugging Face <https://huggingface.co/awallace3/qcmlforge>`_
and caches them locally. A terminal prompts before downloading. For a
script or notebook, enable downloads before starting Python:

.. code-block:: bash

   export QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1

Without permission to download, a non-interactive run raises
``RuntimeError`` if a required checkpoint is missing.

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
   O  0.000000  0.000000  0.000000
   H  0.758602  0.000000  0.504284
   H  0.260455  0.000000 -0.872893
   --
   0 1
   O  3.000000  0.500000  0.000000
   H  3.758602  0.500000  0.504284
   H  3.260455  0.500000 -0.872893
   units angstrom
   no_com
   no_reorient
   """)

   ra, rb, za, zb, qa, qb = qcel_to_dimerdata(dimer)
   assert ra.shape == rb.shape == (3, 3)
   assert np.isclose(np.linalg.norm(ra[0] - rb[0]), np.hypot(3.0, 0.5))

QCElemental stores geometry in bohr even though the input was in ångströms.
The converter returns ångströms, atomic numbers and the **mean** charge per
atom of each fragment. Do not convert the geometry a second time.
This example needs no weights. Continue with the same ``dimer`` in the
:doc:`user_guide`.

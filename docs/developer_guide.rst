Developer guide
===============

Install from source
-------------------

To edit the code or run tests, use a checkout and a fresh Python 3.12
or 3.13 environment instead of the PyPI installation:

.. code-block:: bash

   git clone --depth 1 https://github.com/Awallace3/QCMLForge.git
   cd QCMLForge
   python3.12 -m venv .venv
   . .venv/bin/activate
   python -m pip install -e .

Build the site
--------------

From the repository root, use a separate Python 3.12 environment for the
documentation. No model download, GPU or QCArchive connection is needed.

.. code-block:: bash

   python3.12 -m venv .venv-docs
   . .venv-docs/bin/activate
   python -m pip install -r docs/requirements.txt
   make -C docs html

Open ``docs/_build/html/index.html``. Both Make and Read the Docs treat
warnings as errors. To check a clean build, run ``make -C docs clean``
before rebuilding.

AutoAPI reads Python source under ``src/`` without importing it. Edit
docstrings there, not the temporary ``docs/autoapi/`` pages. Use NumPy
sections (``Parameters``, ``Returns``, ``Raises``); give units and describe
which axes index molecules, atoms or edges. Run examples separately in an
environment with the package installed: a successful HTML build checks
markup and navigation, not numerical predictions.

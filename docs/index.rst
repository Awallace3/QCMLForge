QCMLForge
=========

Use QCMLForge |release| to predict interaction energies with AP-Net2 or
estimate the error of a quantum chemistry calculation with dAP-Net2.
The :ref:`stable inference APIs <stable-inference>` keep their names,
arguments and output layout throughout 1.x.

**Upgrading from 0.1.0?** The default AP-Net2 weights changed in 1.0.0.
See the `release notes <https://github.com/Awallace3/QCMLForge/blob/main/docs/release-notes.md#predicted-energies-change>`_
before comparing energies.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Getting started
      :link: getting_started
      :link-type: doc

      Install QCMLForge and build a water dimer.

   .. grid-item-card:: User guide
      :link: user_guide
      :link-type: doc

      Choose weights and interpret the five energy columns.

   .. grid-item-card:: AP-Net models
      :link: models
      :link-type: doc

      Choose between an ensemble, a single checkpoint and a correction model.

   .. grid-item-card:: API reference
      :link: api
      :link-type: doc

      Check which APIs are stable and browse the full package reference.

   .. grid-item-card:: Developer guide
      :link: developer_guide
      :link-type: doc

      Install from source and build the Read the Docs site locally.

QCMLForge is licensed under the `MIT License <https://github.com/Awallace3/QCMLForge/blob/main/LICENSE>`_.
The distribution also includes `LICENSE-THIRD-PARTY.txt <https://github.com/Awallace3/QCMLForge/blob/main/LICENSE-THIRD-PARTY.txt>`_
with notices for bundled third-party files.

.. toctree::
   :hidden:
   :maxdepth: 2

   getting_started
   user_guide
   models
   api
   developer_guide

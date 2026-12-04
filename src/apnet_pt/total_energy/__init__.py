"""Training on total energies and forces, independent of the energy model.

The pieces are deliberately separate so a new model only has to implement one
method:

* :mod:`.packing` groups molstore records into batches under an atom and an
  atom-pair budget (all-pairs physics costs O(pairs) memory);
* :mod:`.models` defines the model contract (``forward(batch) -> {"energy"}``,
  per-structure energy in eV relative to the per-element reference) and a few
  implementations: a frozen-SO3LR per-atom head, an adapter for FF-2/FF-3
  models, per-element shifts and a sum of terms;
* :mod:`.sapt` turns SAPT dimers (SPLINTER, SPLINTER+OMol25 stores) into
  continuous batches of AB, A and B structures for ``E(AB) - E(A) - E(B)``;
* :mod:`.trainer` computes forces by autograd, the energy/force loss and
  per-subset metrics, and runs a resumable, signal-safe training loop.

Batches come from :func:`apnet_pt.ff2.total_batching.batch_from_records`
(``mode="continuous"``: one unit per structure, no topology).
"""

from .models import (FF2Energy, ElementShift, SO3LRAtomHead, SumEnergy,
                     check_model_inputs)
from .packing import pack_records, pair_count
from .sapt import (SAPT_COMPONENTS, DimerStore, batch_from_dimers, interaction)
from .trainer import (LossConfig, TrainConfig, Trainer, energy_and_forces,
                      evaluate, loss_terms)

__all__ = ["SAPT_COMPONENTS", "DimerStore", "batch_from_dimers", "interaction",
           "FF2Energy", "ElementShift", "SO3LRAtomHead", "SumEnergy",
           "check_model_inputs", "pack_records", "pair_count", "LossConfig",
           "TrainConfig", "Trainer", "energy_and_forces", "evaluate", "loss_terms"]

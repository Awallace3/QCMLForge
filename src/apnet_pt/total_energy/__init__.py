"""Training on total energies and forces, independent of the energy model.

The pieces are deliberately separate so a new model only has to implement one
method:

* :mod:`.packing` groups molstore records into batches under an atom and an
  atom-pair budget (all-pairs physics costs O(pairs) memory);
* :mod:`.models` defines the model contract (``forward(batch) -> {"energy"}``,
  per-structure energy in eV relative to the per-element reference) and a few
  implementations: a frozen-SO3LR per-atom head, an adapter for FF-2/FF-3
  models, per-element shifts and a sum of terms;
* :mod:`.trainer` computes forces by autograd, the energy/force loss and
  per-subset metrics, and runs a resumable, signal-safe training loop.

Batches come from :func:`apnet_pt.ff2.total_batching.batch_from_records`
(``mode="continuous"``: one unit per structure, no topology).
"""

from .ff4 import (FF4FullEnergy, GlobalQEqLayer, TopologyHead,
                  continuous_dimer_batch, smooth_switch,
                  topology_targets_from_batch, zbl_switched_pairs)
from .models import (FF2Energy, ElementShift, SO3LRAtomHead, SumEnergy,
                     check_model_inputs)
from .packing import pack_records, pair_count
from .trainer import (LossConfig, TrainConfig, Trainer, energy_and_forces,
                      evaluate, loss_terms)

__all__ = ["FF2Energy", "FF4FullEnergy", "GlobalQEqLayer", "TopologyHead",
           "ElementShift", "SO3LRAtomHead", "SumEnergy",
           "check_model_inputs", "continuous_dimer_batch", "smooth_switch",
           "zbl_switched_pairs", "topology_targets_from_batch",
           "pack_records", "pair_count", "LossConfig", "TrainConfig",
           "Trainer", "energy_and_forces", "evaluate", "loss_terms"]

"""Model-agnostic store of molecular structures with energies and forces.

Raw datasets are converted once (:mod:`.converters`) into one canonical,
subset-partitioned parquet layout (:mod:`.schema`, :mod:`.writer`).  Training
stages are weighted mixtures over that store (:mod:`.sampler`), and models
build their own graph features at batch time (:mod:`.torch_data`), so no
model-specific copy of the data is ever written.
"""

from .schema import SourceInfo, make_row
from .store import MolStore
from .sampler import Component, MixtureSampler, Stage, select

__all__ = ["SourceInfo", "make_row", "MolStore", "Component",
           "MixtureSampler", "Stage", "select"]

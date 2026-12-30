"""AP-Net3 on frozen FF-3 D (Tauri-L QEq). Weights: CC BY-NC 4.0."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Self

import numpy as np
import qcelemental as qcel
import torch
from torch import Tensor, nn

from ..hf_pretrained import resolve_pretrained_path
from .backbone import SO3LRTrunk
from .base import FrozenBase
from .batching import make_batch
from .head import PairHead

WEIGHTS = "ap3-ff3/tauri-l-qeq-e49-cc-by-nc-4.0.pt"
SHA256 = "e7bdefdddb403c69ae6458eff7b87e0cd0479bdb6051dc1be67962e9a84edff5"


class AP3FF3(nn.Module):
    """Dimer inference model. Use ``from_pretrained`` or load a state dict.

    Keep the mixed precision of the checkpoint. The Tauri backbone, adapter
    and AP3 residual use float32; physical interactions use float64.
    """

    def __init__(self) -> None:
        super().__init__()
        self.backbone = SO3LRTrunk().float()
        self.base = FrozenBase()
        self.head = PairHead().float()

    @classmethod
    def from_pretrained(cls, path: str | Path | None = None) -> Self:
        """Load the CC BY-NC 4.0 checkpoint from the package cache or a local copy."""
        path = Path(resolve_pretrained_path(WEIGHTS) if path is None else path)
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
                raise ValueError("AP3(FF-3) checkpoint SHA-256 mismatch")
            handle.seek(0)
            checkpoint = torch.load(handle, map_location="cpu", weights_only=True)
        model = cls()
        model.load_state_dict(checkpoint["model_state_dict"], assign=True)
        return model.eval()

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        """Return [electrostatics, exchange, induction, dispersion] in kcal/mol."""
        features = self.backbone(
            batch["z"],
            batch["R"].float(),
            batch["edges"],
            batch["monomer"],
            batch["monomer_charge"],
        )
        pred, h, u, extras = self.base(batch, *features)
        return pred + self.head(batch, h, u, extras)

    @torch.inference_mode()
    def predict_qcel_mols(
        self, mols: Sequence[qcel.models.Molecule], batch_size: int = 8
    ) -> np.ndarray:
        """Predict (n, 4) components for two-fragment QCElemental molecules.

        Sum across columns for total interaction energies in kcal/mol.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if len(mols) == 0:
            return np.empty((0, 4))
        device = self.base.r_cov.device
        radii = self.base.r_cov.cpu()
        outputs = []
        for start in range(0, len(mols), batch_size):
            batch = make_batch(mols[start : start + batch_size], radii)
            outputs.append(self({k: v.to(device) for k, v in batch.items()}).cpu())
        result = torch.cat(outputs).numpy()
        if not np.isfinite(result).all():
            raise ValueError(
                "Nonfinite AP3(FF-3) prediction; check geometry and charges"
            )
        return result

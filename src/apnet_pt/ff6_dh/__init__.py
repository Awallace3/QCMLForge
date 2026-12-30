"""FF6-DH SP ATM J2: total energies, forces and direct SAPT components."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..hf_pretrained import resolve_pretrained_paths
from ._energy import Energy
from ._heads import EV_PER_KCAL, SCALAR_HEADS, per_structure
from ._layout import GROUPS, fragment, pack

__all__ = ["FF6DH", "GROUPS", "pack"]

_ROWS = ("A", "B", "D", "C", "eta_B", "eta")
_WEIGHTS = "sp-atm-j2-e49.pt"
_FILES = {
    _WEIGHTS: "ffe480e620aa80827ceff3fd04114da3657f025a0d5c44937add57f10a6f4e6f",
    "reference.json": "a61520726e901720bfadc06185c2996fcf229a9f71de82b02f4c67fee56bf74c",
}


def _files(directory):
    if directory is None:
        remote = resolve_pretrained_paths([f"ff6-dh/{name}" for name in _FILES])
        paths = {name: Path(remote[f"ff6-dh/{name}"]) for name in _FILES}
    else:
        paths = {name: Path(directory) / name for name in _FILES}
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != _FILES[name]:
            raise ValueError(f"FF6-DH checksum mismatch: {name}")
    return paths


class FF6DH(nn.Module):
    """Joint energy/SAPT module with the six independent SAPT rows active.

    Use ``from_pretrained()`` for E49. Bare construction initializes trainable
    heads without an absolute reference. All methods consume :func:`pack` output.

    Parameters
    ----------
    dtype
        ``torch.float32`` keeps the mixed precision used in training.
        ``torch.float64`` evaluates both heads, the physics and all reductions
        in double precision, equivalent to calling ``.double()``.
    """

    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f"dtype must be torch.float32 or torch.float64: {dtype}")
        super().__init__()
        self.te = Energy(GROUPS)
        self.register_buffer(
            "_indices",
            torch.tensor([list(SCALAR_HEADS).index(k) for k in _ROWS]),
            persistent=False,
        )
        self.sapt_rows = nn.ParameterDict(
            {
                k: nn.Parameter(v.detach().index_select(0, self._indices))
                for k, v in self.te.prop_head[-1].named_parameters()
            }
        )
        self.register_buffer(
            "reference", torch.full((2, 55), torch.nan, dtype=torch.float64)
        )
        # float32 is not cast: some parameters and buffers stay float64.
        if dtype == torch.float64:
            self.double()

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> FF6DH:
        """Strictly load the verified E49 files from HF or a local directory.

        Pass ``dtype=torch.float64`` for weak interactions or sums over many
        structures. See the class for what each precision covers.
        """
        paths = _files(directory)
        state = torch.load(paths[_WEIGHTS], map_location="cpu", weights_only=True)
        split = state["theory_split"]
        if (
            state["variant"] != "ff6-dh-sp-atm-j2-full-v1"
            or tuple(state["groups"]) != GROUPS
            or split["active"] is not True
            or tuple(split["names"]) != _ROWS
        ):
            raise ValueError("incompatible FF6-DH release or theory split")
        model = cls(dtype=dtype)
        model.te.load_state_dict(state["model"])
        model.sapt_rows.load_state_dict(split["rows"])
        eps = json.loads(paths["reference.json"].read_text())["eps"]
        for index, group in enumerate(GROUPS):
            table = eps[group]
            model.reference[index, list(map(int, table))] = torch.tensor(
                list(table.values()), dtype=torch.float64
            )
        return model.eval()

    def _sapt_head(self, features: Tensor) -> Tensor:
        head = self.te.prop_head
        weight = head[-1].weight.index_copy(0, self._indices, self.sapt_rows.weight)
        bias = head[-1].bias.index_copy(0, self._indices, self.sapt_rows.bias)
        return F.linear(head[:-1](features), weight, bias)

    def forward(self, batch: dict, *, absolute: bool = False) -> Tensor:
        """Return residual eV, optionally adding the group's fitted element baseline."""
        if absolute:
            g = batch["group_idx"][batch["atom_dimer"]]
            offsets = self.reference[g, batch["z"]]
            if not offsets.isfinite().all():
                raise ValueError("missing absolute energy reference for group/element")
        energy = self.te(
            batch, second=batch["R"].requires_grad and torch.is_grad_enabled()
        )
        return energy + per_structure(batch, offsets) if absolute else energy

    @torch.enable_grad()
    def energy_forces(
        self, batch: dict, *, absolute: bool = True, create_graph: bool = False
    ) -> tuple[Tensor, Tensor]:
        """Return eV and negative Cartesian energy gradients in eV/Å.

        Set ``create_graph=True`` for joint energy and force losses.
        """
        pos = batch["R"]
        if not pos.requires_grad:
            pos = pos.detach().requires_grad_()
        energy = self({**batch, "R": pos}, absolute=absolute)
        (grad,) = torch.autograd.grad(energy.sum(), pos, create_graph=create_graph)
        return (energy if create_graph else energy.detach()), -grad

    def direct(self, batch: dict) -> Tensor:
        """Return (B, 4) electrostatics, exchange, induction, dispersion in kcal/mol."""
        if "is_b" not in batch:
            raise ValueError("direct SAPT requires a dimer batch")
        return self.te(
            batch, sapt_head=self._sapt_head, second=batch["R"].requires_grad
        )

    def three_pass(self, batch: dict) -> Tensor:
        """Return total interaction kcal/mol from E(AB) − E(A) − E(B)."""
        if "is_b" not in batch:
            raise ValueError("three-pass scoring requires a dimer batch")
        return (
            self(batch) - self(fragment(batch, 0)) - self(fragment(batch, 1))
        ) / EV_PER_KCAL

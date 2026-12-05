"""Energy models for total-energy training, and the contract they share.

Contract: a model is an ``nn.Module`` whose ``forward(batch)`` returns a dict
with ``"energy"``, a ``(n_structures,)`` float64 tensor in eV.  It is the
structure's energy **minus** its per-element reference (``batch["energy_ref"]``,
fitted per ``source|theory`` on the training split), so a model that returns
zeros predicts the reference.  The trainer differentiates ``energy`` with
respect to ``batch["R"]`` (Angstrom) for forces; any other entries of the dict
are passed through to callers (component energies, charges, ...).

Batches are continuous (``batch_from_records(mode="continuous")``): one unit
per structure with its total charge, structure-wide edges and every pair
``i < j``.  ``diag_*`` keys are covalent diagnostics and must never reach a
model; :func:`check_model_inputs` enforces that.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

EV_PER_KCAL = 1.0 / 23.060548
MAX_Z = 128


def check_model_inputs(batch: dict) -> None:
    """Refuse batches carrying topology diagnostics (``diag_*``)."""
    bad = sorted(k for k in batch if k.startswith("diag_"))
    if bad:
        raise ValueError(f"diagnostic keys must not reach a model: {bad}")


def group_index(batch: dict, groups: list[str]) -> Tensor:
    """Index of each structure's reference group in ``groups``."""
    pre = batch.get("group_idx")
    if pre is not None:
        return pre.to(device=batch["z"].device, dtype=torch.long)
    lookup = {g: i for i, g in enumerate(groups)}
    try:
        idx = [lookup[g] for g in batch["group"]]
    except KeyError as e:
        raise KeyError(f"group {e.args[0]!r} not among the model's groups "
                       f"{groups}") from None
    return torch.as_tensor(idx, dtype=torch.long, device=batch["z"].device)


def per_structure(batch: dict, per_atom: Tensor) -> Tensor:
    """Sum a per-atom quantity over each structure (float64)."""
    n_struct = batch["n_dimer"].shape[0] if "n_dimer" in batch else int(batch["n"])
    out = per_atom.new_zeros(n_struct, dtype=torch.float64)
    return out.index_add(0, batch["atom_dimer"], per_atom.to(torch.float64))


class ElementShift(nn.Module):
    """Learned per-element energy shift for each reference group (eV),
    initialised to zero: a correction to the least-squares reference."""

    def __init__(self, groups: list[str]):
        super().__init__()
        self.groups = list(groups)
        self.shift = nn.Parameter(torch.zeros(len(self.groups), MAX_Z,
                                              dtype=torch.float64))

    def forward(self, batch: dict) -> dict:
        g = group_index(batch, self.groups)[batch["atom_dimer"]]
        return {"energy": per_structure(batch, self.shift[g, batch["z"].long()])}


class SO3LRAtomHead(nn.Module):
    """Per-atom energy from SO3LR trunk features: ``E = sum_i e_g(x_i)``,
    one output column per reference group (theory), last layer zero so the
    untrained model predicts the reference.

    The trunk sees each structure's total charge and spin and a structure-wide
    graph, nothing else; it is frozen by default (``freeze_trunk``).
    """

    def __init__(self, trunk: nn.Module, groups: list[str], hidden: int = 128,
                 n_hidden: int = 2, freeze_trunk: bool = True):
        super().__init__()
        self.trunk, self.groups = trunk, list(groups)
        if freeze_trunk:
            self.trunk.requires_grad_(False)
        width = trunk.num_features
        layers: list[nn.Module] = []
        for _ in range(n_hidden):
            layers += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        last = nn.Linear(width, len(self.groups))
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.dtype = next(trunk.parameters()).dtype
        self.head = nn.Sequential(*layers, last).to(self.dtype)

    def forward(self, batch: dict) -> dict:
        x, _, q = self.trunk(batch["z"].long(), batch["R"].to(self.dtype),
                             batch["edges"], batch["monomer"],
                             batch["monomer_charge"],
                             batch.get("num_unpaired_electrons"))
        g = group_index(batch, self.groups)[batch["atom_dimer"]]
        e_atom = self.head(x).gather(1, g[:, None])[:, 0]
        return {"energy": per_structure(batch, e_atom), "atom_energy": e_atom,
                "q_so3lr": q}


class FF2Energy(nn.Module):
    """An :class:`~apnet_pt.ff2.FF2Model` as a total-energy term: the sum of
    its four components (kcal/mol) in eV, components passed through."""

    def __init__(self, model: nn.Module, freeze: bool = False):
        super().__init__()
        self.model = model
        if freeze:
            self.model.requires_grad_(False)

    def forward(self, batch: dict) -> dict:
        pred, _ = self.model(batch)
        comps = pred.to(torch.float64) * EV_PER_KCAL
        return {"energy": comps.sum(1), "components_ev": comps}


class SumEnergy(nn.Module):
    """Sum of named energy terms; each term's energy is also returned as
    ``energy_<name>``."""

    def __init__(self, **terms: nn.Module):
        super().__init__()
        self.terms = nn.ModuleDict(terms)

    def forward(self, batch: dict) -> dict:
        out, total = {}, None
        for name, term in self.terms.items():
            e = term(batch)["energy"]
            out[f"energy_{name}"] = e
            total = e if total is None else total + e
        out["energy"] = total
        return out

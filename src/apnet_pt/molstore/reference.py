"""Per-element reference energies, fitted per theory.

Raw energies from different sources mix conventions (total, formation,
atomization) and levels of theory.  A linear fit ``E ~ sum_Z n_Z eps_Z`` per
group removes the composition-dependent offset so one model can train on the
residual.  The default group is ``source_theory`` (``"<source>|<theory>"``):
sources of one theory may still store different conventions (total vs
atomization energies differ by per-element constants), which a per-theory fit
cannot absorb.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

MAX_Z = 128


@dataclass
class ElementReference:
    """``eps[group][Z]`` in eV; ``group`` is a theory or source name."""

    eps: dict[str, np.ndarray] = field(default_factory=dict)
    key: str = "source_theory"

    def energy(self, group: str, z: np.ndarray) -> float:
        return float(np.bincount(np.asarray(z), minlength=MAX_Z) @ self.eps[group])

    def record_energy(self, rec: dict) -> float:
        """Reference energy of one record, grouped by :attr:`key`."""
        return self.energy(group_of(rec, self.key), rec["atomic_numbers"])

    def to_json(self) -> str:
        return json.dumps({"key": self.key,
                           "eps": {g: {int(k): float(v[k]) for k in np.nonzero(v)[0]}
                                   for g, v in self.eps.items()}}, indent=1)

    @classmethod
    def from_json(cls, text: str) -> "ElementReference":
        d = json.loads(text)
        eps = {}
        for g, table in d["eps"].items():
            v = np.zeros(MAX_Z)
            for k, val in table.items():
                v[int(k)] = val
            eps[g] = v
        return cls(eps=eps, key=d["key"])


def group_of(rec: dict, key: str) -> str:
    if key == "source_theory":
        return f"{rec['source']}|{rec['theory']}"
    return rec[key]


def fit_reference(records, key: str = "source_theory") -> ElementReference:
    """Least-squares per-element energies from records with an energy.

    ``key`` groups the fit: ``"source_theory"`` (default), ``"theory"`` or
    ``"source"``.  Elements absent from a group keep a zero reference.
    """
    groups: dict[str, tuple[list, list]] = {}
    for r in records:
        if r.get("energy") is None:
            continue
        counts, energies = groups.setdefault(group_of(r, key), ([], []))
        counts.append(np.bincount(r["atomic_numbers"], minlength=MAX_Z))
        energies.append(r["energy"])
    eps = {}
    for g, (counts, energies) in groups.items():
        a = np.asarray(counts, dtype=np.float64)
        used = np.nonzero(a.sum(0))[0]
        sol, *_ = np.linalg.lstsq(a[:, used], np.asarray(energies), rcond=None)
        v = np.zeros(MAX_Z)
        v[used] = sol
        eps[g] = v
    return ElementReference(eps=eps, key=key)

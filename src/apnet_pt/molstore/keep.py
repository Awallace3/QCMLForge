"""Conversion-time row filter for sources too large to store whole.

A *keep spec* is an ordered list of rules; the first rule whose selector
matches a row decides it, and a row no rule matches is dropped::

    {"name": "omol25-bio-elytes-v1",
     "rules": [
       {"subset": ["*__tm_react", "elytes__electrolytes_re*"], "fraction": 0.0},
       {"subset": "biomolecules__*", "contains_any": ["Mg", "Zn"], "fraction": 1.0},
       {"subset": "biomolecules__pdb_fragments_*", "fraction": 0.1}]}

Selectors: ``subset`` (glob or list of globs) and ``contains_any`` (element
symbols or atomic numbers).  ``fraction`` keeps a row when a salted,
seed-free hash of ``(source, key)`` falls below it, so a rerun (or a
preempted unit) keeps exactly the same rows, and the kept rows are
independent of the split hash.  The spec is checked before any row is read.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .sampler import atomic_number

_SALT = "molstore-keep-v1"


def keep_hash(source: str, key: str) -> float:
    d = hashlib.blake2b(f"{_SALT}\x00{source}\x00{key}".encode(), digest_size=8)
    return int.from_bytes(d.digest(), "little") / 2.0 ** 64


@dataclass(frozen=True)
class _Rule:
    subset: tuple[str, ...] | None
    elements: frozenset[int] | None
    fraction: float

    def matches(self, subset: str, z_set: set[int]) -> bool:
        if self.subset is not None and not any(
                fnmatch.fnmatchcase(subset, g) for g in self.subset):
            return False
        if self.elements is not None and not (self.elements & z_set):
            return False
        return True


class KeepSpec:
    """Ordered first-match rules; see the module docstring."""

    def __init__(self, spec: dict):
        unknown = set(spec) - {"name", "rules", "description"}
        if unknown or not isinstance(spec.get("rules"), list) or not spec["rules"]:
            raise ValueError(f"keep spec needs a non-empty 'rules' list (unknown keys {sorted(unknown)})")
        self.name = str(spec.get("name", "unnamed"))
        self.spec = spec
        rules = []
        for r in spec["rules"]:
            extra = set(r) - {"subset", "contains_any", "fraction", "note"}
            if extra or "fraction" not in r:
                raise ValueError(f"bad keep rule {r} (unknown keys {sorted(extra)})")
            f = float(r["fraction"])
            if not 0.0 <= f <= 1.0:
                raise ValueError(f"keep fraction {f} outside [0, 1]")
            sub = r.get("subset")
            sub = (sub,) if isinstance(sub, str) else (tuple(sub) if sub else None)
            el = r.get("contains_any")
            el = frozenset(atomic_number(e) for e in el) if el else None
            rules.append(_Rule(sub, el, f))
        self.rules = tuple(rules)

    @classmethod
    def load(cls, path) -> "KeepSpec":
        return cls(json.loads(Path(path).read_text()))

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode()).hexdigest()

    def fraction(self, subset: str, z) -> float:
        z_set = set(int(a) for a in z)
        for r in self.rules:
            if r.matches(subset, z_set):
                return r.fraction
        return 0.0

    def keep(self, source: str, key: str, subset: str, z) -> bool:
        f = self.fraction(subset, z)
        return f >= 1.0 or (f > 0.0 and keep_hash(source, key) < f)

    def provenance(self) -> dict:
        return {"keep_spec": self.name, "keep_spec_sha256": self.digest(),
                "keep_rules": self.spec["rules"]}

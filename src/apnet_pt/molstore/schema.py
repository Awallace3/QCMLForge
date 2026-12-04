"""Canonical record layout of a molstore: one row per structure.

Units are fixed: energies in eV, lengths in Angstrom, forces in eV/Angstrom,
dipoles in e*Angstrom.  Optional labels are null when a source does not
provide them, so a loss can mask them per structure.

Every row also carries the cheap columns the sampler filters on (``n_atoms``,
``charge``, the element bitmask, ``hash64``) so the index is simply these
columns read from every shard.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

import numpy as np
import pyarrow as pa

HARTREE_TO_EV = 27.211386245988
BOHR_TO_ANGSTROM = 0.529177210903

INDEX_COLUMNS = ("key", "hash64", "n_atoms", "charge", "multiplicity",
                 "z_lo", "z_hi", "theory", "has")

# Bit flags of the ``has`` column (which optional labels a row carries).
HAS_ENERGY, HAS_FORCES, HAS_DIPOLE = 1, 2, 4
HAS_HIRSHFELD, HAS_C6_RATIO, HAS_A0_RATIO = 8, 16, 32
HAS_MBD_C6, HAS_MBD_A0 = 64, 128

_F32_LIST = pa.list_(pa.float32())
SCHEMA = pa.schema([
    ("key", pa.string()),
    ("hash64", pa.uint64()),
    ("n_atoms", pa.int16()),
    ("charge", pa.int8()),
    ("multiplicity", pa.int8()),
    ("z_lo", pa.uint64()),
    ("z_hi", pa.uint64()),
    ("theory", pa.dictionary(pa.int8(), pa.string())),
    ("has", pa.uint16()),
    ("atomic_numbers", pa.list_(pa.uint8())),
    ("positions", _F32_LIST),          # flattened (N*3,)
    ("energy", pa.float64()),
    ("energy_disp", pa.float64()),     # dispersion part already in energy
    ("forces", _F32_LIST),             # flattened (N*3,)
    ("dipole", pa.list_(pa.float32(), 3)),
    ("hirshfeld_ratios", _F32_LIST),
    ("c6_ratios", _F32_LIST),
    ("a0_ratios", _F32_LIST),
    ("mbd_c6", _F32_LIST),             # Hartree*Bohr^6, absolute
    ("mbd_a0", _F32_LIST),             # Bohr^3, absolute
])

_OPTIONAL = (("energy", HAS_ENERGY), ("forces", HAS_FORCES),
             ("dipole", HAS_DIPOLE), ("hirshfeld_ratios", HAS_HIRSHFELD),
             ("c6_ratios", HAS_C6_RATIO), ("a0_ratios", HAS_A0_RATIO),
             ("mbd_c6", HAS_MBD_C6), ("mbd_a0", HAS_MBD_A0))


@dataclass
class SourceInfo:
    """Provenance and conventions shared by every row of one source.

    ``energy_kind`` says what ``energy`` means (``total``, ``formation`` or
    ``atomization``); energies of different kinds or theories are never
    comparable without a per-element reference, which the store fits.
    """

    name: str
    theories: list[str]
    energy_kind: str
    description: str = ""
    provenance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def stable_hash64(source: str, key: str) -> int:
    """Seed-free 64-bit hash of a row identity; drives the train/val split."""
    digest = hashlib.blake2b(f"{source}\x00{key}".encode(), digest_size=8)
    return int.from_bytes(digest.digest(), "little")


def element_mask(z: np.ndarray) -> tuple[int, int]:
    """Two 64-bit masks with bit ``Z`` (``Z < 64``) or ``Z - 64`` set."""
    lo = hi = 0
    for value in np.unique(np.asarray(z, dtype=np.int64)):
        if value < 64:
            lo |= 1 << int(value)
        else:
            hi |= 1 << int(value - 64)
    return lo, hi


def mask_of(elements) -> tuple[int, int]:
    """Element bitmask of a collection of atomic numbers."""
    return element_mask(np.asarray(list(elements), dtype=np.int64))


def make_row(source: str, key: str, z, positions, *, theory: str,
             charge: int | None = 0, multiplicity: int | None = 1,
             **labels) -> dict:
    """Validate one structure and return it as a canonical row dict.

    ``labels`` may hold any optional column of :data:`SCHEMA`; arrays are
    flattened and cast here so converters stay declarative.
    """
    z = np.asarray(z, dtype=np.uint8).ravel()
    n = len(z)
    pos = np.asarray(positions, dtype=np.float32).reshape(n, 3)
    lo, hi = element_mask(z)
    row = {"key": str(key), "hash64": stable_hash64(source, str(key)),
           "n_atoms": n, "charge": charge, "multiplicity": multiplicity,
           "z_lo": lo, "z_hi": hi, "theory": theory, "atomic_numbers": z,
           "positions": pos.ravel()}
    has = 0
    for name, bit in _OPTIONAL:
        value = labels.pop(name, None)
        if value is None:
            row[name] = None
            continue
        has |= bit
        if name == "energy":
            row[name] = float(value)
        elif name == "dipole":
            row[name] = np.asarray(value, dtype=np.float32).reshape(3)
        else:
            per_atom = 3 if name == "forces" else 1
            row[name] = np.asarray(value, dtype=np.float32).reshape(n * per_atom)
    disp = labels.pop("energy_disp", None)
    row["energy_disp"] = None if disp is None else float(disp)
    if labels:
        raise ValueError(f"unknown label columns: {sorted(labels)}")
    row["has"] = has
    return row

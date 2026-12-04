"""SO3LR training archive (Zenodo 14779793, ``so3lr_train.tar.gz``).

The archive is one extended-XYZ file of 3,856,645 PBE0+MBD frames (eV,
Angstrom) concatenated from five sources in fixed contiguous blocks, located
by a header-signature scan of the released file:

=================  ===================  ==========  =========================
frames             source               count       header fields
=================  ===================  ==========  =========================
0 - 12,714         DES15k               12,714      charge, dipole, hirsh
12,714 - 72,500    AQM (gas)            59,786      dipole, hirsh (no charge)
72,500 - 106,349   SPICE dipeptides     33,849      charge, dipole, hirsh
106,349 - 1,152,659  QM7-X (subset)     1,046,310   dipole, hirsh (no charge)
1,152,659 - end    GEMS bottom-up       2,703,986   charge, dipole, magmoms
=================  ===================  ==========  =========================

Energies here are *atomization-like* (about -2 to -7 eV/atom), unlike the
total energies of the QM7-X/AQM/QCell originals, so the source declares
``energy_kind="atomization"`` and gets its own reference fit.  The AQM and
QM7-X blocks are skipped by default because the full originals are converted
separately (:mod:`.qm7x`); pass ``include_superseded=True`` to keep them.

GEMS frames whose elements are only H and O go to ``gems_bottomup_water`` so
the Tauri stage-4 water downsampling is a weight, not a rebuild.  GEMS dipoles
are stored but Tauri does not train on them (Table S2); mask them with the
component ``labels`` instead of dropping them here.  The GEMS top-down set
(about 12k structures in Tauri) is not part of this archive.
"""

from __future__ import annotations

import os
import re
import tarfile
from typing import Iterator

import numpy as np

from ..schema import SourceInfo, make_row

THEORY = "pbe0+mbd"
N_FRAMES = 3_856_645
BLOCKS = [  # (unit, start, stop)
    ("des15k", 0, 12_714),
    ("aqm", 12_714, 72_500),
    ("spice_dipeptides", 72_500, 106_349),
    ("qm7x", 106_349, 1_152_659),
    ("gems", 1_152_659, N_FRAMES),
]
SUPERSEDED = {"aqm", "qm7x"}
_SYMBOL = {s: z for z, s in enumerate((
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
    "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te "
    "I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
    "Pt Au Hg Tl Pb Bi Po At Rn").split())}
_KV = re.compile(r'(\w+)=("([^"]*)"|\S+)')


def parse_header(line: str) -> dict:
    """``key=value`` pairs of an extxyz comment line (quotes stripped)."""
    return {m.group(1): m.group(3) if m.group(3) is not None else m.group(2)
            for m in _KV.finditer(line)}


def property_columns(spec: str) -> dict[str, slice]:
    """``species:S:1:pos:R:3:...`` -> column slices per property."""
    parts, cols, at = spec.split(":"), {}, 0
    for name, _, width in zip(parts[::3], parts[1::3], parts[2::3]):
        cols[name] = slice(at, at + int(width))
        at += int(width)
    return cols


def frames(stream, start: int, stop: int) -> Iterator[tuple[int, dict, list]]:
    """Yield ``(index, header, atom_lines)`` for frames in ``[start, stop)``."""
    i = 0
    while i < stop:
        line = stream.readline()
        if not line:
            break
        n = int(line)
        header = stream.readline()
        if i < start:
            for _ in range(n):
                stream.readline()
        else:
            yield i, parse_header(header.decode()), [
                stream.readline().decode().split() for _ in range(n)]
        i += 1


def _subset(unit: str, z: np.ndarray) -> str:
    if unit == "gems":
        water = set(np.unique(z).tolist()) <= {1, 8}
        return "gems_bottomup_water" if water else "gems_bottomup"
    return unit


class SO3LRTrain:
    source = "so3lr"

    def __init__(self, raw: str, include_superseded: bool = False):
        self.raw = raw
        self.include_superseded = include_superseded

    @property
    def archive(self) -> str:
        return os.path.join(self.raw, "so3lr_train.tar.gz")

    def info(self) -> SourceInfo:
        return SourceInfo(self.source, [THEORY], "atomization",
                          "SO3LR training archive, Zenodo 14779793; "
                          "atomization-like PBE0+MBD energies")

    def units(self) -> list[str]:
        return [u for u, _, _ in BLOCKS
                if self.include_superseded or u not in SUPERSEDED]

    def rows(self, unit: str) -> Iterator[tuple[str, dict]]:
        _, start, stop = next(b for b in BLOCKS if b[0] == unit)
        with tarfile.open(self.archive, "r|gz") as tar:
            member = next(m for m in tar if m.isfile()
                          and m.name.endswith(".extxyz"))
            stream = tar.extractfile(member)
            for i, head, atoms in frames(stream, start, stop):
                yield self._row(unit, i, head, atoms)

    def _row(self, unit, i, head, atoms) -> tuple[str, dict]:
        cols = property_columns(head["Properties"])
        z = np.array([_SYMBOL[a[0]] for a in atoms], dtype=np.uint8)
        table = np.array([a[1:] for a in atoms], dtype=np.float64)

        def col(name):
            if name not in cols:
                return None
            s = cols[name]
            return table[:, s.start - 1:s.stop - 1]  # species is column 0

        dipole = head.get("dipole")
        charge = head.get("charge")
        return _subset(unit, z), make_row(
            self.source, f"train/{i:07d}", z, col("pos"), theory=THEORY,
            charge=int(round(float(charge))) if charge is not None else 0,
            multiplicity=1, energy=float(head["energy"]), forces=col("forces"),
            dipole=None if dipole is None else np.array(dipole.split(), float),
            hirshfeld_ratios=col("hirsh_ratios"))

"""QCell HDF5 archives (Zenodo 18385612).

Each ``qcell_<set>.h5`` holds groups ``mol_XXXXXX`` (eV, Angstrom, e*Angstrom)
and a ``metadata`` group with the FHI-aims settings.  The theory string is
read from those settings (MBD vs MBD-NL), never assumed.  The subset is the
file's set name joined with the per-structure ``source`` tag when present.
"""

from __future__ import annotations

import glob
import os
import re
from typing import Iterator

import numpy as np

from ..schema import SourceInfo, make_row


def theory_from_settings(text: str) -> str:
    """``pbe0+mbd-nl`` or ``pbe0+mbd`` from an FHI-aims control block."""
    lines = [l.split("#")[0].strip().lower() for l in text.splitlines()]
    xc = next((l.split()[1] for l in lines if l.startswith("xc ")), None)
    if xc != "pbe0":
        raise ValueError(f"unexpected xc {xc!r} in QCell settings")
    if any(re.match(r"many_body_dispersion_nl\b", l) for l in lines):
        return "pbe0+mbd-nl"
    if any(re.match(r"many_body_dispersion\b", l) for l in lines):
        return "pbe0+mbd"
    raise ValueError("no MBD keyword in QCell settings")


def _scalar(group, key):
    if key not in group:
        return None
    value = np.asarray(group[key][()]).ravel()
    return value[0] if value.size else None


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


class QCell:
    source = "qcell"

    def __init__(self, raw: str):
        self.raw = raw

    def info(self) -> SourceInfo:
        return SourceInfo(self.source, ["pbe0+mbd", "pbe0+mbd-nl"], "total",
                          "QCell; theory per file from FHI-aims settings")

    def units(self) -> list[str]:
        files = sorted(glob.glob(os.path.join(self.raw, "qcell_*.h5")))
        return [os.path.basename(f)[len("qcell_"):-len(".h5")] for f in files]

    def rows(self, unit: str) -> Iterator[tuple[str, dict]]:
        import h5py

        with h5py.File(os.path.join(self.raw, f"qcell_{unit}.h5"), "r") as f:
            theory = theory_from_settings(
                _text(f["metadata"]["fhi_aims_settings"][()]))
            for name, g in f.items():
                if name == "metadata":
                    continue
                tag = _text(_scalar(g, "source")) if "source" in g else ""
                subset = f"{unit}__{tag}" if tag else unit
                yield subset, make_row(
                    self.source, f"{unit}/{name}", g["atomic_numbers"][()],
                    g["positions"][()], theory=theory,
                    charge=int(_scalar(g, "charge") or 0), multiplicity=1,
                    energy=_scalar(g, "total_energy"),
                    energy_disp=_scalar(g, "vdw_energy"),
                    forces=g["total_forces"][()] if "total_forces" in g else None,
                    dipole=g["dipole"][()] if "dipole" in g else None,
                    hirshfeld_ratios=_opt(g, "hirshfeld_ratios"),
                    c6_ratios=_opt(g, "c6_ratios"),
                    a0_ratios=_opt(g, "a0_ratios"))


def _opt(group, key):
    return group[key][()] if key in group else None

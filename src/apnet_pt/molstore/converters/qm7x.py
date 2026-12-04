"""QM7-X (Zenodo 4288677) and AQM gas phase (Zenodo 10208010).

Both share one HDF5 layout: ``f[mol_id][conf_id]`` with per-structure
datasets in eV, Angstrom and atomic units (see each record's README).
Labels kept:

==================  ===============  =====================================
molstore column     raw dataset      notes
==================  ===============  =====================================
energy              ``ePBE0+MBD``    total energy, eV
energy_disp         ``eMBD``         MBD part of ``energy``
forces              ``totFOR``       PBE0+MBD, eV/Angstrom
dipole              ``vDIP``         e*Angstrom
hirshfeld_ratios    ``hRAT``         Hirshfeld volume ratios
mbd_c6              ``atC6``         SCS atomic C6, Hartree*Bohr^6
mbd_a0              ``atPOL``        SCS atomic polarizability, Bohr^3
==================  ===============  =====================================

All structures are neutral closed-shell PBE0+MBD (FHI-aims, tight).

QM7-X ships each set as ``<set>.xz``, an xz tarball holding ``<set>.hdf5``
(~8x larger).  The member is unpacked to ``$TMPDIR`` for the duration of one
unit and removed afterwards; an already unpacked ``<set>.hdf5`` beside the
archive is used directly.  Subsets are ``qm7x_opt`` (DFTB3+MBD optimized),
``qm7x_neq`` (displaced) and ``qm7x_dup``: structures of the molecules listed
in ``DupMols.dat`` together with their displaced structures, the set the
QM7-X authors' ``createDB.py`` can exclude.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tarfile
import tempfile
from typing import Iterator

from ..schema import SourceInfo, make_row

THEORY = "pbe0+mbd"


def _labels(g) -> dict:
    def opt(key):
        return g[key][()] if key in g else None

    return dict(energy=g["ePBE0+MBD"][()].ravel()[0],
                energy_disp=g["eMBD"][()].ravel()[0] if "eMBD" in g else None,
                forces=g["totFOR"][()], dipole=opt("vDIP"),
                hirshfeld_ratios=opt("hRAT"), mbd_c6=opt("atC6"),
                mbd_a0=opt("atPOL"))


def _conf_stem(conf: str) -> str:
    """``Geom-m1-i1-c1-opt`` / ``Geom-m1-i1-c1-50`` -> ``Geom-m1-i1-c1``."""
    return conf.rsplit("-", 1)[0]


@contextlib.contextmanager
def _hdf5_of(raw: str, unit: str):
    path = os.path.join(raw, f"{unit}.hdf5")
    if os.path.exists(path):
        yield path
        return
    tmp = tempfile.mkdtemp(prefix=f"qm7x-{unit}-", dir=os.environ.get("TMPDIR"))
    try:
        with tarfile.open(os.path.join(raw, f"{unit}.xz"), "r:xz") as tar:
            member = next(m for m in tar if m.isfile()
                          and m.name.endswith(f"{unit}.hdf5"))
            out = os.path.join(tmp, f"{unit}.hdf5")
            with tar.extractfile(member) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 24)
        yield out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class QM7X:
    source = "qm7x"

    def __init__(self, raw: str):
        self.raw = raw

    def info(self) -> SourceInfo:
        return SourceInfo(self.source, [THEORY], "total",
                          "QM7-X, Zenodo 4288677; PBE0+MBD, eV/Angstrom")

    def units(self) -> list[str]:
        names = {f.split(".")[0] for f in os.listdir(self.raw)
                 if f.endswith((".xz", ".hdf5")) and f.split(".")[0].isdigit()}
        return sorted(names, key=int)

    def _duplicates(self) -> set[str]:
        path = os.path.join(self.raw, "DupMols.dat")
        if not os.path.exists(path):
            return set()
        with open(path) as f:
            return {_conf_stem(l.strip()) for l in f if l.strip()}

    def rows(self, unit: str) -> Iterator[tuple[str, dict]]:
        import h5py

        dup = self._duplicates()
        with _hdf5_of(self.raw, unit) as path, h5py.File(path, "r") as f:
            for mol in f:
                for conf, g in f[mol].items():
                    if _conf_stem(conf) in dup:
                        subset = "qm7x_dup"
                    elif conf.endswith("-opt"):
                        subset = "qm7x_opt"
                    else:
                        subset = "qm7x_neq"
                    yield subset, make_row(
                        self.source, f"{unit}/{mol}/{conf}", g["atNUM"][()],
                        g["atXYZ"][()], theory=THEORY, charge=0,
                        multiplicity=1, **_labels(g))


class AQM:
    source = "aqm"

    def __init__(self, raw: str):
        self.raw = raw

    def info(self) -> SourceInfo:
        return SourceInfo(self.source, [THEORY], "total",
                          "AQM gas phase, Zenodo 10208010; PBE0+MBD")

    def units(self) -> list[str]:
        return ["gas"] if os.path.exists(
            os.path.join(self.raw, "AQM-gas.hdf5")) else []

    def rows(self, unit: str) -> Iterator[tuple[str, dict]]:
        import h5py

        with h5py.File(os.path.join(self.raw, f"AQM-{unit}.hdf5"), "r") as f:
            for mol in f:
                for conf, g in f[mol].items():
                    yield "aqm_gas", make_row(
                        self.source, f"{unit}/{mol}/{conf}", g["atNUM"][()],
                        g["atXYZ"][()], theory=THEORY, charge=0,
                        multiplicity=1, **_labels(g))


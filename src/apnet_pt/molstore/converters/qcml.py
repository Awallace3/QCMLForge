"""QCML DFT data from its TFDS configs (``gs://qcml-datasets/tfds/qcml``).

Five configs of the same ``full`` split are read in lockstep and must agree
row by row on ``key_hash``:

* ``dft_force_field_mbd``: geometry, charge, multiplicity, PBE0 and MBD
  energies and forces (Hartree, Bohr), ``is_outlier``
* ``dft_pbe0_dipole`` (e*Bohr), ``dft_pbe0_hirshfeld_volume_ratios``,
  ``dft_mbd_c6_coefficients`` (Ha*Bohr^6), ``dft_mbd_polarizabilities``
  (Bohr^3)

Stored energy is PBE0 + MBD (total, eV) with the MBD part in
``energy_disp``; forces are the PBE0 + MBD sum.  Rows flagged
``is_outlier`` go to subset ``qcml_outlier`` so stages can exclude them.
Reading needs ``tensorflow`` and ``tensorflow_datasets``.
"""

from __future__ import annotations

import os
from typing import Iterator

import numpy as np

from ..schema import BOHR_TO_ANGSTROM, HARTREE_TO_EV, SourceInfo, make_row

THEORY = "pbe0+mbd-nl"
CONFIGS = ("dft_force_field_mbd", "dft_pbe0_dipole",
           "dft_pbe0_hirshfeld_volume_ratios", "dft_mbd_c6_coefficients",
           "dft_mbd_polarizabilities")
N_ROWS = 33_496_171
_F = HARTREE_TO_EV / BOHR_TO_ANGSTROM


class QCML:
    source = "qcml"

    def __init__(self, raw: str, rows_per_unit: int = 1_000_000,
                 n_rows: int = N_ROWS):
        self.raw = raw
        self.rows_per_unit, self.n_rows = rows_per_unit, n_rows

    def info(self) -> SourceInfo:
        return SourceInfo(
            self.source, [THEORY], "total",
            "QCML DFT (PBE0/tight FHI-aims + MBD); energy = pbe0 + mbd",
            {"configs": list(CONFIGS), "split": "full"})

    def units(self) -> list[str]:
        starts = range(0, self.n_rows, self.rows_per_unit)
        return [f"full_{a:09d}_{min(a + self.rows_per_unit, self.n_rows):09d}"
                for a in starts]

    def _datasets(self, unit: str):
        import tensorflow as tf
        import tensorflow_datasets as tfds

        tf.config.set_visible_devices([], "GPU")
        _, a, b = unit.split("_")
        split = f"full[{int(a)}:{int(b)}]"
        sets = []
        for cfg in CONFIGS:
            builder = tfds.builder_from_directory(
                os.path.join(self.raw, cfg, "1.0.0"))
            sets.append(builder.as_dataset(split=split, shuffle_files=False))
        return tf.data.Dataset.zip(tuple(sets)).prefetch(64)

    def rows(self, unit: str) -> Iterator[tuple[str, dict]]:
        for ff, dip, hirsh, c6, a0 in self._datasets(unit).as_numpy_iterator():
            key = ff["key_hash"]
            for other in (dip, hirsh, c6, a0):
                if other["key_hash"] != key:
                    raise ValueError(f"{unit}: QCML configs out of step at {key!r}")
            yield ("qcml_outlier" if ff["is_outlier"] else "qcml"), make_row(
                self.source, key.decode() if isinstance(key, bytes) else str(key),
                ff["atomic_numbers"], ff["positions"] * BOHR_TO_ANGSTROM,
                theory=THEORY, charge=int(ff["charge"]),
                multiplicity=int(ff["multiplicity"]),
                energy=(float(ff["pbe0_energy"]) + float(ff["mbd_energy"]))
                * HARTREE_TO_EV,
                energy_disp=float(ff["mbd_energy"]) * HARTREE_TO_EV,
                forces=(ff["pbe0_forces"] + ff["mbd_forces"]) * _F,
                dipole=dip["pbe0_dipole"] * BOHR_TO_ANGSTROM,
                hirshfeld_ratios=hirsh["pbe0_hirshfeld_volume_ratios"],
                mbd_c6=c6["mbd_c6_coefficients"],
                mbd_a0=a0["mbd_polarizabilities"])

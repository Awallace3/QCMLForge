"""OMol25 from its ColabFit parquet mirror (``colabfit/OMol25_train``).

Positions are Angstrom, energies eV (total, wB97M-V/def2-TZVPD), forces
eV/Angstrom.  Charge, spin multiplicity and the OMol25 ``data_id`` (the
subset) live only inside the JSON ``property_metadata`` string: the
``multiplicity`` column of the mirror is 1 for every row, so it is ignored.
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Iterator

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..schema import SourceInfo, make_row

THEORY = "wb97m-v/def2-tzvpd"
_COLUMNS = ["names", "atomic_numbers", "positions", "energy",
            "atomic_forces", "property_metadata"]
_META = {k: re.compile(r'"%s":\s*"?(?P<v>[^",}]*)' % k).pattern
         for k in ("data_id", "charge", "spin")}


class OMol25ColabFit:
    source = "omol25"

    def __init__(self, raw: str, batch_rows: int = 8192):
        self.raw, self.batch_rows = raw, batch_rows

    def info(self) -> SourceInfo:
        prov = {}
        ds = os.path.join(self.raw, "ds.parquet")
        if os.path.exists(ds):
            row = pq.read_table(ds).to_pylist()[0]
            prov = {k: row.get(k) for k in ("name", "nconfigurations",
                                            "doi", "license")}
        return SourceInfo(self.source, [THEORY], "total",
                          "OMol25 train via ColabFit; subset = data_id",
                          prov)

    def units(self) -> list[str]:
        files = sorted(glob.glob(os.path.join(self.raw, "co", "*.parquet")))
        return [os.path.basename(f)[:-len(".parquet")] for f in files]

    def rows(self, unit: str) -> Iterator[tuple[str, dict]]:
        pf = pq.ParquetFile(os.path.join(self.raw, "co", unit + ".parquet"))
        for batch in pf.iter_batches(batch_size=self.batch_rows,
                                     columns=_COLUMNS):
            meta = {k: pc.struct_field(pc.extract_regex(
                batch["property_metadata"], rx), "v").to_pylist()
                for k, rx in _META.items()}
            names = batch["names"].to_pylist()
            z = batch["atomic_numbers"].to_pylist()
            pos = batch["positions"].to_pylist()
            frc = batch["atomic_forces"].to_pylist()
            energy = batch["energy"].to_numpy(zero_copy_only=False)
            for i in range(batch.num_rows):
                if meta["charge"][i] is None or meta["spin"][i] is None:
                    raise ValueError(f"{unit} row {i}: no charge/spin in metadata")
                yield meta["data_id"][i] or "unknown", make_row(
                    self.source, names[i][0], z[i], pos[i], theory=THEORY,
                    charge=int(meta["charge"][i]),
                    multiplicity=int(meta["spin"][i]),
                    energy=energy[i], forces=np.asarray(frc[i]))


def parse_metadata(text: str) -> dict:
    """Full JSON parse of one ``property_metadata`` (for audits/tests)."""
    return json.loads(text)

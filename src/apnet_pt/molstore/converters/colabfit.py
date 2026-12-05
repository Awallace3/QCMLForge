"""OMol25 from its ColabFit parquet mirror (``colabfit/OMol25_train``).

Positions are Angstrom, energies eV (total, wB97M-V/def2-TZVPD), forces
eV/Angstrom.  Charge, spin multiplicity, the OMol25 ``data_id`` and the
calculation's ``source`` path live only inside the JSON ``property_metadata``
string: the ``multiplicity`` column of the mirror is 1 for every row, so it is
ignored.

The OMol25 subset is ``<data_id>__<category>``, the category being the first
component of the ``source`` path (the second when the first is ``omol``):
``biomolecules__pdb_pockets_300K``, ``biomolecules__protein_interface``,
``biomolecules__rna``, ``elytes__electrolytes``, ``metal_complexes__metal_organics``
and so on (``__`` as in QCell; ``/`` would be flattened by the writer).  Select
a whole data_id with the glob ``"biomolecules__*"``.  Keep rules see the same
names.  OPoly26 keep rules see the raw generation path
(``omers/fragmented/...``), which the store flattens to ``omers_fragmented_...``.

Both converters take an optional :class:`~apnet_pt.molstore.keep.KeepSpec`;
rows it drops are discarded before their positions and forces are unpacked.

``tag`` marks a mirror of an official held-out split (for example the
``OMol25_validation`` mirror, ``tag="official_val"``) converted into the same
store as the train mirror: its units become ``<tag>-co_<k>`` (no clash with
the train units' done markers) and its subsets ``<tag>__<subset>``, while the
source name stays ``omol25``/``opoly26`` so train, validation and test share
one per-element reference.  Keep rules see the untagged subset.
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

from ..keep import KeepSpec
from ..schema import SourceInfo, make_row
from ..writer import safe_name

THEORY = "wb97m-v/def2-tzvpd"
_COLUMNS = ["names", "atomic_numbers", "positions", "energy",
            "atomic_forces", "property_metadata"]
_META = {k: re.compile(r'"%s":\s*"?(?P<v>[^",}]*)' % k).pattern
         for k in ("data_id", "charge", "spin")}
_META["source"] = r'"source":\s*"(?P<v>[^"]*)"'


def omol_category(source_path: str | None) -> str:
    """Category of an OMol25 ``source`` path: its first component, or the
    second when the first is ``omol`` (``omol/solvated_protein/...``)."""
    parts = (source_path or "").split("/")
    cat = parts[1] if parts[0] == "omol" and len(parts) > 1 else parts[0]
    return safe_name(cat) if cat else "unknown"


class _Tagged:
    """Unit naming and subset prefix for a tagged (held-out split) mirror."""

    tag: str | None = None

    def _set_tag(self, tag: str | None) -> None:
        if tag is not None and (not tag or safe_name(tag) != tag or "__" in tag):
            raise ValueError(f"bad split tag {tag!r}")
        self.tag = tag

    def _stems(self) -> list[str]:
        files = sorted(glob.glob(os.path.join(self.raw, "co", "*.parquet")))
        return [os.path.basename(f)[:-len(".parquet")] for f in files]

    def units(self) -> list[str]:
        return [f"{self.tag}-{s}" if self.tag else s for s in self._stems()]

    def _file(self, unit: str) -> str:
        stem = unit
        if self.tag:
            if not unit.startswith(self.tag + "-"):
                raise ValueError(f"unit {unit!r} lacks tag {self.tag!r}")
            stem = unit[len(self.tag) + 1:]
        return os.path.join(self.raw, "co", stem + ".parquet")

    def _subset(self, subset: str) -> str:
        return f"{self.tag}__{subset}" if self.tag else subset


def _info(source: str, description: str, prov: dict, keep: KeepSpec | None,
          tag: str | None = None) -> SourceInfo:
    if keep is not None:
        prov = {**prov, **keep.provenance()}
        description += f"; filtered at conversion by keep spec {keep.name!r}"
    if tag is not None:
        prov = {**prov, f"tagged_mirror:{tag}": True}
    return SourceInfo(source, [THEORY], "total", description, prov)


class OMol25ColabFit(_Tagged):
    source = "omol25"

    def __init__(self, raw: str, batch_rows: int = 8192, keep: KeepSpec | None = None,
                 tag: str | None = None):
        self.raw, self.batch_rows, self.keep = raw, batch_rows, keep
        self._set_tag(tag)

    def info(self) -> SourceInfo:
        prov = {}
        ds = os.path.join(self.raw, "ds.parquet")
        if os.path.exists(ds):
            row = pq.read_table(ds).to_pylist()[0]
            prov = {k: row.get(k) for k in ("name", "nconfigurations",
                                            "doi", "license")}
        return _info(self.source, "OMol25 via ColabFit; subset = "
                     "data_id__category (category from the metadata source path)",
                     prov, self.keep, self.tag)

    def rows(self, unit: str) -> Iterator[tuple[str, dict]]:
        pf = pq.ParquetFile(self._file(unit))
        for batch in pf.iter_batches(batch_size=self.batch_rows,
                                     columns=_COLUMNS):
            meta = {k: pc.struct_field(pc.extract_regex(
                batch["property_metadata"], rx), "v").to_pylist()
                for k, rx in _META.items()}
            names = batch["names"].to_pylist()
            z = batch["atomic_numbers"].to_pylist()
            subset = [f"{safe_name(d) if d else 'unknown'}__{omol_category(p)}"
                      for d, p in zip(meta["data_id"], meta["source"])]
            if self.keep is not None:
                take = [i for i in range(batch.num_rows) if self.keep.keep(
                    self.source, names[i][0], subset[i], z[i])]
                if not take:
                    continue
                if len(take) < batch.num_rows:
                    batch = batch.take(take)
                    meta = {k: [v[i] for i in take] for k, v in meta.items()}
                    names, z, subset = ([x[i] for i in take] for x in (names, z, subset))
            pos = batch["positions"].to_pylist()
            frc = batch["atomic_forces"].to_pylist()
            energy = batch["energy"].to_numpy(zero_copy_only=False)
            for i in range(batch.num_rows):
                if meta["charge"][i] is None or meta["spin"][i] is None:
                    raise ValueError(f"{unit} row {i}: no charge/spin in metadata")
                yield self._subset(subset[i]), make_row(
                    self.source, names[i][0], z[i], pos[i], theory=THEORY,
                    charge=int(meta["charge"][i]),
                    multiplicity=int(meta["spin"][i]),
                    energy=energy[i], forces=np.asarray(frc[i]))


def parse_metadata(text: str) -> dict:
    """Full JSON parse of one ``property_metadata`` (for audits/tests)."""
    return json.loads(text)


# OPoly26 names end in ``..._<charge>_<multiplicity>/orca.tar.zst``; the
# mirror has no charge/spin columns and its ``multiplicity`` column is 1 for
# every row.  Checked on 54,000 rows (charges -4..+6, doublets): the suffix
# matches electron-count parity every time.
_OPOLY_NAME = re.compile(r"^OPoly26-(?:train|val|validation|test)__(?P<path>.+?)/(?P<system>[^/]+)_"
                         r"(?P<q>-?\d+)_(?P<m>\d+)/orca\.tar\.zst$")


class OPoly26ColabFit(_Tagged):
    """OPoly26 train from its ColabFit mirror (``colabfit/OPoly26-train``).

    Units, positions, energies and forces as OMol25.  The per-row metadata
    gives the theory (wB97M-V/def2-TZVPD, the OMol25 level; the mirror's
    README says B97M-V/def2-SVP, which the metadata contradicts); a row with
    other metadata is refused.  Subset = the generation path in the name
    (for example ``omers/fragmented/random_copolymers``).
    """

    source = "opoly26"
    _COLUMNS = ["names", "atomic_numbers", "positions", "energy",
                "atomic_forces", "metadata"]

    def __init__(self, raw: str, batch_rows: int = 4096, keep: KeepSpec | None = None,
                 tag: str | None = None):
        self.raw, self.batch_rows, self.keep = raw, batch_rows, keep
        self._set_tag(tag)

    def info(self) -> SourceInfo:
        return _info(self.source, "OPoly26 via ColabFit; subset = generation path; "
                     "charge and multiplicity from the name suffix", {}, self.keep, self.tag)

    def rows(self, unit: str) -> Iterator[tuple[str, dict]]:
        pf = pq.ParquetFile(self._file(unit))
        for batch in pf.iter_batches(batch_size=self.batch_rows,
                                     columns=self._COLUMNS):
            meta = batch["metadata"]
            ok = pc.and_(pc.match_substring(meta, "def2-TZVPD"),
                         pc.match_substring(meta, "B97M-V"))
            if not pc.all(ok).as_py():
                bad = meta.filter(pc.invert(ok))[0].as_py()
                raise ValueError(f"{unit}: unexpected theory metadata {bad[:200]!r}")
            names = batch["names"].to_pylist()
            z = batch["atomic_numbers"].to_pylist()
            parsed = [parse_opoly_name(n[0]) for n in names]
            keys = [f"{m['path']}/{m['system']}_{m['q']}_{m['m']}" for m in parsed]
            if self.keep is not None:
                take = [i for i in range(batch.num_rows) if self.keep.keep(
                    self.source, keys[i], parsed[i]["path"], z[i])]
                if not take:
                    continue
                if len(take) < batch.num_rows:
                    batch = batch.take(take)
                    z, parsed, keys = ([x[i] for i in take] for x in (z, parsed, keys))
            pos = batch["positions"].to_pylist()
            frc = batch["atomic_forces"].to_pylist()
            energy = batch["energy"].to_numpy(zero_copy_only=False)
            for i in range(batch.num_rows):
                m = parsed[i]
                yield self._subset(m["path"]), make_row(
                    self.source, keys[i],
                    z[i], pos[i], theory=THEORY, charge=m["q"],
                    multiplicity=m["m"], energy=energy[i],
                    forces=np.asarray(frc[i]))


def parse_opoly_name(name: str) -> dict:
    """``path``, ``system``, charge ``q`` and multiplicity ``m`` of an OPoly26
    configuration name; raises on any other form."""
    m = _OPOLY_NAME.match(name)
    if m is None:
        raise ValueError(f"unparsed OPoly26 name {name!r}")
    return {"path": m["path"], "system": m["system"], "q": int(m["q"]),
            "m": int(m["m"])}

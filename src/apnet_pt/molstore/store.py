"""Read a molstore: the index of every row and blocks of full records.

The index is the cheap columns of every shard (see
:data:`~apnet_pt.molstore.schema.INDEX_COLUMNS`) plus where each row lives
(``file``, ``row_group``, ``row``).  It is cached in ``<root>/index.parquet``
and rebuilt when the set of completed shards changes.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .schema import INDEX_COLUMNS

_LOCATION = ("source", "subset", "file", "row_group", "row")


class MolStore:
    """A canonical molstore rooted at ``root``.

    Parameters
    ----------
    root
        Directory holding ``sources.json`` and ``<source>/<subset>/*.parquet``.
    cache_blocks
        Number of decoded row groups kept in memory per process.
    """

    def __init__(self, root: str | os.PathLike, cache_blocks: int = 64):
        self.root = Path(root)
        path = self.root / "sources.json"
        self.sources = json.loads(path.read_text()) if path.exists() else {}
        self._cache: OrderedDict = OrderedDict()
        self._cache_blocks = cache_blocks
        self._index: pa.Table | None = None

    # ------------------------------------------------------------------ files
    def shard_files(self) -> list[str]:
        """Published shards (relative paths), sorted for a stable order."""
        files = sorted(str(p.relative_to(self.root))
                       for p in self.root.glob("*/*/*.parquet"))
        return [f for f in files if not f.startswith(".")]

    # ------------------------------------------------------------------ index
    @property
    def index(self) -> pa.Table:
        if self._index is None:
            self._index = self._load_or_build_index()
        return self._index

    def _load_or_build_index(self) -> pa.Table:
        files = self.shard_files()
        cache = self.root / "index.parquet"
        if cache.exists():
            table = pq.read_table(cache)
            meta = table.schema.metadata or {}
            if json.loads(meta.get(b"files", b"[]")) == files:
                return table
        table = build_index(self.root, files)
        meta = {b"files": json.dumps(files).encode()}
        table = table.replace_schema_metadata(meta)
        tmp = cache.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, cache)
        return table

    # ------------------------------------------------------------------ reads
    def block(self, file: str, row_group: int) -> pa.Table:
        """One decoded row group (LRU-cached)."""
        key = (file, int(row_group))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        table = pq.ParquetFile(self.root / file).read_row_group(int(row_group))
        self._cache[key] = table
        if len(self._cache) > self._cache_blocks:
            self._cache.popitem(last=False)
        return table

    def records(self, file: str, row_group: int, rows=None) -> list[dict]:
        """Rows of one block as numpy records (see :func:`to_records`)."""
        table = self.block(file, row_group)
        if rows is not None:
            table = table.take(pa.array(np.asarray(rows, dtype=np.int64)))
        source, subset = file.split("/")[:2]
        out = to_records(table)
        for rec in out:
            rec["source"], rec["subset"] = source, subset
        return out


def build_index(root: Path, files: list[str]) -> pa.Table:
    """Scan the index columns of every shard (no per-atom data is read)."""
    parts = []
    for rel in files:
        pf = pq.ParquetFile(root / rel)
        source, subset = rel.split("/")[:2]
        for rg in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(rg, columns=list(INDEX_COLUMNS))
            n = t.num_rows
            t = t.append_column("source", pa.array([source] * n).dictionary_encode())
            t = t.append_column("subset", pa.array([subset] * n).dictionary_encode())
            t = t.append_column("file", pa.array([rel] * n).dictionary_encode())
            t = t.append_column("row_group", pa.array(np.full(n, rg, np.int32)))
            t = t.append_column("row", pa.array(np.arange(n, dtype=np.int32)))
            t = t.set_column(t.schema.get_field_index("theory"), "theory",
                             pc.cast(t["theory"], pa.string()).dictionary_encode())
            parts.append(t)
    if not parts:
        raise FileNotFoundError(f"no completed shards under {root}")
    return pa.concat_tables(parts, promote_options="permissive").combine_chunks()


def to_records(table: pa.Table) -> list[dict]:
    """Decode canonical rows into dicts of numpy arrays (None when absent)."""
    out = []
    cols = {name: table[name].to_pylist() for name in table.column_names
            if name not in ("positions", "forces")}
    pos = table["positions"].to_pylist()
    frc = table["forces"].to_pylist()
    for i in range(table.num_rows):
        n = cols["n_atoms"][i]
        rec = {k: v[i] for k, v in cols.items()}
        rec["atomic_numbers"] = np.asarray(rec["atomic_numbers"], np.int64)
        rec["positions"] = np.asarray(pos[i], np.float32).reshape(n, 3)
        rec["forces"] = (None if frc[i] is None
                         else np.asarray(frc[i], np.float32).reshape(n, 3))
        for k in ("dipole", "hirshfeld_ratios", "c6_ratios", "a0_ratios",
                  "mbd_c6", "mbd_a0"):
            if rec.get(k) is not None:
                rec[k] = np.asarray(rec[k], np.float32)
        out.append(rec)
    return out

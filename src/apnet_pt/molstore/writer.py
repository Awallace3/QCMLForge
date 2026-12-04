"""Write canonical rows into subset-partitioned parquet shards.

Layout::

    <root>/sources.json
    <root>/<source>/<subset>/<unit>.parquet
    <root>/<source>/<subset>/<unit>.parquet.done   (written last)

One *unit* is one independently convertible piece of a raw source (a raw
file, a slice of a TFDS split).  A unit is complete only when its ``.done``
marker exists, so an interrupted conversion is simply rerun.  Row groups are
small (``ROW_GROUP``) and subset-pure, which is what lets the sampler draw a
subset at a given weight and read one block of it without touching others.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from .schema import SCHEMA, SourceInfo

ROW_GROUP = 1024
_SAFE = re.compile(r"[^A-Za-z0-9_.+-]+")


def safe_name(name: str) -> str:
    """Filesystem-safe subset or unit name (keeps it readable)."""
    return _SAFE.sub("_", str(name)).strip("_") or "default"


def register_source(root: str | os.PathLike, info: SourceInfo) -> None:
    """Add or replace one source entry in ``<root>/sources.json``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "sources.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[info.name] = info.to_dict()
    # unique per process: SLURM array tasks of one store register concurrently
    # (an entry can still be lost to that race; re-register serially after)
    tmp = path.with_name(f".sources.{os.uname().nodename}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)


def unit_done(root, source: str, unit: str) -> bool:
    """Whether a unit already finished (its marker list exists)."""
    return (Path(root) / source / f".units/{safe_name(unit)}.done").exists()


class UnitWriter:
    """Buffer rows of one unit per subset and flush subset-pure row groups."""

    def __init__(self, root, source: str, unit: str,
                 row_group: int = ROW_GROUP):
        self.root, self.source = Path(root), source
        self.unit, self.row_group = safe_name(unit), row_group
        self._buffers: dict[str, list[dict]] = {}
        self._writers: dict[str, pq.ParquetWriter] = {}
        self._paths: dict[str, Path] = {}
        self.rows = 0

    def add(self, subset: str, row: dict) -> None:
        buf = self._buffers.setdefault(safe_name(subset), [])
        buf.append(row)
        self.rows += 1
        if len(buf) >= self.row_group:
            self._flush(safe_name(subset))

    def extend(self, items: Iterable[tuple[str, dict]]) -> "UnitWriter":
        for subset, row in items:
            self.add(subset, row)
        return self

    def _flush(self, subset: str) -> None:
        rows = self._buffers.get(subset)
        if not rows:
            return
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        if subset not in self._writers:
            path = self.root / self.source / subset / f"{self.unit}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".parquet.tmp")
            self._paths[subset] = path
            self._writers[subset] = pq.ParquetWriter(
                tmp, SCHEMA, compression="zstd", compression_level=3)
        self._writers[subset].write_table(table, row_group_size=self.row_group)
        self._buffers[subset] = []

    def close(self) -> dict[str, int]:
        """Flush, atomically publish every shard, then mark the unit done."""
        for subset in list(self._buffers):
            self._flush(subset)
        counts = {}
        for subset, writer in self._writers.items():
            writer.close()
            path = self._paths[subset]
            os.replace(path.with_suffix(".parquet.tmp"), path)
            counts[subset] = pq.ParquetFile(path).metadata.num_rows
        marker = self.root / self.source / ".units" / f"{self.unit}.done"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(counts, sort_keys=True))
        return counts

    def __enter__(self) -> "UnitWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:  # leave only .tmp files behind; the unit is redone next run
            for writer in self._writers.values():
                writer.close()

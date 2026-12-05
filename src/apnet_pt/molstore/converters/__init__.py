"""Raw-dataset converters into the canonical molstore.

A converter knows one raw layout.  It lists independent *units* (files or
slices) and yields ``(subset, row)`` pairs for one unit; :func:`convert`
writes each unit through :class:`~apnet_pt.molstore.writer.UnitWriter` and
skips units that already finished, so conversion is restartable and can be
split across SLURM array tasks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterator, Protocol

from ..schema import SourceInfo
from ..writer import UnitWriter, register_source, unit_done


class Converter(Protocol):
    source: str

    def info(self) -> SourceInfo: ...

    def units(self) -> list[str]: ...

    def rows(self, unit: str) -> Iterator[tuple[str, dict]]: ...


def get_converter(name: str, raw: str, **kwargs) -> Converter:
    """Converter instance by source name."""
    if name == "omol25":
        from .colabfit import OMol25ColabFit
        return OMol25ColabFit(raw, **kwargs)
    if name == "opoly26":
        from .colabfit import OPoly26ColabFit
        return OPoly26ColabFit(raw, **kwargs)
    if name == "qcell":
        from .qcell import QCell
        return QCell(raw, **kwargs)
    if name == "qcml":
        from .qcml import QCML
        return QCML(raw, **kwargs)
    if name == "qm7x":
        from .qm7x import QM7X
        return QM7X(raw, **kwargs)
    if name == "aqm":
        from .qm7x import AQM
        return AQM(raw, **kwargs)
    if name == "so3lr":
        from .so3lr import SO3LRTrain
        return SO3LRTrain(raw, **kwargs)
    raise ValueError(f"unknown source {name!r}")


def convert(conv: Converter, out: str, task: int = 0, n_tasks: int = 1,
            log=print, units: list[str] | None = None) -> dict:
    """Convert this task's share of units (round robin); returns row counts.
    ``units`` restricts the conversion to those units (a slice of a large
    source); ``None`` converts every unit."""
    keep = getattr(conv, "keep", None)
    if keep is not None:
        _pin_keep(out, conv.source, keep)
    tag = getattr(conv, "tag", None)
    if tag:
        # a held-out-split mirror shares the source entry of the train mirror;
        # its own provenance goes beside it instead of replacing it
        p = Path(out) / conv.source / f".tagged_{tag}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(conv.info().to_dict(), indent=1, sort_keys=True))
        if not (Path(out) / "sources.json").exists() or conv.source not in json.loads(
                (Path(out) / "sources.json").read_text()):
            register_source(out, conv.info())
    else:
        register_source(out, conv.info())
    done = {}
    todo = conv.units()
    if units is not None:
        unknown = sorted(set(units) - set(todo))
        if unknown:
            raise ValueError(f"{conv.source}: unknown units {unknown}")
        todo = [u for u in todo if u in set(units)]
    for i, unit in enumerate(todo):
        if i % n_tasks != task:
            continue
        if unit_done(out, conv.source, unit):
            log(f"skip {conv.source}/{unit} (done)")
            continue
        t0 = time.time()
        with UnitWriter(out, conv.source, unit) as writer:
            writer.extend(conv.rows(unit))
        done[unit] = writer.rows
        log(f"done {conv.source}/{unit}: {writer.rows} rows "
            f"in {time.time() - t0:.0f} s")
    return done


def _pin_keep(out: str, source: str, keep) -> None:
    """Record the keep spec of a source in the store; refuse a different one
    (units converted under two specs would mix row populations)."""
    path = Path(out) / source / ".keep_spec.json"
    want = {"name": keep.name, "sha256": keep.digest(), "spec": keep.spec}
    if path.exists():
        have = json.loads(path.read_text())
        if have["sha256"] != want["sha256"]:
            raise ValueError(f"{source}: store was converted with keep spec "
                             f"{have['name']} ({have['sha256'][:12]}), not "
                             f"{keep.name} ({want['sha256'][:12]})")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(want, indent=1, sort_keys=True))
    tmp.replace(path)

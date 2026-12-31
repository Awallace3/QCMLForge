"""Exchange QCArchive single-point results as individual JSON files.

Use :func:`load_folder` to read a local directory without a server.
The result implements the subset of the dataset interface consumed by
``qcmlforge.qca_training``.
"""

import json
import re
import warnings
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

from qcelemental.models import Molecule


def _safe(name: str) -> str:
    """Replace runs of unsuitable filename characters with underscores and trim outer
    underscores.
    """
    return re.sub(r"[^\w.-]+", "_", name).strip("_")


def save_dataset(ds, data_dir: str | Path, specification_name: str) -> Path:
    """Write completed single points for one specification to a directory.

    Parameters
    ----------
    ds : SinglepointDataset
        QCArchive dataset providing entries and QCSchema-convertible records.
    data_dir : path-like
        Parent of the directory named after the dataset.
    specification_name : str
        Specification to export. Filenames omit this name; use a different
        parent for a second specification to avoid overwriting results.

    Returns
    -------
    pathlib.Path
        Directory of JSON files, each preserving the original entry name
        and attributes in ``extras["qca_entry"]``.

    Raises
    ------
    ValueError
        If two records map to the same filename in this export. Files
        already written are not rolled back.
    """
    folder = Path(data_dir) / _safe(ds.name)
    folder.mkdir(parents=True, exist_ok=True)
    attributes = {entry.name: entry.attributes for entry in ds.iterate_entries()}
    written = set()
    for entry_name, _, record in ds.iterate_records(
        specification_names=[specification_name], status="complete"
    ):
        path = folder / f"{_safe(entry_name)}.json"
        if path in written:
            raise ValueError(f"two entries would be written to {path}")
        result = json.loads(record.to_qcschema_result().serialize("json"))
        result["extras"]["qca_entry"] = {
            "name": entry_name,
            "attributes": attributes[entry_name],
        }
        path.write_text(json.dumps(result))
        written.add(path)
    print(f"Wrote {len(written)} QCSchema files to {folder}")
    return folder


class QCSchemaFolder:
    """Expose completed local results through a read-only subset of the single-point
    dataset interface.
    """

    def __init__(self, name: str, entries: list[SimpleNamespace]) -> None:
        """Keep the directory name and supplied entries in their original order."""
        self.name = name
        self._entries = entries

    @property
    def specification_names(self) -> list[str]:
        """Return sorted unique lowercase method/basis names."""
        return sorted({entry.specification for entry in self._entries})

    @property
    def entry_names(self) -> list[str]:
        """Return sorted distinct entry names, not one name per file."""
        return sorted({entry.name for entry in self._entries})

    def iterate_entries(self, entry_names=None) -> Iterator[SimpleNamespace]:
        """Yield entries in load order, optionally restricting names by membership."""
        for entry in self._entries:
            if entry_names is None or entry.name in entry_names:
                yield entry

    def iterate_records(
        self, entry_names=None, specification_names=None, status=None
    ) -> Iterator[tuple[str, str, SimpleNamespace]]:
        """Yield entry name, specification and record after name filtering; ``status``
        is ignored.
        """
        for entry in self.iterate_entries(entry_names):
            if (
                specification_names is None
                or entry.specification in specification_names
            ):
                yield entry.name, entry.specification, entry.record


def _read(path: Path) -> tuple[SimpleNamespace, str] | None:
    """Extract a successful result and normalized keyword string, skipping invalid JSON
    and unfinished jobs.
    """
    try:
        result = json.loads(path.read_text())
    except json.JSONDecodeError:  # such as a file cut off when a job was killed
        return None
    if not (isinstance(result, dict) and result.get("success")):
        return None
    if "molecule" not in result or "return_result" not in result:
        return None
    extras = result.get("extras") or {}
    # QCEngine keeps psi4's variables in "qcvars", QCArchive in "extra_properties".
    properties = {
        key.lower(): value
        for source in ("qcvars", "extra_properties")
        for key, value in (extras.get(source) or {}).items()
    }
    # Version 2 of the schema moved the model and keywords.
    inputs = (result.get("input_data") or {}).get("specification") or result
    model, keywords = inputs["model"], inputs.get("keywords") or {}
    # Programs other than psi4 fill only the standard fields.
    standard = result.get("properties") or {}
    gradient = standard.get("return_gradient")
    if gradient is None and inputs.get("driver") == "gradient":
        gradient = result["return_result"]
    for key, value in {
        "current energy": standard.get("return_energy"),
        "current gradient": gradient,
        "current dipole": standard.get("scf_dipole_moment"),
    }.items():
        if value is not None:
            properties.setdefault(key, value)
    molecule = {
        key: value
        for key, value in result["molecule"].items()
        if key not in ("schema_name", "schema_version")
    }
    saved = extras.get("qca_entry") or {}
    entry = SimpleNamespace(
        name=saved.get("name", path.stem),
        attributes=saved.get("attributes") or {},
        specification=f"{model['method']}/{model.get('basis')}".lower(),
        record=SimpleNamespace(molecule=Molecule(**molecule), properties=properties),
    )
    return entry, json.dumps(keywords, sort_keys=True).lower()


def load_folder(folder: str | Path) -> QCSchemaFolder:
    """Read successful single-point results from a directory, nonrecursively.

    Parameters
    ----------
    folder : path-like
        Directory of ``*.json`` files. Files are processed in sorted order.

    Returns
    -------
    QCSchemaFolder
        Entry names come from saved QCArchive metadata when present, else
        from filename stems. Specifications use lowercase method/basis names.
        Different keyword sets under one name issue a warning, not a split.

    Raises
    ------
    ValueError
        If no finished results are found. Invalid JSON, unsuccessful jobs
        and records missing the molecule or return result are skipped.
        Other malformed fields can still raise parsing errors.
    """
    paths = sorted(Path(folder).glob("*.json"))
    entries, skipped, keywords = [], [], {}
    for path in paths:
        found = _read(path)
        if found is None:
            skipped.append(path.name)
            continue
        entry, used = found
        entries.append(entry)
        keywords.setdefault(entry.specification, set()).add(used)
    if skipped:
        print(
            f"Skipped {len(skipped)} files that are no finished result, such as "
            f"{skipped[0]}"
        )
    if not entries:
        raise ValueError(f"no finished QCSchema results (*.json) in {folder}")
    for specification, sets in keywords.items():
        if len(sets) > 1:
            warnings.warn(
                f"{specification} results in {folder} were run with {len(sets)} "
                "different sets of keywords; check that they belong together",
                stacklevel=2,
            )
    return QCSchemaFolder(Path(folder).name, entries)

"""Save a QCArchive dataset as QCSchema files, and read a folder of them.

`load_folder` returns an object that `qcmlforge.qca_training` accepts in place of
a QCArchive dataset, so results that never were on a server can be used too:

    ds = qcschema.load_folder("results")
    dimers = qca_training.sapt_dimers(ds, ds.specification_names[0])

A file holds one single-point ``AtomicResult`` as JSON, as written by
``qcengine.compute(...).json()`` or by `save_dataset`.

`singlepoint_entry` and `external_potentials` take QM/MM inputs with point charges
to a dataset and from there to AP-Net2.
"""

import json
import re
import warnings
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from qcelemental.models import Molecule


def singlepoint_entry(name: str, atomic_input: dict, attributes: dict | None = None):
    """Entry of a QCArchive singlepoint dataset for a QCSchema ``AtomicInput``.

    The point charges of the input (``function_kwargs`` in its keywords) become
    the entry's ``additional_keywords``. The input's extras become the entry's
    attributes, together with `attributes`: they are stored with the entry and are
    no part of the computation. SPARCLE-QC keeps the elements of the charges there,
    as ``external_atomic_numbers``. The extras of a *molecule* would get lost, since
    a server stores equal molecules once, with the extras of the first.

    The method, basis and other keywords belong in the dataset's specification.
    """
    from qcportal.singlepoint import SinglepointDatasetNewEntry

    # Version 2 of the schema moved the keywords and extras.
    inputs = atomic_input.get("specification") or atomic_input
    keywords = inputs.get("keywords") or {}
    return SinglepointDatasetNewEntry(
        name=name,
        molecule=atomic_input["molecule"],
        additional_keywords={
            key: value for key, value in keywords.items() if key == "function_kwargs"
        },
        attributes={**(inputs.get("extras") or {}), **(attributes or {})},
    )


def external_potentials(ds, entry_names: list[str] | None = None) -> pd.DataFrame:
    """The dimers of a dataset, or of `load_folder`, with their point charges.

    The columns ``external_potentials`` and ``external_atomic_numbers`` hold what
    the arguments of the same names in ``APNet2_AM_Model.predict_qcel_mols`` take,
    one per ``molecule``; they are None where an entry has no charges or no
    elements. Entries with ghost atoms or without two fragments, such as the
    monomers of a counterpoise calculation, are skipped.
    """
    rows, skipped = {}, 0
    for entry in ds.iterate_entries(entry_names):
        molecule = entry.molecule
        if len(molecule.fragments) != 2 or not np.all(molecule.real):
            skipped += 1
            continue
        options = (entry.additional_keywords or {}).get("function_kwargs") or {}
        rows[entry.name] = {
            "entry_name": entry.name,
            "molecule": molecule,
            "external_potentials": options.get("external_potentials"),
            "external_atomic_numbers": (entry.attributes or {}).get(
                "external_atomic_numbers"
            ),
        }
    if skipped:
        print(f"Skipped {skipped} entries that are no dimer or have ghost atoms")
    columns = [
        "entry_name", "molecule", "external_potentials", "external_atomic_numbers"
    ]  # fmt: skip
    return pd.DataFrame(list(rows.values()), columns=columns, dtype=object)


def _safe(name: str) -> str:
    """`name` with everything but letters, digits, ``_``, ``.`` and ``-`` replaced."""
    return re.sub(r"[^\w.-]+", "_", name).strip("_")


def save_dataset(ds, data_dir: str | Path, specification_name: str) -> Path:
    """Write the complete records of one specification of a singlepoint dataset.

    Returns the folder, ``<data_dir>/<dataset name>``, which holds one
    ``<entry name>.json`` per record. Characters that do not suit a file name
    become ``_``; the original entry name and the entry's attributes are kept in
    the file, under ``extras["qca_entry"]``. Existing files of the same entries are
    replaced, so save another specification to another `data_dir`.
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
    """The part of a qcportal singlepoint dataset that the collectors use."""

    def __init__(self, name: str, entries: list[SimpleNamespace]) -> None:
        self.name = name
        self._entries = entries

    @property
    def specification_names(self) -> list[str]:
        """``method/basis`` of the results, in lower case."""
        return sorted({entry.specification for entry in self._entries})

    @property
    def entry_names(self) -> list[str]:
        return sorted({entry.name for entry in self._entries})

    def iterate_entries(self, entry_names=None) -> Iterator[SimpleNamespace]:
        for entry in self._entries:
            if entry_names is None or entry.name in entry_names:
                yield entry

    def iterate_records(
        self, entry_names=None, specification_names=None, status=None
    ) -> Iterator[tuple[str, str, SimpleNamespace]]:
        """All records are complete, so `status` has no effect."""
        for entry in self.iterate_entries(entry_names):
            if (
                specification_names is None
                or entry.specification in specification_names
            ):
                yield entry.name, entry.specification, entry.record


def _read(path: Path) -> tuple[SimpleNamespace, str] | None:
    """The result in `path` and its keywords, or None if it is not a finished one."""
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
    molecule = Molecule(**molecule)
    saved = extras.get("qca_entry") or {}
    # Version 1 results repeat the extras of the input, version 2 results do not.
    numbers = extras.get("external_atomic_numbers") or (
        inputs.get("extras") or {}
    ).get("external_atomic_numbers")
    attributes = {"external_atomic_numbers": numbers} if numbers else {}
    # Each entry has its own point charges, whatever the level of theory.
    options = dict(keywords.get("function_kwargs") or {})
    potentials = options.pop("external_potentials", None)
    level = {**keywords, "function_kwargs": options}
    entry = SimpleNamespace(
        name=saved.get("name", path.stem),
        attributes={**attributes, **(saved.get("attributes") or {})},
        specification=f"{model['method']}/{model.get('basis')}".lower(),
        molecule=molecule,
        additional_keywords=(
            {"function_kwargs": {"external_potentials": potentials}}
            if potentials
            else {}
        ),
        record=SimpleNamespace(molecule=molecule, properties=properties),
    )
    return entry, json.dumps(level, sort_keys=True).lower()


def load_folder(folder: str | Path) -> QCSchemaFolder:
    """Read every ``*.json`` single-point result in `folder`.

    Files of failed calculations, and JSON files that are no result, are skipped
    and named. An entry is called after its file. Specifications are called
    ``method/basis``; a warning tells if one was run with different keywords,
    because those can change the level of theory.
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

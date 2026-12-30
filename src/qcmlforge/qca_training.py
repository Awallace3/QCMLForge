"""Collect completed QCArchive records and write model-specific training stores.

=================  ========================  ================================
Collect records    Write                     Train
=================  ========================  ================================
`mbis_monomers`    `write_monomers`          ``AtomModel`` (MBIS multipoles)
`sapt_dimers`      `write_dimers`            ``APNet2_AM_Model`` (SAPT terms)
`fsapt_fragments`  `write_fsapt_fragments`   ``APNet2_AM_Model`` finetuning
                                             (``ds_type="fsapt_energies"``)
`total_energies`   `write_cotrain_energies`  ``cotrain.CompactTEStore``, jointly
`sapt_dimers`      `write_cotrain_dimers`    with ``cotrain.MinimalDimerStore``
=================  ========================  ================================

Collecting takes a qcportal singlepoint dataset and a specification name, and
returns a DataFrame with one row per training example. Pass ``entry_names`` to
collect only part of a large dataset. Writing puts it in
``<root>/raw/`` under the file names that ``spec_type="qca"`` reads, with
``root`` being the model's ``ds_root``. It also deletes what the loaders cached
in ``<root>/processed/`` from an earlier version of the same file.
The ``write_cotrain_*`` functions have their own layout; see their docstrings.

`qcmlforge.splits` divides the rows into train, val and test, and adds new rows
to a split that `read_split` loads back. The models train on train and keep the
epoch that is best on val. Without a val file they use test for that.

Coordinates are in ångströms, multipoles in atomic units and interaction
energies in kcal/mol. The total-energy store instead uses eV and eV/Å for
energies and forces. Only ``fsapt_fragments`` needs Psi4; the collectors
do not require a PyTorch training environment.
"""

import gc
import hashlib
import json
import os.path as osp
import shutil
import sys
import warnings
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import qcelemental as qcel

from . import splits

HARTREE_TO_KCALMOL = 627.5094737775374
HARTREE_TO_EV = qcel.constants.conversion_factor("hartree", "eV")
BOHR_TO_ANGSTROM = qcel.constants.conversion_factor("bohr", "angstrom")
MIN_CC_SINGLE_BOND = 1.42  # angstrom; aromatic and double bonds are shorter
FSAPT_SUM_TOLERANCE = 0.01  # kcal/mol
QUADRUPOLE_COMPONENTS = np.triu_indices(3)  # xx, xy, xz, yy, yz, zz

MONOMER_FILE = "monomers_qca.pkl"
COTRAIN_DIMERS = "mastiff-classical-store-v1"
COTRAIN_ENERGIES = "ff4-compact-te-v1"
REFERENCE_FILE = "reference.json"
COMPONENT_COLUMNS = ["Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"]


def _complete_records(ds, specification_name, n_fragments, entry_names):
    """Yield complete records without ghost atoms, reporting skipped fragment counts and
    ghost centers.
    """
    if specification_name not in ds.specification_names:
        raise ValueError(
            f"{ds.name!r} has no specification {specification_name!r}; "
            f"available: {list(ds.specification_names)}"
        )
    skipped = Counter()
    for entry_name, _, record in ds.iterate_records(
        entry_names=entry_names,
        specification_names=[specification_name],
        status="complete",
    ):
        molecule = record.molecule
        if n_fragments not in (None, len(molecule.fragments)):
            skipped[f"not {n_fragments} fragment(s)"] += 1
        elif not np.all(molecule.real):
            skipped["ghost atoms"] += 1
        else:
            yield entry_name, record
    for reason, count in skipped.items():
        print(f"Skipped {count} records: {reason}")


def _table(rows: list[dict]) -> pd.DataFrame:
    """Build an entry-name-sorted table, preserving fragment row order within each
    entry.
    """
    return pd.DataFrame(sorted(rows, key=lambda row: row["entry_name"]))


def _monomers(molecule) -> dict:
    """Split coordinates in ångströms, int64 atomic numbers and rounded total charges by
    fragment.
    """
    geometry = np.asarray(molecule.geometry).reshape(-1, 3) * BOHR_TO_ANGSTROM
    numbers = np.asarray(molecule.atomic_numbers, dtype=np.int64)
    row = {}
    for label, atoms, charge in zip(
        "AB", molecule.fragments, molecule.fragment_charges
    ):
        row[f"R{label}"] = geometry[atoms]
        row[f"Z{label}"] = numbers[atoms]
        row[f"TQ{label}"] = int(round(charge))
    return row


def mbis_monomers(
    ds, specification_name: str, entry_names: list[str] | None = None
) -> pd.DataFrame:
    """Collect single-fragment MBIS training data from completed records.

    Parameters
    ----------
    ds : dataset or QCSchemaFolder
        Single-point source. Ghost atoms and nonmonomers are skipped.
    specification_name : str
        Exact name of a specification producing MBIS multipoles.
    entry_names : list of str or None, optional
        Restrict the records to these names.

    Returns
    -------
    pandas.DataFrame
        Rows sorted by entry name. ``R`` contains ångström coordinates,
        ``Z`` int64 numbers and ``TQ`` the rounded molecular charge.
        ``cartesian_multipoles`` holds atomic-unit ``(n, 10)`` arrays:
        charge, three dipoles, then xx, xy, xz, yy, yz, zz quadrupoles.
        Volume ratios and valence widths, if recorded, have shape ``(n, 1)``.

    Raises
    ------
    ValueError
        For an unknown specification or absent MBIS quadrupoles.
    """
    rows = []
    for entry_name, record in _complete_records(
        ds, specification_name, 1, entry_names
    ):
        properties, molecule = record.properties, record.molecule
        if "mbis quadrupoles" not in properties:
            raise ValueError(
                f"{specification_name!r} has no MBIS multipoles; add "
                "'mbis_charges' to its scf_properties keyword"
            )
        natom = len(molecule.symbols)
        quadrupoles = np.reshape(properties["mbis quadrupoles"], (natom, 3, 3))
        row = {
            "entry_name": entry_name,
            "spec_name": specification_name,
            "Z": np.asarray(molecule.atomic_numbers, dtype=np.int64),
            "R": np.reshape(molecule.geometry, (natom, 3)) * BOHR_TO_ANGSTROM,
            "TQ": int(round(molecule.molecular_charge)),
            "molecular_multiplicity": int(molecule.molecular_multiplicity),
            "cartesian_multipoles": np.column_stack(
                [
                    np.reshape(properties["mbis charges"], (natom, 1)),
                    np.reshape(properties["mbis dipoles"], (natom, 3)),
                    quadrupoles[:, *QUADRUPOLE_COMPONENTS],
                ]
            ),
        }
        for name in ("volume ratios", "valence widths"):
            if f"mbis {name}" in properties:
                row[name] = np.reshape(properties[f"mbis {name}"], (natom, 1))
        rows.append(row)
    return _table(rows)


def total_energies(
    ds, specification_name: str, entry_names: list[str] | None = None
) -> pd.DataFrame:
    """Collect energy and force targets from complete, ghost-free gradient records.

    ``entry_names`` optionally limits the named specification. The returned
    DataFrame is sorted by entry name. Positions are in ångströms, energies
    in eV, forces in eV/Å (negative gradients), and dipoles in e·Å. A
    missing dipole gives three NaNs. A missing gradient raises ValueError.
    Any fragment count is accepted.
    """
    rows = []
    for entry_name, record in _complete_records(
        ds, specification_name, None, entry_names
    ):
        properties, molecule = record.properties, record.molecule
        if properties.get("current gradient") is None:
            raise ValueError(
                f"{entry_name!r} has no gradient; {specification_name!r} must use "
                "driver='gradient'"
            )
        gradient = np.reshape(properties["current gradient"], (-1, 3))
        dipole = np.ravel(properties.get("current dipole", [np.nan] * 3))
        rows.append(
            {
                "entry_name": entry_name,
                "spec_name": specification_name,
                "Z": np.asarray(molecule.atomic_numbers, dtype=np.int64),
                "R": np.reshape(molecule.geometry, (-1, 3)) * BOHR_TO_ANGSTROM,
                "TQ": int(round(molecule.molecular_charge)),
                "molecular_multiplicity": int(molecule.molecular_multiplicity),
                "energy": float(properties["current energy"]) * HARTREE_TO_EV,
                "forces": -gradient * HARTREE_TO_EV / BOHR_TO_ANGSTROM,
                "dipole": dipole * BOHR_TO_ANGSTROM,
            }
        )
    return _table(rows)


def sapt_dimers(
    ds, specification_name: str, entry_names: list[str] | None = None
) -> pd.DataFrame:
    """Convert completed two-fragment SAPT results to the AP-Net training layout.

    Select ``specification_name`` and optionally ``entry_names`` from a
    QCArchive dataset or QCSchema folder. Ghost atoms are excluded.

    Returns
    -------
    pandas.DataFrame
        Rows sorted by entry name, with coordinates in ångströms, int64
        atomic numbers and total charges for A and B. The five ``_aug``
        columns are total, electrostatics, exchange, induction and dispersion
        in kcal/mol. The total comes from the record, not a component sum.
    """
    labels = {
        "Total_aug": "total",
        "Elst_aug": "elst",
        "Exch_aug": "exch",
        "Ind_aug": "ind",
        "Disp_aug": "disp",
    }
    rows = []
    for entry_name, record in _complete_records(
        ds, specification_name, 2, entry_names
    ):
        rows.append(
            {
                "entry_name": entry_name,
                "spec_name": specification_name,
                **_monomers(record.molecule),
                **{
                    column: record.properties[f"sapt {term} energy"]
                    * HARTREE_TO_KCALMOL
                    for column, term in labels.items()
                },
            }
        )
    return _table(rows)


class PartitionError(ValueError):
    """Psi4 failed to partition at least one record and no fragment rows survived."""


def functional_group_fragments(molecule) -> dict:
    """Partition the two monomers using connectivity inferred from their geometries.

    Cut non-ring C–C bonds longer than 1.42 Å unless both ends are
    four-coordinate carbons bonded only to C or H. Returns ``fragments_a``
    and ``fragments_b`` mappings from numbered formula labels to sorted
    one-based atom indices across the whole dimer.
    """
    symbols = [str(symbol) for symbol in molecule.symbols]
    xyz = np.asarray(molecule.geometry, dtype=float).reshape(-1, 3)
    sides = {}
    for key, atoms in zip(("fragments_a", "fragments_b"), molecule.fragments):
        atoms = [int(i) for i in atoms]
        bonded = {i: set() for i in atoms}
        if len(atoms) > 1:
            for i, j in qcel.molutil.guess_connectivity(
                [symbols[i] for i in atoms], xyz[atoms]
            ):
                bonded[atoms[i]].add(atoms[j])
                bonded[atoms[j]].add(atoms[i])
        alkyl = {
            i
            for i in atoms
            if symbols[i] == "C"
            and len(bonded[i]) == 4
            and all(symbols[j] in "CH" for j in bonded[i])
        }
        cuts = [
            (i, j)
            for i in atoms
            for j in bonded[i]
            if i < j
            and symbols[i] == symbols[j] == "C"
            and not {i, j} <= alkyl
            and np.linalg.norm(xyz[i] - xyz[j]) * BOHR_TO_ANGSTROM > MIN_CC_SINGLE_BOND
            and j not in _connected(i, bonded, without=j)
        ]
        for i, j in cuts:
            bonded[i].discard(j)
            bonded[j].discard(i)
        sides[key], left = {}, set(atoms)
        while left:
            group = _connected(min(left), bonded)
            left -= group
            counts = Counter(symbols[i] for i in group)
            formula = "".join(
                f"{symbol}{counts[symbol] if counts[symbol] > 1 else ''}"
                for symbol in sorted(counts, key=lambda x: (x != "C", x != "H", x))
            )
            name = f"{key[-1].upper()}{len(sides[key]) + 1}_{formula}"
            sides[key][name] = sorted(i + 1 for i in group)
    return sides


def _connected(start: int, bonded: dict, without: int | None = None) -> set:
    """Find reachable atoms, optionally omitting one outgoing edge from the starting
    atom.
    """
    seen, stack = {start}, [start]
    while stack:
        atom = stack.pop()
        for other in bonded[atom] - seen:
            if atom != start or other != without:
                seen.add(other)
                stack.append(other)
    return seen


def fsapt_fragments(
    ds,
    specification_name: str,
    fragments: dict | Callable | None = None,
    include_total: bool = True,
    entry_names: list[str] | None = None,
) -> pd.DataFrame:
    """Run Psi4 fragment analysis on completed F-SAPT records.

    Parameters
    ----------
    ds : dataset or QCSchemaFolder
        Source of two-fragment records and optional entry attributes.
    specification_name : str
        Specification with stored F-SAPT arrays.
    fragments : dict, callable or None, optional
        Partitions keyed by entry name, a function of the molecule, or
        entry attributes by default. Each side must cover its monomer
        exactly once with one-based dimer indices. ``All`` is reserved.
    include_total : bool, optional
        Include the All/All row for entries with more than one pair.
    entry_names : list of str or None, optional
        Restrict analysis to these entries.

    Returns
    -------
    pandas.DataFrame
        Pair labels in kcal/mol. Induction combines both directions;
        dispersion includes exchange-dispersion. Records failing the SAPT
        component consistency check are skipped.

    Raises
    ------
    ValueError
        For missing F-SAPT data or an invalid partition.
    PartitionError
        If Psi4 partitioning fails and no rows survive.
    """
    from psi4.driver.procrouting.sapt.fsapt import run_fsapt_analysis

    if fragments is None:
        fragments = {entry.name: entry.attributes for entry in ds.iterate_entries(entry_names)}
    rows = []
    inconsistent, failed = 0, {}
    for entry_name, record in _complete_records(
        ds, specification_name, 2, entry_names
    ):
        molecule, properties = record.molecule, dict(record.properties)
        if "fsapt_ab_size" not in properties:
            raise ValueError(
                f"{specification_name!r} stored no F-SAPT data; use an F-SAPT "
                "method with FISAPT_FSAPT_FILEPATH='none'"
            )
        if callable(fragments):
            partition = fragments(molecule)
        else:
            partition = fragments.get(entry_name) or {}
        # psi4 modifies the dictionaries it is given, so pass copies.
        sides = []
        for key, atoms in zip(("fragments_a", "fragments_b"), molecule.fragments):
            side = {name: list(ids) for name, ids in partition.get(key, {}).items()}
            if "All" in side:
                raise ValueError(
                    f"{entry_name!r}: {key} has a fragment named 'All', which "
                    "psi4 uses for the total rows; rename it"
                )
            assigned = sorted(i for ids in side.values() for i in ids)
            if assigned != [int(i) + 1 for i in atoms]:
                raise ValueError(
                    f"{entry_name!r}: {key} must assign each atom of that monomer "
                    f"to exactly one fragment (1-based dimer indices), got {side}"
                )
            sides.append(side)
        properties["fsapt_ab_size"] = np.ravel(properties["fsapt_ab_size"])
        try:
            energies = run_fsapt_analysis(
                *sides,
                atomic_results=SimpleNamespace(
                    molecule=molecule, extras={"extra_properties": properties}
                ),
                print_output=False,
            )
        except Exception as error:  # psi4 raises plain Exceptions here
            failed[entry_name] = f"{type(error).__name__}: {error}"
            continue
        table = pd.DataFrame(energies)
        is_pair = (table["Frag1"] != "All") & (table["Frag2"] != "All")
        is_total = (table["Frag1"] == "All") & (table["Frag2"] == "All")
        if not _sums_to_sapt(table[is_total].iloc[0], properties):
            inconsistent += 1
            continue
        keep = is_pair | (is_total & (include_total and is_pair.sum() > 1))
        for pair in table[keep].to_dict("records"):
            rows.append(
                {
                    "entry_name": entry_name,
                    "spec_name": specification_name,
                    **_monomers(molecule),
                    "Frag1": pair["Frag1"],
                    "Frag2": pair["Frag2"],
                    "Frag1_indices": pair["Frag1_indices"],
                    "Frag2_indices": pair["Frag2_indices"],
                    "F-Electrostatics": pair["Elst"],
                    "F-Exchange": pair["Exch"],
                    "F-Induction": pair["IndAB"] + pair["IndBA"],
                    # Orbital dispersion (Disp) or a -D correction (EDisp); a
                    # method has one of them and psi4 reports the other as 0.
                    "F-Dispersion": pair["Disp"] + pair["EDisp"],
                    "F-Total": pair["Total"],
                }
            )
    if inconsistent:
        print(
            f"Skipped {inconsistent} records: fragment energies do not add up "
            "to the SAPT components"
        )
    if failed:
        entry_name, error = next(iter(failed.items()))
        message = (
            f"psi4 could not partition {len(failed)} records, such as "
            f"{entry_name!r}: {error}"
        )
        if not rows:
            raise PartitionError(message)
        print(f"Skipped: {message}")
    return _table(rows)


def _sums_to_sapt(total, properties: dict) -> bool:
    """Check each available component against the All/All value within 0.01 kcal/mol."""
    sums = {
        "elst": total["Elst"],
        "exch": total["Exch"],
        "ind": total["IndAB"] + total["IndBA"],
        "disp": total["Disp"] + total["EDisp"],
    }
    return all(
        abs(energy - properties[f"sapt {term} energy"] * HARTREE_TO_KCALMOL)
        < FSAPT_SUM_TOLERANCE
        for term, energy in sums.items()
        if properties.get(f"sapt {term} energy") is not None
    )


def split_by_entry(
    df: pd.DataFrame, test_fraction: float = 0.1, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return train and test frames grouped by entry name, targeting 10% test by
    default.
    """
    parts = splits.split(
        df, "entry", {"train": 1 - test_fraction, "test": test_fraction}, seed
    )
    return parts["train"], parts["test"]


def _check_not_open(caches: list[Path]) -> None:
    """Refuse to replace processed LMDB caches registered as open in this process."""
    lmdb_utils = sys.modules.get("apnet_pt.lmdb_utils")
    if lmdb_utils is None:
        return
    gc.collect()  # datasets that are already unreachable close themselves
    in_use = lmdb_utils.open_lmdb_paths() & {osp.abspath(p) for p in caches}
    if in_use:
        raise RuntimeError(
            f"a dataset still has {sorted(in_use)} open; delete the models and "
            "datasets that use it, or write to another root"
        )


def _write(frames, names, processed, root) -> list[Path]:
    """Stage nonempty frames in raw, replace their pickles and delete matching processed
    caches.
    """
    # Do every check first, so a rejected write leaves the old files alone.
    for frame, name in zip(frames, names):
        if frame.empty:
            raise ValueError(f"no rows to write to {name}")
    folder = Path(root) / "processed"
    caches = [path for pattern in processed for path in folder.glob(pattern)]
    _check_not_open(caches)
    raw = Path(root) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    paths = [raw / name for name in names]
    # The files are the only record of the split, so an interrupted write must
    # not damage them: replace them only once all of them are complete.
    partial = [path.with_suffix(".tmp") for path in paths]
    for frame, path in zip(frames, partial):
        # pandas 3 pickles its string dtype in a form pandas 2 cannot read, and
        # the training environment may have either, so store plain objects.
        strings = frame.select_dtypes("string").columns
        frame = frame.astype({column: object for column in strings})
        frame.columns = frame.columns.astype(object)
        frame.to_pickle(path)
    for frame, path, complete in zip(frames, paths, partial):
        complete.replace(path)
        print(f"Wrote {len(frame)} rows to {path}")
    for stale in caches:
        if stale.is_dir():
            shutil.rmtree(stale)
        else:
            stale.unlink()
    return paths


def _write_splits(kind, parts, processed, root) -> list[Path]:
    """Write supplied splits, rejecting omission of a split already on disk."""
    parts = {name: part for name, part in parts.items() if part is not None}
    dropped = [
        name
        for name in splits.SPLITS
        if name not in parts and _split_path(root, kind, name).exists()
    ]
    if dropped:
        raise ValueError(
            f"{root} already has {kind} for {dropped}, which this write leaves out; "
            "pass them too, or write to another root"
        )
    names = [_split_path(root, kind, name).name for name in parts]
    return _write(list(parts.values()), names, processed, root)


def _split_path(root: str | Path, kind: str, split: str) -> Path:
    """Construct the raw pickle path for a dataset kind and split name."""
    return Path(root) / "raw" / f"{kind}_qca_{split}.pkl"


def read_split(root: str | Path, kind: str = "dimers") -> splits.Splits:
    """Load existing split pickles into a name-to-frame mapping or raise
    FileNotFoundError if none exist.
    """
    paths = {name: _split_path(root, kind, name) for name in splits.SPLITS}
    parts = {name: pd.read_pickle(p) for name, p in paths.items() if p.exists()}
    if not parts:
        raise FileNotFoundError(f"no {kind} splits in {Path(root) / 'raw'}")
    return parts


def write_monomers(
    train: pd.DataFrame,
    root: str | Path,
    test: pd.DataFrame | None = None,
    val: pd.DataFrame | None = None,
) -> list[Path]:
    """Write one unsplit monomer pickle or a train/test set with optional validation.

    Returns the written paths under ``root/raw`` and invalidates matching
    processed graphs. Validation requires test. An existing split training
    file prevents switching to the unsplit layout in place.
    """
    if test is None and val is None:
        if _split_path(root, "monomers", "train").exists():
            raise ValueError(f"{root} holds split monomers; pass test= too")
        return _write([train], [MONOMER_FILE], ["data_spec_qca_*.pt"], root)
    if test is None:
        raise ValueError("val needs test too")
    parts = {"train": train, "val": val, "test": test}
    return _write_splits("monomers", parts, ["data_*_spec_qca_*.pt"], root)


def write_dimers(
    train: pd.DataFrame,
    test: pd.DataFrame,
    root: str | Path,
    val: pd.DataFrame | None = None,
) -> list[Path]:
    """Write nonempty SAPT splits, remove matching fused AP-Net2/3 caches and return the
    raw paths.
    """
    # "lmdb_ap3_fused*_spec_qca" would also match the F-SAPT caches.
    ap3_lmdb = [
        f"lmdb_ap3_fused{split}_spec_qca" for split in ("", "_train", "_val", "_test")
    ]
    return _write_splits(
        "dimers",
        {"train": train, "val": val, "test": test},
        [
            "dimer_ap2_fused*_spec_qca_*",
            "lmdb_ap2_fused*_spec_qca",
            "dimer_ap3_fused*_spec_qca_*",
            *ap3_lmdb,
        ],
        root,
    )


def write_fsapt_fragments(
    train: pd.DataFrame,
    test: pd.DataFrame,
    root: str | Path,
    val: pd.DataFrame | None = None,
) -> list[Path]:
    """Write fragment split pickles and invalidate matching AP-Net3 F-SAPT LMDB stores."""
    return _write_splits(
        "fsapt",
        {"train": train, "val": val, "test": test},
        ["lmdb_ap3_fused_fsapt*_spec_qca"],
        root,
    )


def _write_store(
    folder: Path, format_name: str, arrays: dict[str, np.ndarray], **extra
) -> Path:
    """Replace NumPy arrays and publish their sizes and SHA-256 digests in the manifest
    last.
    """
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    manifest_path.unlink(missing_ok=True)
    files = {}
    for name, array in arrays.items():
        # Replace, never overwrite: another process may have the file mapped.
        path = folder / f"{name}.npy"
        temporary = folder / f"{name}.npy.tmp"
        with temporary.open("wb") as stream:
            np.save(stream, array)
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        files[name] = {"bytes": temporary.stat().st_size, "sha256": digest}
        temporary.replace(path)
    records = len(arrays["natoms"])
    manifest = {
        "format": format_name,
        "split": folder.name,
        "records": records,
        "files": files,
        **extra,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {records} rows to {folder}")
    return folder


def _cotrain_parts(train, test, val, root) -> dict[str, pd.DataFrame]:
    """Validate nonempty train and test frames and prevent dropping an existing
    validation split.
    """
    parts = {"train": train, "test": test}
    if val is not None:
        parts["val"] = val
    elif (Path(root) / "val").exists():
        raise ValueError(
            f"{root} already has a val split, which this write leaves out; pass it "
            "too, or write to another root"
        )
    for name, df in parts.items():
        if df.empty:
            raise ValueError(f"no rows to write to {name}")
    return parts


def write_cotrain_dimers(
    train: pd.DataFrame,
    test: pd.DataFrame,
    root: str | Path,
    val: pd.DataFrame | None = None,
) -> list[Path]:
    """Write compact dimer stores and return the split directories.

    Each record packs atoms of A before B. Float64 targets contain only
    electrostatics, exchange, induction and dispersion in that order, not
    the total. Coordinates and targets are copied without unit conversion.
    """
    folders = []
    for name, df in _cotrain_parts(train, test, val, root).items():
        natoms = np.array([df["ZA"].map(len), df["ZB"].map(len)], dtype=np.int64).T
        monomers = [
            (row[f"Z{label}"], row[f"R{label}"])
            for row in df[["ZA", "RA", "ZB", "RB"]].to_dict("records")
            for label in "AB"
        ]
        arrays = {
            "atom_offsets": np.concatenate([[0], natoms.sum(axis=1).cumsum()]),
            "natoms": natoms,
            "charges": df[["TQA", "TQB"]].to_numpy(dtype=np.int64),
            "z": np.concatenate([z for z, _ in monomers]).astype(np.int64),
            "R": np.concatenate([r for _, r in monomers]).astype(np.float64),
            "targets": df[COMPONENT_COLUMNS].to_numpy(dtype=np.float64),
        }
        folders.append(_write_store(Path(root) / name, COTRAIN_DIMERS, arrays))
    return folders


def fit_reference(df: pd.DataFrame) -> dict[str, dict[int, float]]:
    """Fit additive elemental energy baselines separately by specification.

    Rows with missing energies are excluded. Return a nested dictionary
    keyed by specification then atomic number, in the input energy units.
    Rank-deficient compositions issue a warning but still return the
    least-squares solution. Fit on training rows only.
    """
    eps = {}
    for name, rows in df[df["energy"].notna()].groupby("spec_name"):
        elements = np.unique(np.concatenate(list(rows["Z"])))
        counts = np.array([(z[:, None] == elements).sum(axis=0) for z in rows["Z"]])
        fit, _, rank, _ = np.linalg.lstsq(
            counts, rows["energy"].to_numpy(float), rcond=None
        )
        if rank < len(elements):
            warnings.warn(
                f"{name!r}: {len(elements)} elements but only {rank} independent "
                "formulas, so the reference energies are arbitrary and total "
                "energies of other formulas will be far off. Add other molecules, "
                "or pass eps",
                stacklevel=3,
            )
        eps[name] = dict(zip(elements.tolist(), fit.tolist()))
    return eps


def write_cotrain_energies(
    train: pd.DataFrame,
    test: pd.DataFrame,
    root: str | Path,
    val: pd.DataFrame | None = None,
    eps: dict[str, dict[int, float]] | None = None,
) -> list[Path]:
    """Write compact total-energy stores and a shared ``reference.json``.

    ``eps`` maps specification names to elemental reference energies.
    When omitted, only training data are fitted. Missing element coverage
    raises ValueError before writing. Raw energies are stored unchanged;
    dipoles are marked usable only for neutral records without NaNs.
    Returns the split directories, not the reference path.
    """
    parts = _cotrain_parts(train, test, val, root)
    eps = fit_reference(train) if eps is None else eps
    for name, df in parts.items():
        for spec, rows in df.groupby("spec_name"):
            known = [int(z) for z in eps.get(spec, {})]
            unknown = np.setdiff1d(np.concatenate(list(rows["Z"])), known)
            if len(unknown):
                raise ValueError(
                    f"{name} has elements {unknown.tolist()} without a reference "
                    f"energy for {spec!r}; add them to train or pass eps"
                )
    folders = []
    for name, df in parts.items():
        natoms = df["Z"].map(len).to_numpy(np.int64)
        dipole = np.stack(list(df["dipole"])).astype(np.float64)
        groups = sorted(set(df["spec_name"]))
        arrays = {
            "atom_offsets": np.concatenate([[0], natoms.cumsum()]),
            "natoms": natoms,
            "charge": df["TQ"].to_numpy(np.int64),
            "multiplicity": df["molecular_multiplicity"].to_numpy(np.int64),
            "z": np.concatenate(list(df["Z"])).astype(np.int64),
            "R": np.concatenate(list(df["R"])).astype(np.float64),
            "energy": df["energy"].to_numpy(np.float64),
            "forces": np.concatenate(list(df["forces"])).astype(np.float64),
            "dipole": dipole,
            # The dipole of a charged structure depends on the origin.
            "has_dipole": (df["TQ"] == 0).to_numpy() & ~np.isnan(dipole).any(axis=1),
            "group_idx": np.searchsorted(groups, df["spec_name"].to_numpy(str)),
            "subset_idx": np.zeros(len(df), dtype=np.int64),
        }
        folders.append(
            _write_store(
                Path(root) / name, COTRAIN_ENERGIES, arrays, groups=groups, subsets=["all"]
            )
        )
    reference = {"key": "spec_name", "eps": eps}
    (Path(root) / REFERENCE_FILE).write_text(json.dumps(reference, indent=2))
    return folders

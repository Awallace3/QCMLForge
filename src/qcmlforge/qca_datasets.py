"""Submit QCArchive examples and collect records already marked complete.

The example functions create or reuse named datasets, add entries and
specifications, **submit calculations**, print status and read results.
They do not wait for completion. A first call can return an empty table.
Pass a ``tag`` served by your compute manager. Use ``qcmlforge.qca_training``
instead to read existing records without submitting work.

SAPT and QM/MM examples default to upstream Psi4. Setting
``upstream_psi4=False`` requests a cuEST-enabled build and, for SAPT,
additional nonstandard options.
"""

import json
import os
from pathlib import Path
from typing import Iterable, Union

import numpy as np
import pandas as pd
from qcportal import PortalClient
from qcportal.manybody import ManybodyDatasetNewEntry, ManybodySpecification
from qcportal.molecules import Molecule
from qcportal.singlepoint import QCSpecification, SinglepointDatasetNewEntry

HARTREE_TO_KCALMOL = 627.5094737775374
TIP3P_CHARGES = {"O": -0.834, "H": 0.417}


def get_client(
    address: str | None = None,
    username: str | None = None,
    password: str | None = None,
    verify: bool = False,
) -> PortalClient:
    """Connect to QCFractal with the startup message disabled.

    Explicit nonempty arguments override ``QCF_URL``, ``QCF_USERNAME``
    and ``QCF_PASSWORD``. The address defaults to ``http://localhost:7777``.
    TLS certificate verification is off by default; pass ``verify=True``
    for a server with a trusted HTTPS certificate.
    """
    return PortalClient(
        address or os.environ.get("QCF_URL", "http://localhost:7777"),
        username=username or os.environ.get("QCF_USERNAME"),
        password=password or os.environ.get("QCF_PASSWORD"),
        verify=verify,
        show_motd=False,
    )


def dft_singlepoint_example(
    client: PortalClient,
    dataset_name: str = "Example: PBE0 energy and gradient (S22)",
    basis: str = "aug-cc-pvdz",
    tag: str = "*",
) -> pd.DataFrame:
    """Submit PBE0 energy and gradient specifications for water dimer and benzene.

    The returned DataFrame has one row per completed record. Energies
    are in hartree, gradients are ``(n, 3)`` in hartree/bohr for gradient
    records, and available MBIS charges are flattened in atom order.
    """
    # 1. Dataset and entries.
    ds = client.add_dataset(
        "singlepoint",
        dataset_name,
        "S22 water dimer and benzene",
        existing_ok=True,
    )
    ds.add_entries(
        [
            SinglepointDatasetNewEntry(
                name=name,
                molecule=Molecule.from_data(GEOMETRIES[name], dtype="psi4"),
            )
            for name in ["water_dimer", "benzene"]
        ]
    )

    # 2. Specifications: dataset 351's PBE0 energy spec with MBIS charges,
    #    plus a gradient spec with the same SCF settings and no MBIS requests.
    scf_keywords = {
        "guess": "sad",
        "scf_type": "df",
        "d_convergence": 8,
        "e_convergence": 10,
        "dft_radial_points": 99,
        "dft_spherical_points": 590,
    }
    mbis_keywords = {
        "scf_properties": ["mbis_charges", "MBIS_VOLUME_RATIOS"],
        "mbis_maxiter": 1500,
        "mbis_d_convergence": 9,
        "mbis_radial_points": 99,
        "mbis_spherical_points": 590,
    }
    specs = {
        f"pbe0/{basis} MBIS": QCSpecification(
            program="psi4",
            driver="energy",
            method="pbe0",
            basis=basis,
            keywords={**scf_keywords, **mbis_keywords},
            protocols={"native_files": "all"},
        ),
        f"pbe0/{basis} grad": QCSpecification(
            program="psi4",
            driver="gradient",
            method="pbe0",
            basis=basis,
            keywords=scf_keywords,
        ),
    }
    for spec_name, spec in specs.items():
        ds.add_specification(spec_name, spec)

    # 3. Submit every (entry, specification) pair to compute managers that
    #    serve `tag`, then check progress.
    ds.submit(specification_names=list(specs), tag=tag)
    print(ds.status_table())

    # 4. Records run asynchronously on the compute managers. Re-run
    #    `ds.status_table()` until every row is complete (or errored), then
    #    call this function again; only finished records are collected below.

    # 5. Collect finished records.
    rows = []
    for entry_name, spec_name, record in ds.iterate_records(
        specification_names=list(specs), status="complete"
    ):
        props = record.properties
        gradient = None
        if record.specification.driver == "gradient":
            gradient = np.asarray(record.return_result).reshape(-1, 3)
        charges = props.get("mbis charges")
        rows.append(
            {
                "entry": entry_name,
                "specification": spec_name,
                "natoms": len(record.molecule.symbols),
                "energy": props["return_energy"],
                "gradient": gradient,
                "mbis_charges": None if charges is None else np.ravel(charges),
            }
        )
    return pd.DataFrame(rows)


def saptdft_singlepoint_example(
    client: PortalClient,
    dataset_name: str = "Example: SAPT(PBE0) (S22)",
    basis: str = "aug-cc-pv(d+d)z",
    upstream_psi4: bool = True,
    tag: str = "*",
) -> pd.DataFrame:
    """Submit SAPT(PBE0) calculations for the S22 water and ammonia dimers.

    Returns completed total, electrostatic, exchange, induction and dispersion
    energies in kcal/mol plus the two GRAC shifts as stored, if available.
    The non-upstream route requests D4(I), cuEST and CPKS induction.
    """
    # 1. Dataset and entries. Fragments come from the "--" separators.
    ds = client.add_dataset(
        "singlepoint",
        dataset_name,
        "S22 water and ammonia dimers",
        existing_ok=True,
    )
    ds.add_entries(
        [
            SinglepointDatasetNewEntry(
                name=name,
                molecule=Molecule.from_data(GEOMETRIES[name], dtype="psi4"),
            )
            for name in ["water_dimer", "ammonia_dimer"]
        ]
    )

    # 2. Specification: dataset 345's settings. psi4 picks the matching -RI
    #    fitting basis for the dispersion terms on its own.
    keywords = {
        "guess": "SAD",
        "MAXITER": 500,
        "mp2_type": "df",
        "scf_type": "df",
        "freeze_core": "true",
        "SAPT_DFT_DO_DHF": True,
        "SAPT_DFT_FUNCTIONAL": "PBE0",
        "FISAPT_FSAPT_FILEPATH": "none",
        "SAPT_DFT_GRAC_COMPUTE": "ITERATIVE",
    }
    method, spec_name = "sapt(dft)", f"saptdft_dhf/{basis}"
    if not upstream_psi4:
        keywords |= {
            "USE_CUEST": True,
            "SAPT_DFT_DO_FSAPT": "NONE",
            "SAPT_DFT_USE_EINSUMS": True,
            "SAPT_DFT_INDUCTION_TYPE": "CPKS",
        }
        method, spec_name = "sapt(dft)-d4(i)", f"saptdft_d4i_dhf_cpks_ind_cuest/{basis}"
    ds.add_specification(
        spec_name,
        QCSpecification(
            program="psi4",
            driver="energy",
            method=method,
            basis=basis,
            keywords=keywords,
            protocols={"native_files": "all"},
        ),
    )

    # 3. Submit and check progress.
    ds.submit(specification_names=[spec_name], tag=tag)
    print(ds.status_table())

    # 4. Records run asynchronously on the compute managers. Re-run
    #    `ds.status_table()` until every row is complete (or errored), then
    #    call this function again; only finished records are collected below.

    # 5. Collect finished records. psi4 stores SAPT terms in Eh as qcvars.
    rows = []
    for entry_name, spec_name, record in ds.iterate_records(
        specification_names=[spec_name], status="complete"
    ):
        props = record.properties
        row = {"entry": entry_name, "specification": spec_name}
        for term in ("total", "elst", "exch", "ind", "disp"):
            row[term] = props[f"sapt {term} energy"] * HARTREE_TO_KCALMOL
        row["grac_shift_a"] = props.get("sapt dft grac shift a")
        row["grac_shift_b"] = props.get("sapt dft grac shift b")
        rows.append(row)
    return pd.DataFrame(rows)


def mbis_monomer_example(
    client: PortalClient,
    dataset_name: str = "Example: HF MBIS multipoles (monomers)",
    basis: str = "aug-cc-pv(d+d)z",
    tag: str = "*",
) -> pd.DataFrame:
    """Submit HF/MBIS for benzene and isolated fragments of the example dimers.

    Returns a table of completed energies in hartree and flattened atomic
    charges, not the full multipole table. Use ``qca_training.mbis_monomers``
    on the dataset for dipoles and quadrupoles.
    """
    # 1. Dataset and entries: benzene and each monomer of the example dimers.
    ds = client.add_dataset(
        "singlepoint",
        dataset_name,
        "Benzene and the monomers of the example dimers",
        existing_ok=True,
    )
    entries = {"benzene": Molecule.from_data(GEOMETRIES["benzene"], dtype="psi4")}
    for name in ("water_dimer", "ammonia_dimer", *FSAPT_FRAGMENTS):
        dimer = Molecule.from_data(GEOMETRIES[name], dtype="psi4")
        for i, label in enumerate("AB"):
            entries[f"{name}-{label}"] = dimer.get_fragment(i)
    ds.add_entries(
        [
            SinglepointDatasetNewEntry(name=name, molecule=molecule)
            for name, molecule in entries.items()
        ]
    )

    # 2. Specification.
    spec_name = f"hf/{basis} MBIS"
    ds.add_specification(
        spec_name,
        QCSpecification(
            program="psi4",
            driver="energy",
            method="hf",
            basis=basis,
            keywords={
                "guess": "sad",
                "scf_type": "df",
                "d_convergence": 8,
                "scf_properties": ["mbis_charges", "MBIS_VOLUME_RATIOS"],
                "mbis_maxiter": 1500,
                "mbis_d_convergence": 9,
            },
        ),
    )

    # 3. Submit and check progress; re-run to collect, as in the examples above.
    ds.submit(specification_names=[spec_name], tag=tag)
    print(ds.status_table())

    # 4. Collect finished records.
    return pd.DataFrame(
        [
            {
                "entry": entry_name,
                "specification": spec_name,
                "natoms": len(record.molecule.symbols),
                "energy": record.properties["return_energy"],
                "mbis_charges": np.ravel(record.properties["mbis charges"]),
            }
            for entry_name, spec_name, record in ds.iterate_records(
                specification_names=[spec_name], status="complete"
            )
        ]
    )


def fsapt_example(
    client: PortalClient,
    dataset_name: str = "Example: F-SAPT0 (ethanol dimers)",
    basis: str = "jun-cc-pv(d+d)z",
    tag: str = "*",
) -> pd.DataFrame:
    """Submit FISAPT0 with named fragment partitions attached as entry attributes.

    Returns a DataFrame of completed **dimer** totals and SAPT components
    in kcal/mol. Use ``qca_training.fsapt_fragments`` for group-pair rows.
    """
    # 1. Dataset and entries. Fragment atoms count from 1 over the whole dimer.
    ds = client.add_dataset(
        "singlepoint",
        dataset_name,
        "Ethanol with water and with methylamine",
        existing_ok=True,
    )
    ds.add_entries(
        [
            SinglepointDatasetNewEntry(
                name=name,
                molecule=Molecule.from_data(GEOMETRIES[name], dtype="psi4"),
                attributes=fragments,
            )
            for name, fragments in FSAPT_FRAGMENTS.items()
        ]
    )

    # 2. Specification.
    spec_name = f"fisapt0/{basis}"
    ds.add_specification(
        spec_name,
        QCSpecification(
            program="psi4",
            driver="energy",
            method="fisapt0",
            basis=basis,
            keywords={
                "guess": "sad",
                "scf_type": "df",
                "freeze_core": "true",
                "FISAPT_FSAPT_FILEPATH": "none",
            },
        ),
    )

    # 3. Submit and check progress; re-run to collect, as in the examples above.
    ds.submit(specification_names=[spec_name], tag=tag)
    print(ds.status_table())

    # 4. Collect the whole-dimer components of finished records.
    return pd.DataFrame(
        [
            {
                "entry": entry_name,
                "specification": spec_name,
                **{
                    term: record.properties[f"sapt {term} energy"]
                    * HARTREE_TO_KCALMOL
                    for term in ("total", "elst", "exch", "ind", "disp")
                },
            }
            for entry_name, spec_name, record in ds.iterate_records(
                specification_names=[spec_name], status="complete"
            )
        ]
    )


def manybody_ie_example(
    client: PortalClient,
    dataset_name: str = "Example: wB97M-V CP interaction energies (S22)",
    basis: str = "def2-TZVPD",
    tag: str = "*",
) -> pd.DataFrame:
    """Submit counterpoise-corrected wB97M-V calculations for water and ammonia dimers.

    The many-body specification uses the same level for monomers and
    dimers. Completed records give ``entry``, ``specification`` and
    ``cp_ie`` (interaction energy in kcal/mol).
    """
    # 1. Dataset and entries: the S22 water and ammonia dimers. (wB97M-V's
    #    VV10 term makes even an STO-3G benzene dimer take minutes per core.)
    ds = client.add_dataset(
        "manybody",
        dataset_name,
        "S22 water and ammonia dimers",
        existing_ok=True,
    )
    ds.add_entries(
        [
            ManybodyDatasetNewEntry(
                name=name,
                initial_molecule=Molecule.from_data(GEOMETRIES[name], dtype="psi4"),
            )
            for name in ["water_dimer", "ammonia_dimer"]
        ]
    )

    # 2. Specification: dataset 218's `cp-sad` spec. The same level serves
    #    the 1-body (monomer) and 2-body (dimer) calculations. Its SAPGAU-guess
    #    twin errored on 181 of 528 dimers, hence guess SAD.
    level = QCSpecification(
        program="psi4",
        driver="energy",
        method="wb97m-v",
        basis=basis,
        keywords={
            "guess": "SAD",
            "MAXITER": 500,
            "mp2_type": "df",
            "scf_type": "df",
            "freeze_core": "true",
        },
        protocols={"stdout": False},
    )
    spec_name = f"psi4/wB97M-V/{basis}/CP"
    ds.add_specification(
        spec_name,
        ManybodySpecification(
            program="qcmanybody",
            levels={1: level, 2: level},
            bsse_correction=["cp"],
            keywords={"return_total_data": False},
        ),
    )

    # 3. Submit and check progress.
    ds.submit(specification_names=[spec_name], tag=tag)
    print(ds.status_table())

    # 4. Records run asynchronously on the compute managers. Re-run
    #    `ds.status_table()` until every row is complete (or errored), then
    #    call this function again; only finished records are collected below.

    # 5. Collect finished records.
    rows = []
    for entry_name, spec_name, record in ds.iterate_records(
        specification_names=[spec_name], status="complete"
    ):
        results = record.properties["results"]
        rows.append(
            {
                "entry": entry_name,
                "specification": spec_name,
                "cp_ie": results["cp_corrected_interaction_energy"]
                * HARTREE_TO_KCALMOL,
            }
        )
    return pd.DataFrame(rows)


def qmmm_example(
    client: PortalClient,
    systems: dict | None = None,
    dataset_name: str = "Example: QM/MM B3LYP interaction energies (S22)",
    basis: str = "aug-cc-pvdz",
    upstream_psi4: bool = True,
    tag: str = "*",
) -> pd.DataFrame:
    """Submit B3LYP single points for complex and counterpoise monomer roles.

    ``systems`` maps system names to ``cx``, ``lig`` and ``prot`` pairs
    of molecule and external field. Field rows contain charge and three
    coordinates in bohr. The default examples apply water point charges
    to the complex and protein roles only.

    Returns
    -------
    pandas.DataFrame
        Systems with all three completed roles. Role energies are in
        hartree; ``ie`` is complex minus ligand minus protein in kcal/mol.
    """
    # 1. Dataset and entries. The MM field belongs to the protein, so it is
    #    applied to cx and prot but not to lig. psi4's QCSchema runner passes
    #    `function_kwargs` to psi4.energy(), so the field rides in each entry's
    #    additional keywords.
    if systems is None:
        systems = {}
        for name in ("water_dimer", "benzene_dimer"):
            dimer = Molecule.from_data(GEOMETRIES[name], dtype="psi4")
            mm = Molecule.from_data(GEOMETRIES[f"mm_water_{name}"], dtype="psi4")
            field = [
                [TIP3P_CHARGES[symbol], *xyz]
                for symbol, xyz in zip(mm.symbols, mm.geometry.tolist())
            ]  # Molecule geometry is already in bohr
            # Ghost a fragment by masking `real`; atom order and the fixed
            # frame stay identical to the complex, so the MM charges line up.
            # (qcportal >= 0.6x models are pydantic 2; 0.59's are pydantic 1.)
            data = dimer.model_dump() if hasattr(dimer, "model_dump") else dimer.dict()
            in_a = np.isin(np.arange(len(dimer.symbols)), dimer.fragments[0])
            ghosted = {
                role: Molecule(**{**data, "real": real.tolist()})
                for role, real in (("lig", in_a), ("prot", ~in_a))
            }
            systems[name] = {
                "cx": (dimer, field),
                "lig": (ghosted["lig"], None),
                "prot": (ghosted["prot"], field),
            }
    ds = client.add_dataset(
        "singlepoint",
        dataset_name,
        "QM/MM complexes with ghost-atom counterpoise roles and MM charges.",
        existing_ok=True,
    )
    entries = []
    for system, roles in systems.items():
        for role, (molecule, field) in roles.items():
            keywords = {}
            if field:
                keywords = {"function_kwargs": {"external_potentials": {"B": field}}}
            entries.append(
                SinglepointDatasetNewEntry(
                    name=f"{system}-{role}",
                    molecule=molecule,
                    additional_keywords=keywords,
                    attributes={"system": system, "role": role},
                )
            )
    ds.add_entries(entries)

    # 2. Specification: the SPARCLE-QC psi4 inputs' settings.
    keywords = {"freeze_core": "true", "scf_type": "df"}
    spec_name = f"b3lyp/{basis}/qmmm"
    if not upstream_psi4:
        keywords["USE_CUEST"] = True
        spec_name += "/cuest"
    ds.add_specification(
        spec_name,
        QCSpecification(
            program="psi4",
            driver="energy",
            method="b3lyp",
            basis=basis,
            keywords=keywords,
        ),
    )

    # 3. Submit and check progress.
    ds.submit(specification_names=[spec_name], tag=tag)
    print(ds.status_table())

    # 4. Records run asynchronously on the compute managers. Re-run
    #    `ds.status_table()` until every row is complete (or errored), then
    #    call this function again; only finished records are collected below.

    # 5. Collect finished records into one row per system with all three.
    df = pd.DataFrame(
        [
            {
                "system": name.rsplit("-", 1)[0],
                "role": name.rsplit("-", 1)[1],
                "E": record.properties["return_energy"],
            }
            for name, _, record in ds.iterate_records(
                specification_names=[spec_name], status="complete"
            )
        ],
        columns=["system", "role", "E"],
    )
    df = (
        df.pivot(index="system", columns="role", values="E")
        .reindex(columns=["cx", "lig", "prot"])
        .dropna()
    )
    df["ie"] = (df["cx"] - df["lig"] - df["prot"]) * HARTREE_TO_KCALMOL
    return df.reset_index()


def cdk2_qmmm_example(
    client: PortalClient,
    system_dirs: Iterable[Union[str, Path]],
    dataset_name: str = "Example: CDK2 QM/MM B3LYP/aDZ (1-residue QM)",
    basis: str = "aug-cc-pvdz",
    upstream_psi4: bool = True,
    tag: str = "*",
) -> pd.DataFrame:
    """Submit :func:`qmmm_example` systems from CDK2 directories.

    Each ``qca.json`` supplies ``meta.name`` and the molecule and
    ``external_potential`` for roles ``cx``, ``lig`` and ``prot``.
    Duplicate system names keep the last directory's data.
    """
    systems = {}
    for system_dir in system_dirs:
        record = json.loads((Path(system_dir) / "qca.json").read_text())
        systems[record["meta"]["name"]] = {
            role: (
                Molecule(**record[role]["molecule"]),
                record[role]["external_potential"],
            )
            for role in ("cx", "lig", "prot")
        }
    return qmmm_example(
        client,
        systems,
        dataset_name=dataset_name,
        basis=basis,
        upstream_psi4=upstream_psi4,
        tag=tag,
    )


# F-SAPT partitions of the ethanol dimers, stored as entry attributes. Cuts go
# through C-C and C-N single bonds.
FSAPT_FRAGMENTS = {
    "ethanol_water": {
        "fragments_a": {"Methyl": [1, 4, 5, 6], "CH2OH": [2, 3, 7, 8, 9]},
        "fragments_b": {"Water": [10, 11, 12]},
    },
    "ethanol_methylamine": {
        "fragments_a": {"Methyl": [1, 4, 5, 6], "CH2OH": [2, 3, 7, 8, 9]},
        "fragments_b": {"Methyl": [10, 12, 13, 14], "NH2": [11, 15, 16]},
    },
}

# Geometries (angstrom): S22 dimers from psi4's S22 database; benzene is
# fragment A of the benzene dimer. Each mm_water_* is a TIP3P-charged water
# next to fragment B of that dimer (O 2.7 A from its nearest QM atom). The
# ethanol dimers are optimized at HF/6-31G*.
# no_com/no_reorient keep the frame fixed so the MM charges stay put.
GEOMETRIES = {
    "water_dimer": """
0 1
O  -1.551007  -0.114520   0.000000
H  -1.934259   0.762503   0.000000
H  -0.599677   0.040712   0.000000
--
0 1
O   1.350625   0.111469   0.000000
H   1.680398  -0.373741  -0.758561
H   1.680398  -0.373741   0.758561
units angstrom
no_com
no_reorient
""",
    "ammonia_dimer": """
0 1
N  -1.578718  -0.046611   0.000000
H  -2.158621   0.136396  -0.809565
H  -2.158621   0.136396   0.809565
H  -0.849471   0.658193   0.000000
--
0 1
N   1.578718   0.046611   0.000000
H   2.158621  -0.136396  -0.809565
H   0.849471  -0.658193   0.000000
H   2.158621  -0.136396   0.809565
units angstrom
no_com
no_reorient
""",
    "benzene": """
0 1
C    -1.0478252   -1.4216736    0.0000000
C    -1.4545034   -0.8554459    1.2062048
C    -1.4545034   -0.8554459   -1.2062048
C    -2.2667970    0.2771610    1.2069539
C    -2.6714781    0.8450211    0.0000000
C    -2.2667970    0.2771610   -1.2069539
H    -1.1338534   -1.2920593   -2.1423150
H    -2.5824943    0.7163066   -2.1437977
H    -3.3030422    1.7232700    0.0000000
H    -2.5824943    0.7163066    2.1437977
H    -1.1338534   -1.2920593    2.1423150
H    -0.4060253   -2.2919049    0.0000000
units angstrom
no_com
no_reorient
""",
    "benzene_dimer": """
0 1
C    -1.0478252   -1.4216736    0.0000000
C    -1.4545034   -0.8554459    1.2062048
C    -1.4545034   -0.8554459   -1.2062048
C    -2.2667970    0.2771610    1.2069539
C    -2.6714781    0.8450211    0.0000000
C    -2.2667970    0.2771610   -1.2069539
H    -1.1338534   -1.2920593   -2.1423150
H    -2.5824943    0.7163066   -2.1437977
H    -3.3030422    1.7232700    0.0000000
H    -2.5824943    0.7163066    2.1437977
H    -1.1338534   -1.2920593    2.1423150
H    -0.4060253   -2.2919049    0.0000000
--
0 1
C     1.0478252    1.4216736    0.0000000
C     1.4545034    0.8554459   -1.2062048
C     1.4545034    0.8554459    1.2062048
C     2.2667970   -0.2771610   -1.2069539
C     2.6714781   -0.8450211    0.0000000
C     2.2667970   -0.2771610    1.2069539
H     0.4060253    2.2919049    0.0000000
H     1.1338534    1.2920593    2.1423150
H     2.5824943   -0.7163066    2.1437977
H     3.3030422   -1.7232700    0.0000000
H     2.5824943   -0.7163066   -2.1437977
H     1.1338534    1.2920593   -2.1423150
units angstrom
no_com
no_reorient
""",
    "ethanol_water": """
0 1
C  -1.238879  -0.402956   0.000000
C   0.004315   0.465432   0.000000
O   1.126905  -0.370167   0.000000
H  -2.136659   0.208195   0.000000
H  -1.253392  -1.039180   0.878278
H  -1.253392  -1.039180  -0.878278
H   0.003224   1.112572   0.876468
H   0.003224   1.112572  -0.876468
H   1.917307   0.157767   0.000000
--
0 1
O   3.776803   0.995457   0.000000
H   4.250272   0.674744   0.756386
H   4.250272   0.674744  -0.756386
units angstrom
no_com
no_reorient
""",
    "ethanol_methylamine": """
0 1
C  -1.260361  -0.332562  -0.014240
C   0.064426   0.404285   0.045616
O   1.088558  -0.498215  -0.245603
H  -2.087231   0.336155   0.207356
H  -1.270476  -1.145335   0.703924
H  -1.411025  -0.753746  -1.002327
H   0.197819   0.839846   1.036536
H   0.057756   1.230189  -0.666428
H   1.929631  -0.046756  -0.209575
--
0 1
C   4.349280   0.404755   1.248194
N   3.783332   0.796758  -0.036923
H   5.400036   0.663595   1.367804
H   4.245511  -0.666234   1.369599
H   3.789663   0.881428   2.043703
H   4.288259   0.368316  -0.789146
H   3.854821   1.787522  -0.168488
units angstrom
no_com
no_reorient
""",
    "mm_water_water_dimer": """
0 1
O   4.200625   0.111469   0.000000
H   4.530398  -0.373741  -0.758561
H   4.530398  -0.373741   0.758561
units angstrom
no_com
no_reorient
""",
    "mm_water_benzene_dimer": """
0 1
O   4.542696   2.211068   0.000000
H   3.764644   1.653514   0.000000
H   5.277513   1.597655   0.000000
units angstrom
no_com
no_reorient
""",
}

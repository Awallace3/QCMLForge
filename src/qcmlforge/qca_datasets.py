"""Worked QCArchive dataset examples on small S22 dimers.

Each ``*_example`` function runs the whole lifecycle against a QCFractal
server: create the dataset, add entries and specifications, submit, print
``ds.status_table()``, then collect finished records into a DataFrame.
Re-running a function is safe: existing entries, specifications and records
are reused, so call it again once the compute managers finish to fill the
DataFrame.

The systems are deliberately tiny (S22 water, ammonia and benzene dimers);
the specifications are the point. Their keywords are copied from the group's
production datasets on the QCArchive server (ds5):

======================  ==============================================  =====
Example                 Source dataset (spec)                           ID
======================  ==============================================  =====
DFT energy/gradient     SPICE dipeptides conformers HF/MBIS v1          351
SAPT(DFT)               pdb13k SAPT(PBE0)-D4(I) dHF-ind                 345
Supermolecular IE       LoS-II-dimer-IE-s66x8 (``cp-sad``)              218
QM/MM IE                SPARCLE-QC CDK2 settings (B3LYP/aug-cc-pVDZ)
======================  ==============================================  =====

Every example takes ``basis`` so a test can run the same specification at
STO-3G. SAPT and QM/MM default to ``upstream_psi4=True``, which stock
conda-forge psi4 runs. ``upstream_psi4=False`` adds cuEST and the SAPT
keywords of the production datasets; it needs psi4 built from the
``saptdft_cuest`` branch of github.com/Awallace3/psi4 on a GPU manager.
Specification names carry the basis and that choice, so differing settings
never share a name.

Example
-------
>>> from qcmlforge import qca_datasets as qd
>>> client = qd.get_client()  # QCF_URL, QCF_USERNAME, QCF_PASSWORD
>>> df = qd.dft_singlepoint_example(client, tag="free")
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
    """Connect to a QCFractal server, defaulting to the ``QCF_*`` environment.

    ds5 serves on its own ``127.0.0.1:7777``; reach it with
    ``ssh -N -L 127.0.0.1:7777:127.0.0.1:7777 ds5``.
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
    """PBE0 energy (with MBIS charges) and gradient for a water dimer and a
    benzene.

    Returns one row per finished record: energy (Eh), gradient (Eh/bohr,
    ``(natom, 3)``) for the gradient spec, MBIS charges for the energy spec.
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
    """SAPT(PBE0) components (kcal/mol) for the S22 water and ammonia dimers.

    GRAC shifts are computed on the fly (``SAPT_DFT_GRAC_COMPUTE``), so each
    record also runs the cation of each monomer. The default runs plain
    SAPT(PBE0) on stock conda-forge psi4. ``upstream_psi4=False`` runs
    SAPT(PBE0)-D4(I) with CPKS induction through cuEST, as in dataset 345;
    it needs the ``saptdft_cuest`` psi4 build on a GPU manager.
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


def manybody_ie_example(
    client: PortalClient,
    dataset_name: str = "Example: wB97M-V CP interaction energies (S22)",
    basis: str = "def2-TZVPD",
    tag: str = "*",
) -> pd.DataFrame:
    """Counterpoise-corrected wB97M-V interaction energies via qcmanybody.

    qcmanybody fans each dimer out into monomer-in-dimer-basis and dimer
    singlepoints and assembles the interaction energy server-side.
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
    """QM/MM interaction energies, IE = E(cx) - E(lig) - E(prot), in an MM
    point-charge field.

    By default the QM region is an S22 dimer (water or benzene; fragment A
    plays the ligand, B the protein) and the MM region is one TIP3P water
    next to B. ``systems`` maps a system name to its three roles,
    ``{"cx" | "lig" | "prot": (Molecule, field)}``, where ``field`` is a list
    of ``[q, x, y, z]`` rows in bohr or None; see `cdk2_qmmm_example`. All
    three roles share the complex geometry, and ghost atoms give each the
    full counterpoise basis. ``upstream_psi4=False`` runs the J/K builds on
    the GPU through cuEST (the ``saptdft_cuest`` psi4 build).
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
    """`qmmm_example` on CDK2 protein-ligand systems from SPARCLE-QC.

    Pass SPARCLE-QC system directories holding ``qca.json`` (meta plus
    ``cx``/``lig``/``prot`` QCSchema molecules and their BRC-embedded MM
    charges as ``[q, x, y, z]`` rows in bohr). The example systems use a
    1.8 A QM cutoff, so the QM protein is one residue (GLU 83 plus caps,
    17 atoms) and the rest of the protein is MM point charges.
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


# Geometries (angstrom): S22 dimers from psi4's S22 database; benzene is
# fragment A of the benzene dimer. Each mm_water_* is a TIP3P-charged water
# next to fragment B of that dimer (O 2.7 A from its nearest QM atom).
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

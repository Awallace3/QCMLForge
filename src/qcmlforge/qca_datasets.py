"""Worked QCArchive dataset examples, two entries each.

Each ``*_example`` function runs the whole lifecycle against a QCFractal
server: create the dataset, add entries and specifications, submit, print
``ds.status_table()``, then collect finished records into a DataFrame.
Re-running a function is safe: existing entries, specifications and records
are reused, so call it again once the compute managers finish to fill the
DataFrame.

Specifications are copied from the group's QCArchive server (ds5; formerly
Phoenix):

======================  ==============================================  =====
Example                 Source dataset (spec)                           ID
======================  ==============================================  =====
DFT energy/gradient     SPICE dipeptides conformers HF/MBIS v1          351
                        (``mbis(pbe0)/aug-cc-pv_dpd_z-kca-no-wavefunction``)
SAPT(DFT)               pdb13k SAPT(PBE0)-D4(I) dHF-ind                 345
                        (``saptdft_d4i_dhf_cpks_ind_out_of_core/...``)
Supermolecular IE       LoS-II-dimer-IE-s66x8 (``psi4/wB97M-V/aDZ/cp-sad``)  218
QM/MM IE (CDK2)         SPARCLE-QC CDK2 ``qca.json`` systems (no QCA
                        dataset yet), B3LYP/aug-cc-pVDZ as in SPARCLE
======================  ==============================================  =====

``aug-cc-pv_dpd_z-kca`` (with its ``-jkfit``/``-ri`` fitting sets) and
``sapt(dft)-d4(i)`` exist only in the group's psi4 builds; swap in
``aug-cc-pv(d+d)z`` and ``sapt(dft)`` to run on a stock psi4.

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
    dataset_name: str = "Example: PBE0 energy and gradient (SPICE dipeptides)",
    tag: str = "*",
) -> pd.DataFrame:
    """PBE0 energy (with MBIS charges) and gradient for two SPICE dipeptides.

    Returns one row per finished record: energy (Eh), gradient (Eh/bohr,
    ``(natom, 3)``) for the gradient spec, MBIS charges for the energy spec.
    """
    # 1. Dataset and entries (two conformers from QCA dataset 351).
    ds = client.add_dataset(
        "singlepoint",
        dataset_name,
        "Two SPICE dipeptide conformers",
        existing_ok=True,
    )
    ds.add_entries(
        [
            SinglepointDatasetNewEntry(
                name=name,
                molecule=Molecule.from_data(GEOMETRIES[name], dtype="psi4"),
            )
            for name in ["ALA-ALA-c00", "ALA-ALA-c01"]
        ]
    )

    # 2. Specifications: PBE0 energy spec verbatim, plus a gradient spec with
    # the same SCF settings and no MBIS requests.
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
    ds.add_specification(
        "mbis(pbe0)/aDZ MBIS",
        QCSpecification(
            program="psi4",
            driver="energy",
            method="pbe0",
            basis="aug-cc-pvdz",
            keywords={**scf_keywords, **mbis_keywords},
            protocols={"native_files": "all"},
        ),
    )
    ds.add_specification(
        "pbe0/aDZ grad",
        QCSpecification(
            program="psi4",
            driver="gradient",
            method="pbe0",
            basis="aug-cc-pvdz",
            keywords=scf_keywords,
        ),
    )

    # 3. Submit every (entry, specification) pair to compute managers that
    #    serve `tag`, then check progress.
    ds.submit(tag=tag)
    print(ds.status_table())

    # 4. Records run asynchronously on the compute managers. Re-run
    #    `ds.status_table()` until every row is complete (or errored), then
    #    call this function again; only finished records are collected below.

    # 5. Collect finished records.
    rows = []
    for entry_name, spec_name, record in ds.iterate_records(status="complete"):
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
    dataset_name: str = "Example: SAPT(PBE0)-D4(I)",
    tag: str = "*",
) -> pd.DataFrame:
    """SAPT(PBE0)-D4(I) components (kcal/mol) for two pdb13k dimers.

    GRAC shifts are computed on the fly (``SAPT_DFT_GRAC_COMPUTE``), so each
    record also runs the cation of each monomer.
    """
    # 1. Dataset and entries (two protein-ligand fragment dimers, QCA 345).
    #    Fragments come from the "--" separators in the geometry.
    ds = client.add_dataset(
        "singlepoint",
        dataset_name,
        "Two pdb13k protein-ligand fragment dimers",
        existing_ok=True,
    )
    ds.add_entries(
        [
            SinglepointDatasetNewEntry(
                name=name,
                molecule=Molecule.from_data(GEOMETRIES[name], dtype="psi4"),
            )
            for name in ["185l.A-ALA98", "185l.A-ALA99"]
        ]
    )

    # 2. Specification: dataset 345's settings run through cuEST, so it needs
    #    a GPU compute manager built with cuEST.
    ds.add_specification(
        "saptdft_d4i_dhf_cpks_ind_cuest/aug-cc-pv(d+d)z",
        QCSpecification(
            program="psi4",
            driver="energy",
            method="sapt(dft)-d4(i)",
            basis="aug-cc-pv(d+d)z",
            keywords={
                "USE_CUEST": True,
                "guess": "SAD",
                "MAXITER": 500,
                "mp2_type": "df",
                "scf_type": "df",
                "freeze_core": "true",
                "DF_BASIS_MP2": "aug-cc-pv(d+d)z-ri",
                "SAPT_DFT_DO_DHF": True,
                "SAPT_DFT_DO_FSAPT": "NONE",
                "SAPT_DFT_FUNCTIONAL": "PBE0",
                "SAPT_DFT_USE_EINSUMS": True,
                "FISAPT_FSAPT_FILEPATH": "none",
                "SAPT_DFT_GRAC_COMPUTE": "ITERATIVE",
                "SAPT_DFT_INDUCTION_TYPE": "CPKS",
            },
            protocols={"native_files": "all"},
        ),
    )

    # 3. Submit and check progress.
    ds.submit(tag=tag)
    print(ds.status_table())

    # 4. Records run asynchronously on the compute managers. Re-run
    #    `ds.status_table()` until every row is complete (or errored), then
    #    call this function again; only finished records are collected below.

    # 5. Collect finished records. psi4 stores SAPT terms in Eh as qcvars.
    rows = []
    for entry_name, spec_name, record in ds.iterate_records(status="complete"):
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
    dataset_name: str = "Example: wB97M-V/def2-TZVPD CP interaction energies (S66x8)",
    tag: str = "*",
) -> pd.DataFrame:
    """Counterpoise-corrected wB97M-V/aDZ interaction energies via qcmanybody.

    qcmanybody fans each dimer out into monomer-in-dimer-basis and dimer
    singlepoints and assembles the interaction energy server-side.
    """
    # 1. Dataset and entries (two S66x8 water dimers from QCA dataset 218),
    #    keeping the S66x8 benchmark IE (kcal/mol) as an entry attribute.
    ds = client.add_dataset(
        "manybody",
        dataset_name,
        "Two S66x8 water dimers from QCA dataset 218.",
        existing_ok=True,
    )
    benchmarks = {"01_Water-Water_0.90": -4.57, "01_Water-Water_0.95": -4.88}
    ds.add_entries(
        [
            ManybodyDatasetNewEntry(
                name=name,
                initial_molecule=Molecule.from_data(GEOMETRIES[name], dtype="psi4"),
                attributes={"benchmark": benchmark},
            )
            for name, benchmark in benchmarks.items()
        ]
    )

    # 2. Specification: dataset 218's `cp-sad` spec verbatim. The same level
    #    serves the 1-body (monomer) and 2-body (dimer) calculations. Its
    #    SAPGAU-guess twin `psi4/wB97M-V/aDZ/cp` errored on 181 of 528 dimers.
    level = QCSpecification(
        program="psi4",
        driver="energy",
        method="wb97m-v",
        basis="def2-TZVPD",
        keywords={
            "guess": "SAD",
            "MAXITER": 500,
            "mp2_type": "df",
            "scf_type": "df",
            "freeze_core": "true",
        },
        protocols={"stdout": False},
    )
    ds.add_specification(
        "psi4/wB97M-V/def2-TZVPD/CP",
        ManybodySpecification(
            program="qcmanybody",
            levels={1: level, 2: level},
            bsse_correction=["cp"],
            keywords={"return_total_data": False},
        ),
    )

    # 3. Submit and check progress.
    ds.submit(tag=tag)
    print(ds.status_table())

    # 4. Records run asynchronously on the compute managers. Re-run
    #    `ds.status_table()` until every row is complete (or errored), then
    #    call this function again; only finished records are collected below.

    # 5. Collect finished records.
    rows = []
    for entry_name, spec_name, record in ds.iterate_records(status="complete"):
        results = record.properties["results"]
        rows.append(
            {
                "entry": entry_name,
                "specification": spec_name,
                "cp_ie": results["cp_corrected_interaction_energy"]
                * HARTREE_TO_KCALMOL,
                "benchmark": benchmarks.get(entry_name),
            }
        )
    return pd.DataFrame(rows)


def cdk2_qmmm_example(
    client: PortalClient,
    system_dirs: Iterable[Union[str, Path]],
    dataset_name: str = "Example: CDK2 QM/MM B3LYP/aDZ (1-residue QM)",
    tag: str = "*",
) -> pd.DataFrame:
    """B3LYP/aDZ QM/MM interaction energies for CDK2 SPARCLE-QC systems.

    Pass two SPARCLE-QC system directories holding ``qca.json`` (e.g.
    ``systems/cdk2_0000`` and ``cdk2_0001``). The example systems use a 1.8 A
    QM cutoff, so the QM protein is one residue (GLU 83 plus caps, 17 atoms)
    and the remaining protein is MM point charges. Each system becomes three
    singlepoint entries that share the complex geometry; ghost atoms give
    every one the full counterpoise basis:

    * ``-cx``: ligand + QM protein, in the MM field
    * ``-lig``: ligand alone, no field
    * ``-prot``: QM protein alone, in the MM field

    so IE = E(cx) - E(lig) - E(prot).
    """
    # 1. Dataset and entries. The MM field ([q, x, y, z] rows, bohr) belongs
    #    to the protein; psi4's QCSchema runner passes `function_kwargs` to
    #    psi4.energy(), so it rides in each entry's additional keywords.
    ds = client.add_dataset(
        "singlepoint",
        dataset_name,
        "SPARCLE-QC CDK2 cutouts with BRC-embedded MM point charges.",
        existing_ok=True,
    )
    entries = []
    for system_dir in system_dirs:
        record = json.loads((Path(system_dir) / "qca.json").read_text())
        system = record["meta"]["name"]
        for role in ("cx", "lig", "prot"):
            field_rows = record[role]["external_potential"]
            keywords = {}
            if field_rows:
                keywords = {
                    "function_kwargs": {"external_potentials": {"B": field_rows}}
                }
            entries.append(
                SinglepointDatasetNewEntry(
                    name=f"{system}-{role}",
                    molecule=Molecule(**record[role]["molecule"]),
                    additional_keywords=keywords,
                    attributes={"system": system, "role": role},
                )
            )
    ds.add_entries(entries)

    # 2. Specification: the SPARCLE-QC psi4 inputs' settings, with the DF J/K
    #    builds on the GPU through cuEST (needs a cuEST-enabled psi4 worker).
    spec_name = "b3lyp/aug-cc-pvdz/qmmm/cuest"
    ds.add_specification(
        spec_name,
        QCSpecification(
            program="psi4",
            driver="energy",
            method="b3lyp",
            basis="aug-cc-pvdz",
            keywords={"USE_CUEST": True, "freeze_core": "true", "scf_type": "df"},
        ),
    )

    # 3. Submit and check progress.
    ds.submit(specification_names=[spec_name], tag=tag)
    print(ds.status_table())

    # 4. Records run asynchronously on the compute managers. Re-run
    #    `ds.status_table()` until every row is complete (or errored), then
    #    call this function again; only finished records are collected below.

    # 5. Collect finished records into one row per system with all three.
    energies = {
        entry_name: record.properties["return_energy"]
        for entry_name, _, record in ds.iterate_records(
            specification_names=[spec_name], status="complete"
        )
    }
    df = pd.DataFrame(
        [
            {"system": name.rsplit("-", 1)[0], "role": name.rsplit("-", 1)[1], "E": e}
            for name, e in energies.items()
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


# Geometries (angstrom) of the entries above, copied from the source
# datasets; they match the server's molecules to 1e-8 bohr.
GEOMETRIES = {
    "ALA-ALA-c00": """
0 1
O     2.08710864     1.35161385     1.64438993
O    -3.61849964    -1.02759928     1.19187400
O    -0.29102968    -0.74694335    -1.88039109
C     2.61382073     1.67385638     0.63005425
C    -2.81447977    -0.90278350     0.26032295
C     0.20433405    -0.42845342    -0.81713647
N    -2.49165863    -1.91750661    -0.54202482
N    -0.48577320     0.23709457     0.05434665
N     2.30944574     1.03228986    -0.53556468
C     3.41420293     2.94058830     0.63788727
C    -3.17648649    -3.21330547    -0.51770028
C    -2.18475923     1.44503921     1.27186149
C     2.54464805    -1.26104191    -1.61377981
C    -1.91139668     0.35376500     0.16020196
C     1.75531655    -0.38985424    -0.57802763
H    -1.79318935    -1.71635553    -1.22708611
H    -0.09285942     0.41091326     1.04734450
H     2.62124956     1.62132874    -1.32363364
H     2.69175679     3.69088352     0.35294965
H     3.94502491     3.11851233     1.58477172
H     4.25053626     2.90385366    -0.04422657
H    -2.77900606    -3.99303525     0.28253539
H    -3.14089298    -3.79191816    -1.48137510
H    -4.23361987    -3.06857437    -0.31049414
H    -1.27034113     1.74375340     1.76120192
H    -2.76864946     1.04982801     2.03185290
H    -2.68587798     2.35562935     0.92147551
H     2.74527520    -2.21481815    -1.15536757
H     3.49480778    -0.79278201    -1.79723993
H     1.98668331    -1.35209039    -2.53890306
H    -2.24226549     0.86341672    -0.70448108
H     1.88405544    -0.81328407     0.45280304
units angstrom
no_com
no_reorient
""",
    "ALA-ALA-c01": """
0 1
O     0.37732813     3.16884249    -1.03805572
O    -0.91754474    -3.20276767    -0.27618822
O     0.37612569     0.05229273     0.97338848
C     0.19456938     3.26971710     0.19035242
C     0.09610115    -2.65380800    -0.47428753
C    -0.54582186     0.27099872     0.21635674
N     1.28842011    -3.17395240    -0.02946130
N    -0.68107672    -0.33729725    -0.97708337
N    -0.74602552     2.65849382     0.89345231
C     1.16593547     4.10879731     1.01753332
C     1.24986135    -4.24615353     1.03452690
C    -0.26284108    -1.80744916    -2.88065374
C    -2.47481391     1.14189200     1.72136217
C     0.13756973    -1.40478596    -1.43769190
C    -1.50361404     1.46764457     0.52966226
H     2.17041552    -2.53755599     0.11471310
H    -1.59994572    -0.17449068    -1.44050941
H    -0.61680581     2.71212518     1.86043635
H     1.78463265     4.71650869     0.27117282
H     0.70655249     4.83966708     1.58812523
H     1.71141908     3.48240137     1.72508940
H     2.30104580    -4.42662656     1.11531980
H     0.74307986    -5.06065965     0.48660572
H     0.73649533    -3.72060269     1.81472376
H    -0.80010190    -0.95807940    -3.39839608
H    -0.99605464    -2.71829635    -2.86986292
H     0.64564422    -2.11957156    -3.38364363
H    -2.21389890     1.62640333     2.65355945
H    -2.35427394     0.05513735     1.90184519
H    -3.59513819     1.46243602     1.49416253
H     1.08864680    -1.03980206    -1.32684097
H    -2.19605133     1.72680691    -0.33732459
units angstrom
no_com
no_reorient
""",
    "185l.A-ALA98": """
0 1
N    27.61770000     5.61100000     2.25070000
C    28.47780000     6.65860000     2.01180000
C    28.59870000     7.40620000     3.15840000
C    27.46270000     7.12160000     5.46670000
C    26.48190000     6.39880000     6.12940000
C    25.83710000     5.34170000     5.50810000
C    26.16370000     4.92930000     4.21820000
C    27.10560000     5.70200000     3.52880000
C    27.74430000     6.82390000     4.13470000
H    27.38860000     4.92070000     1.55230000
H    28.96930000     6.78120000     1.05440000
H    29.22250000     8.27650000     3.28530000
H    28.00890000     7.89690000     5.96290000
H    26.21840000     6.66370000     7.13610000
H    25.06630000     4.83390000     6.05620000
H    25.68150000     4.07300000     3.78770000
--
0 1
C    34.61200000     2.14100000     7.49400000
C    34.73900000     3.46600000     6.72300000
O    34.91000000     4.50700000     7.35100000
H    33.58700000     1.77800000     7.42500000
H    35.28800000     1.40300000     7.06300000
H    34.87000000     2.30300000     8.54100000
N    34.57100000     3.45300000     5.38800000
C    34.52100000     4.65400000     4.55100000
C    33.25100000     5.49200000     4.79000000
O    33.30900000     6.71600000     4.67700000
C    34.59400000     4.23000000     3.07600000
H    34.42300000     2.56200000     4.93400000
H    35.38100000     5.28400000     4.78100000
H    35.50100000     3.66100000     2.88500000
H    33.74900000     3.60900000     2.78400000
H    34.61400000     5.09300000     2.41200000
N    32.13000000     4.85100000     5.16900000
C    30.86900000     5.50300000     5.52100000
H    30.09000000     4.74900000     5.63600000
H    30.98900000     6.04600000     6.45800000
H    30.58600000     6.19900000     4.73100000
H    32.16200000     3.84200000     5.21400000
units angstrom
no_com
no_reorient
""",
    "185l.A-ALA99": """
0 1
N    27.61770000     5.61100000     2.25070000
C    28.47780000     6.65860000     2.01180000
C    28.59870000     7.40620000     3.15840000
C    27.46270000     7.12160000     5.46670000
C    26.48190000     6.39880000     6.12940000
C    25.83710000     5.34170000     5.50810000
C    26.16370000     4.92930000     4.21820000
C    27.10560000     5.70200000     3.52880000
C    27.74430000     6.82390000     4.13470000
H    27.38860000     4.92070000     1.55230000
H    28.96930000     6.78120000     1.05440000
H    29.22250000     8.27650000     3.28530000
H    28.00890000     7.89690000     5.96290000
H    26.21840000     6.66370000     7.13610000
H    25.06630000     4.83390000     6.05620000
H    25.68150000     4.07300000     3.78770000
--
0 1
C    34.52100000     4.65400000     4.55100000
C    33.25100000     5.49200000     4.79000000
O    33.30900000     6.71600000     4.67700000
H    35.33200000     5.03900000     5.16900000
H    34.32600000     3.61500000     4.81500000
H    34.80500000     4.71600000     3.50100000
N    32.13000000     4.85100000     5.16900000
C    30.86900000     5.50300000     5.52100000
C    30.92800000     6.16100000     6.91100000
O    30.38700000     7.25400000     7.07500000
C    29.74700000     4.45200000     5.50600000
H    32.15900000     3.84200000     5.22600000
H    30.64100000     6.27600000     4.78600000
H    29.67900000     3.96900000     4.53000000
H    29.90600000     3.67000000     6.24800000
H    28.77700000     4.90700000     5.71100000
N    31.62400000     5.54300000     7.88600000
C    31.87500000     6.11600000     9.21600000
H    32.64700000     6.88200000     9.14100000
H    30.95700000     6.56200000     9.59900000
H    32.20900000     5.33000000     9.89400000
H    31.99800000     4.62500000     7.69000000
units angstrom
no_com
no_reorient
""",
    "01_Water-Water_0.90": """
0 1
O    -0.70219605    -0.05606026     0.00994226
H    -1.02219322     0.84677578    -0.01148871
H     0.25752106     0.04212150     0.00521900
--
0 1
O     2.06777225     0.02791802     0.00097906
H     2.44439386    -0.41046204     0.76710344
H     2.44003656    -0.44829495    -0.74442344
units angstrom
no_com
no_reorient
""",
    "01_Water-Water_0.95": """
0 1
O    -0.70219605    -0.05606026     0.00994226
H    -1.02219322     0.84677578    -0.01148871
H     0.25752106     0.04212150     0.00521900
--
0 1
O     2.16841280     0.02712839     0.00074334
H     2.54503441    -0.41125168     0.76686772
H     2.54067711    -0.44908459    -0.74465916
units angstrom
no_com
no_reorient
""",
}

"""Compare signed dAPNet2 errors and log CPU times across methods and bases."""

import re
import os
import psi4
import math
import numpy as np
import pandas as pd
import qcelemental as qcel
import apnet_pt
from qcml_mcp.timings.polynomial_fit_data import polynomial_expressions
from importlib import resources


def load_coeffs(
    restricted: bool
    ) -> pd.DataFrame:

    """Read the bundled polynomial table indexed by method; ``restricted`` does not
    change the file.
    """
    un = "" if restricted else "un"
    ref_path = resources.files("qcml_mcp.data").joinpath(
        f"polynomial_coefficients.pkl"
    )
    with ref_path.open("rb") as handle:
        return pd.read_pickle(handle).set_index("method")


# _res_coeffs: pd.DataFrame = load_coeffs(1)
print("Warning, I have removed UHF functionality for now")
_coeffs: pd.DataFrame | None = None


def parse_geoms(
    path: str,
    cp: bool,
    ) -> pd.DataFrame:
    """Parse regular files in a directory and pass successful molecules to :func:`build_geom_table`.

    File IDs stop at the first period. Parse failures are printed and
    skipped; a successfully parsed non-dimer still raises ValueError.
    """
    id = []
    mols = []

    chgmult_pattern = re.compile(r'^\s*[-+]?\d+\s+[-+]?\d+\s*$')
    for file in os.listdir(path):
        filepath = os.path.join(path, file)

        if os.path.isfile(filepath):
            with open(filepath, "r", errors="ignore") as f:
                raw_geom_str = f.read()

                chgmult = 0 # will not catch
                for line in raw_geom_str.splitlines():
                    if chgmult_pattern.match(line):
                        chgmult = 1
                        break

                units = 0
                for line in reversed(raw_geom_str.splitlines()):
                    if "units" in line:
                        units = 1
                        break

                if not units:
                    print("Warning: units may not be specified, assuming Angstroms by default")

                if not chgmult:
                    print("Warning: charge/multiplicity may not be specified, molparse may default to incorrect values")

                try:
                    mol_qcel = qcel.models.Molecule.from_data(raw_geom_str)

                except Exception as e:
                    print(f"Error converting raw string to qcelemental.models.Molecule: \n {e}")
                    continue

                id.append(file.strip().split(".")[0])
                mols.append(mol_qcel)
                print(f"succesfully built molecule for geometry found at {filepath}")

    return build_geom_table(mols, cp, id)


def build_geom_table(
    mols: list[qcel.models.Molecule],
    cp: bool,
    ids: list[str] | None = None,
    ) -> pd.DataFrame:
    """Return a DataFrame of IDs, atom counts, dimers and their two monomers.

    With ``cp=True`` each monomer retains ghost centers of the other one.
    Omitted IDs default to zero-based decimal strings. Any molecule with
    other than two fragments raises ValueError.
    """
    if ids is None:
        ids = [str(i) for i in range(len(mols))]

    qcel_monA = []
    qcel_monB = []
    for mol_qcel in mols:
        if len(mol_qcel.fragments) != 2:
            raise ValueError("input geometry must be a dimer")
        if cp:
            qcel_monA.append(mol_qcel.get_fragment(0, 1))
            qcel_monB.append(mol_qcel.get_fragment(1, 0))
        else:
            qcel_monA.append(mol_qcel.get_fragment(0))
            qcel_monB.append(mol_qcel.get_fragment(1))

    return pd.DataFrame({
        "id": ids,
        "n_atoms": [len(m.atomic_numbers) for m in mols],
        "qcel_dimer": list(mols),
        "qcel_monA": qcel_monA,
        "qcel_monB": qcel_monB,
        })


def compute_psi4_time_estimation_variables(
        mol_qcel: qcel.models.Molecule,
        basis_set: str,
    ) -> np.array:
    """Count occupied and virtual orbitals, DFT grid points and JK auxiliary functions.

    Returns a four-element NumPy array or four NaNs if Psi4 cannot build
    the molecule from its schema. Changes Psi4 basis and pruning options.
    """
    try:
        mol = psi4.core.Molecule.from_schema(mol_qcel.dict())

    except Exception as e:
        print(f"Error when creating the Psi4 molecule object from QCElemental Schema: \n {e}")
        return np.array([np.nan] * 4)

    psi4.set_options({
        "basis": basis_set,
        "dft_pruning_scheme": "robust",
    })

    wfn = psi4.core.Wavefunction.build(mol, psi4.core.get_global_option("BASIS"))
    bs = wfn.basisset()
    grid = psi4.core.DFTGrid.build(mol, bs)

    n_occupied = math.ceil((wfn.nalpha() + wfn.nbeta()) / 2)
    n_virtual = bs.nbf() - n_occupied
    np_total = grid.npoints()

    aux_basis = psi4.core.BasisSet.build(
        wfn.molecule(),
        "DF_BASIS_SCF",
        psi4.core.get_option("SCF", "DF_BASIS_SCF"),
        "JKFIT",
        psi4.core.get_global_option("BASIS"),
    )

    nbf_aux = aux_basis.nbf()
    psi4.core.clean()

    return np.array((
        n_occupied,
        n_virtual,
        np_total,
        nbf_aux))

def build_inference_table(
        df: pd.DataFrame,
        methods: list[str],
        bases: list[str],
        cp: bool
    ) -> pd.DataFrame:
    """Expand a geometry table into blocks ordered by basis, method, then input row.

    Use a unique increasing index. Each block shares an integer index,
    a ``Level of Theory`` label and three timing-feature columns. ``cp``
    selects the label; the input table must already contain the matching
    ghost or isolated monomers.
    """
    cp_str = "/unCP"

    if cp:
        cp_str = "/CP"

    lotr_strings = [m + "/" + b + cp_str for b in bases for m in methods] # pretty sure everything I ran was not CP-corrected
    lotr_strings = lotr_strings * len(df)

    df_copy = df.copy()

    if df_copy.empty:
        return df_copy.reindex(
            columns=[
                *df_copy.columns,
                "dimer_tvars",
                "monA_tvars",
                "monB_tvars",
                "Level of Theory",
            ]
        )

    df_copy = df_copy.loc[df.index.repeat(len(bases))].copy()

    dimer_tvars = []
    monA_tvars = []
    monB_tvars = []

    print("Warning: using a JK auxiliary basis for MP2 and B2PLYP-D3 timing predictions")

    for idx in sorted(df_copy.index.unique()):
        rows = df_copy.loc[[idx]]
        row = rows.iloc[0]

        for basis in bases:
            dimer_tvars.append(compute_psi4_time_estimation_variables(row["qcel_dimer"], basis))
            monA_tvars.append(compute_psi4_time_estimation_variables(row["qcel_monA"], basis))
            monB_tvars.append(compute_psi4_time_estimation_variables(row["qcel_monB"], basis))

    df_copy[["dimer_tvars", "monA_tvars", "monB_tvars"]] = list(zip(dimer_tvars, monA_tvars, monB_tvars))

    # explode again and insert lotr strings
    df_copy = df_copy.iloc[np.repeat(np.arange(len(df_copy)), len(methods))].copy()
    df_copy["Level of Theory"] = lotr_strings

    # reorder indicies
    a = len(df)
    b = len(df_copy) // a

    order = np.arange(len(df_copy)).reshape(a, b).T.ravel()

    df_copy = df_copy.iloc[order].copy()
    df_copy.index = np.repeat(np.arange(b), a)

    return df_copy

def predict_ie_errors_batch(
    df: pd.DataFrame,
) -> None:
    """Add signed kcal/mol errors in place by level block, writing NaNs for failed
    blocks.
    """
    errors = []

    for idx in sorted(df.index.unique()):
        rows = df.loc[[idx]]
        mols = rows["qcel_dimer"].to_list()
        lotr = rows.iloc[0]["Level of Theory"]

        try:
            IE_pred = apnet_pt.pretrained_models.dapnet2_model_predict(
                mols,
                compile=False,
                m1=lotr,
                m2="CCSD(T)/CBS/CP",
            )
            errors.extend(IE_pred.tolist())

        except Exception as e:
            print(f"dAPNet Error: \n {e}")
            errors.extend([np.nan] * len(mols))
            print(f"skipping {lotr} due to faliures")

    df["ERROR ESTIMATES (kcal/mol)"] = errors
    return

def predict_timing(
    method: str,
    basis: str,
    t_vars: np.ndarray,
) -> float:
    """Return log10 seconds for one system, or NaN for an unregistered method.

    ``t_vars`` follows :func:`compute_psi4_time_estimation_variables`.
    The substring ``aug`` selects the augmented fit, falling back to
    the method's all-data coefficients when no matching fit exists.
    """
    # if uhf_ref and (method == "FNO-CCSD" or method == "FNO-CCSD(T)"):
    #     raise ValueError(f"Polynomial expressions for unrestricted {method} not implemented yet")
    if method not in polynomial_expressions:
        print("No timing model is available for the requested method")
        return np.nan

    polynomial_lambda_expr = polynomial_expressions[method]["poly"]

    global _coeffs
    if _coeffs is None:
        _coeffs = load_coeffs(0)

    fit_label = "Augmented" if "aug" in basis else "Non-augmented"
    mask = (_coeffs.index == method) & (_coeffs["fit_label"] == fit_label)

    if not mask.any():
        mask = (_coeffs.index == method) & (_coeffs["fit_label"] == "All data")

    coeffs = _coeffs.loc[mask, "coefficients"].values[0]

    return np.log10(polynomial_lambda_expr(coeffs, t_vars))


def predict_timings_batch(
    df: pd.DataFrame,
) -> None:
    """Add log10 of summed dimer and two monomer CPU seconds to the table in place."""
    # df_copy = df.copy()
    supermolecular_times = []

    for _, row in df.iterrows():
        method = row["Level of Theory"].split("/")[0]
        basis = row["Level of Theory"].split("/")[1]

        d_tvars = row["dimer_tvars"]
        a_tvars = row["monA_tvars"]
        b_tvars = row["monB_tvars"]


        a = predict_timing(
            method,
            basis,
            d_tvars,
        )

        b = predict_timing(
            method,
            basis,
            a_tvars,
        )

        c = predict_timing(
            method,
            basis,
            b_tvars,
        )

        supermolecular_times.append(np.log10(10**a + 10**b + 10**c))

    df["ESTIMATED CPU TIMES (log10(s))"] = supermolecular_times
    return

default_methods = [
    "HF",
    "PBE-D3",
    "wB97X-D",
    "wB97X-V",
    "MP2",
    "B3LYP-D3",
    "B2PLYP-D3",
    "M05-2X",
    "FNO-CCSD",
    "FNO-CCSD(T)",
]

default_bases = [
    "cc-pVDZ",
    "cc-pVTZ",
    "cc-pVQZ",
    "aug-cc-pVQZ",
    "aug-cc-pVTZ",
    "aug-cc-pVDZ",
]


def main(
    geom_path: str | None = None,
    n_threads: int = 4,
    using_cp: bool = False,
    methods: list[str] | None = None,
    bases: list[str] | None = None,
    auto_download: bool = False,    # set to True to avoid TTY prompting
    mols: list[qcel.models.Molecule] | None = None,
) -> pd.DataFrame:
    """Tabulate predicted errors and CPU times for a set of dimers.

    Parameters
    ----------
    geom_path : str or None, optional
        Directory of geometry files. Supply exactly one of this and ``mols``.
    n_threads : int, optional
        Psi4 thread count, default 4.
    using_cp : bool, optional
        Use counterpoise monomers and CP labels, default False.
    methods, bases : list of str or None, optional
        Levels to evaluate; omitted lists use the module defaults.
    auto_download : bool, optional
        Set the process-wide pretrained download flag to 1 if True.
    mols : list of Molecule or None, optional
        In-memory QCElemental dimers instead of files.

    Returns
    -------
    pandas.DataFrame
        One row per dimer and level, with signed errors in kcal/mol and
        CPU times in log10 seconds. Also changes Psi4 and pandas display settings.
    """
    if (geom_path is None) == (mols is None):
        raise ValueError("set exactly one of geom_path or mols")
    if methods is None:
        methods = default_methods
    if bases is None:
        bases = default_bases
    if auto_download:
        os.environ["QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED"] = "1"

    psi4.core.be_quiet()
    psi4.set_num_threads(n_threads)

    if mols is not None:
        df1 = build_geom_table(mols, using_cp)
    else:
        df1 = parse_geoms(geom_path, using_cp)

    df2 = build_inference_table(df1, methods, bases, using_cp)

    predict_ie_errors_batch(df2)
    predict_timings_batch(df2)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    return df2

if __name__ == "__main__":
    main()

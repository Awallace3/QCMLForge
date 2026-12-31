"""FastMCP tools for QCElemental geometry strings, pretrained predictions and Psi4
timing.
"""

import numpy as np
import qcelemental as qcel
from typing import List, Tuple, Dict
from pprint import pprint as pp
from mcp.server.fastmcp import FastMCP
import apnet_pt

try:
    from .timings import is_psi4_installed
    from .timings import estimate_timings
except ImportError:
    # Fall back to absolute imports when run as a script
    from timings import is_psi4_installed
    from timings import estimate_timings


# Create an MCP server
mcp = FastMCP("QCMLForge", port=8001)


@mcp.tool()
def add(a: int, b: int) -> int:
    """Return the sum of two integers to check the tool connection."""
    return a + b


@mcp.tool()
def predict_AM_multipoles_QCMLForge(
    p4_string: str = """0 1
O 0.000000 0.000000  0.000000
H 0.758602 0.000000  0.504284
H 0.260455 0.000000 -0.872893
units angstrom
    """,
) -> Dict:
    """Predict atomic multipoles for one Psi4-format geometry.

    Parameters
    ----------
    p4_string : str, optional
        Monomer input including charge, multiplicity and units. Defaults to water.

    Returns
    -------
    dict
        ``geometry`` in Psi4 format and three lists in atom order:
        ``AM-MBIS CHARGES``, ``AM-MBIS DIPOLES`` and ``AM-MBIS QUADRUPOLES``.
        Each atom has a scalar, three-vector and 3-by-3 matrix in atomic units.
    """
    mol = qcel.models.Molecule.from_data(p4_string)
    charges, dipoles, quadrupoles, _ = apnet_pt.pretrained_models.atom_model_predict(
        [mol],
        compile=False,
        return_mol_arrays=False,
    )
    return {
        "AM-MBIS CHARGES": list(charges),
        "AM-MBIS DIPOLES": list(dipoles),
        "AM-MBIS QUADRUPOLES": list(quadrupoles),
        "geometry": mol.to_string("psi4"),
    }


@mcp.tool()
def secret_word():
    """Return the fixed demonstration response without calling a model."""
    return "QCMLForgeRocks!"


@mcp.tool()
def predict_APNet2_IE_QCMLForge(
    p4_string: str = """0 1
O 0.000000 0.000000  0.000000
H 0.758602 0.000000  0.504284
H 0.260455 0.000000 -0.872893
--
0 1
O 3.000000 0.500000  0.000000
H 3.758602 0.500000  0.504284
H 3.260455 0.500000 -0.872893
units angstrom
    """,
    weights: str = "qcmlforge",
) -> Dict:
    """Predict AP-Net2 interaction energies for a two-fragment geometry.

    Parameters
    ----------
    p4_string : str, optional
        Psi4 geometry with fragments separated by ``--``. Defaults to two waters.
    weights : str, optional
        Ensemble name, default ``"qcmlforge"``.

    Returns
    -------
    dict
        Psi4 ``geometry`` and five floats in kcal/mol: total, electrostatics,
        exchange, induction and dispersion. The electrostatics key is spelled
        ``APNet2 ELSTROSTATICS (kcal/mol)``.
    """
    mol = qcel.models.Molecule.from_data(p4_string)
    IE_pred = apnet_pt.pretrained_models.apnet2_model_predict(
        [mol],
        compile=False,
        weights=weights,
    )
    return {
        "APNet2 TOTAL INTERACTION (kcal/mol)": float(IE_pred[0, 0]),
        "APNet2 ELSTROSTATICS (kcal/mol)": float(IE_pred[0, 1]),
        "APNet2 EXCHANGE (kcal/mol)": float(IE_pred[0, 2]),
        "APNet2 INDUCTION (kcal/mol)": float(IE_pred[0, 3]),
        "APNet2 DISPERSION (kcal/mol)": float(IE_pred[0, 4]),
        "geometry": mol.to_string("psi4"),
    }


@mcp.tool()
def predict_dAPNet2_error_estimates_QCMLForge(
    p4_string: str = """0 1
O 0.000000 0.000000  0.000000
H 0.758602 0.000000  0.504284
H 0.260455 0.000000 -0.872893
--
0 1
O 3.000000 0.500000  0.000000
H 3.758602 0.500000  0.504284
H 3.260455 0.500000 -0.872893
units angstrom
    """,
    starting_level_of_theory: str = "MP2/aug-cc-pVTZ/CP",
) -> Dict:
    """Estimate the signed error of one dimer interaction energy.

    ``p4_string`` specifies two fragments. ``starting_level_of_theory``
    defaults to ``MP2/aug-cc-pVTZ/CP``. Returns a dictionary with a
    one-element list under ``ERROR ESTIMATES (kcal/mol)``: the source
    energy minus the CCSD(T)/CBS/CP reference.
    """
    mol = qcel.models.Molecule.from_data(p4_string)
    IE_pred = apnet_pt.pretrained_models.dapnet2_model_predict(
        [mol],
        compile=False,
        m1=starting_level_of_theory,
        m2="CCSD(T)/CBS/CP",
    )
    return {
        "ERROR ESTIMATES (kcal/mol)": IE_pred.tolist(),
    }


@mcp.tool()
def predict_dAPNet2_error_estimates_QCMLForge_molecules(
    p4_strings: list[str] = [
        """0 1
O 0.000000 0.000000  0.000000
H 0.758602 0.000000  0.504284
H 0.260455 0.000000 -0.872893
--
0 1
O 3.000000 0.500000  0.000000
H 3.758602 0.500000  0.504284
H 3.260455 0.500000 -0.872893
units angstrom
    """
    ],
    starting_level_of_theory: str = "MP2/aug-cc-pVTZ/CP",
) -> Dict:
    """Estimate signed errors for several Psi4 dimer strings at one source level.

    Returns ``ERROR ESTIMATES (kcal/mol)`` mapped to a list in input order.
    Each estimate is source minus CCSD(T)/CBS/CP, not an absolute error.
    """
    mols = [qcel.models.Molecule.from_data(i) for i in p4_strings]
    IE_pred = apnet_pt.pretrained_models.dapnet2_model_predict(
        mols,
        compile=False,
        m1=starting_level_of_theory,
        m2="CCSD(T)/CBS/CP",
    )
    return {
        "ERROR ESTIMATES (kcal/mol)": IE_pred.tolist(),
    }


@mcp.tool()
def estimate_timing_for_qcel_molecule(
    p4_string: str = """0 1
O 0.000000 0.000000  0.000000
H 0.758602 0.000000  0.504284
H 0.260455 0.000000 -0.872893
units angstrom
    """,
    method: str = "MP2",
    basis_set: str = "aug-cc-pVDZ",
    manybody: bool = True,
) -> Dict:
    """Estimate Psi4 runtime from orbital and basis counts without running an energy job.

    Parameters
    ----------
    p4_string : str, optional
        Psi4 geometry, default water.
    method : str, optional
        Timing fit name, converted to lowercase. Defaults to MP2.
    basis_set : str, optional
        Basis for the Psi4 wavefunction, default aug-cc-pVDZ.
    manybody : bool, optional
        If True, add estimates for explicitly defined fragments.

    Returns
    -------
    dict
        ``estimated_compute_time_seconds`` is the sum in seconds.
        ``geometry`` describes the last molecule evaluated, which can
        be the final fragment rather than the full input.
    """
    qcel_molecule = qcel.models.Molecule.from_data(p4_string)
    if is_psi4_installed() is False:
        print("Psi4 is not installed. Please install Psi4 to use this function.")
    mols = [qcel_molecule]
    if manybody and qcel_molecule.fragments_:
        for n, i in enumerate(qcel_molecule.fragments_):
            mols.append(qcel_molecule.get_fragment(n))

    method = method.lower()
    time_seconds = 0.0
    for mol in mols:
        n_occupied, n_virtual, np_total, nbf_aux = (
            estimate_timings.compute_psi4_time_estimation_variables(
                mol,
                basis_set,
            )
        )
        input_vars = {
            "nocc": n_occupied,
            "nvirt": n_virtual,
            "nbf_aux": nbf_aux,
            "np_total": np_total,
        }
        result = estimate_timings.predict_timing(method, input_vars)
        time_seconds += result["time_seconds"]
    return {
        "estimated_compute_time_seconds": time_seconds,
        "geometry": mol.to_string("psi4"),
    }


@mcp.tool()
def benzene_dimer_geometry() -> str:
    """Return the two neutral singlet benzene fragments as one Psi4 geometry string."""
    mol = qcel.models.Molecule.from_data("""0 1
C	0.7500000000	-1.6000000000	-1.3915000000
C	1.9550743494	-1.6000000000	-0.6957500000
C	1.9550743494	-1.6000000000	0.6957500000
C	0.7500000000	-1.6000000000	1.3915000000
C	-0.4550743494	-1.6000000000	0.6957500000
C	-0.4550743494	-1.6000000000	-0.6957500000
H	0.7500000000	-1.6000000000	-2.4715000000
H	2.8903817855	-1.6000000000	-1.2357500000
H	2.8903817855	-1.6000000000	1.2357500000
H	0.7500000000	-1.6000000000	2.4715000000
H	-1.3903817855	-1.6000000000	1.2357500000
H	-1.3903817855	-1.6000000000	-1.2357500000
--
0 1
C	-0.7500000000	1.6000000000	1.3915000000
C	0.4550743494	1.6000000000	0.6957500000
C	0.4550743494	1.6000000000	-0.6957500000
C	-0.7500000000	1.6000000000	-1.3915000000
C	-1.9550743494	1.6000000000	-0.6957500000
C	-1.9550743494	1.6000000000	0.6957500000
H	-0.7500000000	1.6000000000	2.4715000000
H	1.3903817855	1.6000000000	1.2357500000
H	1.3903817855	1.6000000000	-1.2357500000
H	-0.7500000000	1.6000000000	-2.4715000000
H	-2.8903817855	1.6000000000	-1.2357500000
H	-2.8903817855	1.6000000000	1.2357500000
units angstrom
""")
    return mol.to_string("psi4")


if __name__ == "__main__":
    print("Starting MCP server...")
    # pp(estimate_timing_for_qcel_molecule(benzene_dimer_geometry(), method="hf", basis_set="aug-cc-pVDZ", manybody=True))
    # pp(estimate_timing_for_qcel_molecule(benzene_dimer_geometry(), method="fno-ccsd(t)", basis_set="aug-cc-pVDZ", manybody=True))
    # pp(predict_dAPNet2_error_estimates_QCMLForge(benzene_dimer_geometry(), starting_level_of_theory="HF/aug-cc-pVDZ/CP"))
    # pp(predict_AM_multipoles_QCMLForge())
    # pp(predict_APNet2_IE_QCMLForge())
    # pp(predict_dAPNet2_error_estimates_QCMLForge())
    # pp(estimate_timing_for_qcel_molecule())

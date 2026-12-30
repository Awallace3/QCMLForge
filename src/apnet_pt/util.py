"""Convert QCElemental geometries, read AP-Net training tables and sum graph messages."""

import numpy as np
import pandas as pd
import qcelemental as qcel
import torch

from apnet_pt import constants

# from numba import jit
from torch_geometric.data import Data
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader


def scatter_sum_compile(src, index, dim_size, reduce="sum", dim=0):
    """Sum rows into bins using native PyTorch operations.

    Parameters
    ----------
    src : torch.Tensor
        Values with shape ``(N, ...)``.
    index : torch.Tensor
        Long vector of N destination indices in ``[0, dim_size)``.
    dim_size : int
        Number of bins, including empty ones.
    reduce : str, optional
        Ignored. The operation is always addition.
    dim : int, optional
        Only zero is supported; other dimensions raise ValueError.

    Returns
    -------
    torch.Tensor
        Shape ``(dim_size, ...)``. Unused bins contain zeros. A compiled
        single-bin reduction uses ``src.sum`` rather than a scatter.
    """
    # if reduce not in ["sum", "add"]:
    #     raise ValueError(f"Only 'sum' and 'add' reductions supported, got '{reduce}'")
    
    if dim != 0:
        raise ValueError(f"Only dim=0 is supported, got dim={dim}")

    if (
        torch.compiler.is_compiling()
        and isinstance(dim_size, (int, torch.SymInt))
        and dim_size == 1
    ):
        # Inductor (torch 2.10) specializes a size-1 output and then
        # miscompiles the atomic-add scatter into it: wrong values or NaN on
        # CUDA, a codegen error on CPU. Every valid index is 0 here, so the
        # scatter is a plain sum. Eager execution keeps scatter_add_ below.
        return src.sum(dim=0, keepdim=True)

    output = src.new_zeros((dim_size, *src.shape[1:]))
    
    index_shape = (index.size(0),) + (1,) * (src.dim() - 1)
    index_expanded = index.view(index_shape).expand_as(src)
    
    result = output.scatter_add_(0, index_expanded, src)
    
    return result


def qcel_to_dimerdata(dimer):
    """Split a QCElemental molecule into two sets of atomic inputs.

    Returns
    -------
    tuple or None
        ``(RA, RB, ZA, ZB, aQA, aQB)`` in fragment order. For a fragment
        of n atoms, R is an ``(n, 3)`` array in ångströms, Z an integer
        vector of atomic numbers and aQ the fragment charge divided by n.
        Returns None for a fragment count other than two or a symbol that
        cannot be mapped to an atomic number.
    """

    # this better be a dimer (not a monomer, trimer, etc.)
    if len(dimer.fragments) != 2:
        # raise AssertionError(f"A dimer must have exactly 2 molecular fragments, found {len(dimer.fragments)}")
        return None

    ZA = dimer.symbols[dimer.fragments[0]]
    ZB = dimer.symbols[dimer.fragments[1]]

    # only some elements allowed
    try:
        ZA = np.array([constants.elem_to_z[za] for za in ZA])
        ZB = np.array([constants.elem_to_z[zb] for zb in ZB])
    except Exception:
        return None

    RA = dimer.geometry[dimer.fragments[0]] * constants.au2ang
    RB = dimer.geometry[dimer.fragments[1]] * constants.au2ang

    nA = len(dimer.fragments[0])
    nB = len(dimer.fragments[1])
    aQA = dimer.fragment_charges[0] / nA
    aQB = dimer.fragment_charges[1] / nB

    return (RA, RB, ZA, ZB, aQA, aQB)


def qcel_to_monomerdata(monomer):
    """Return coordinates in ångströms, atomic numbers and mean charge.

    For n atoms the first two arrays have shapes ``(n, 3)`` and ``(n,)``.
    Unlike :func:`qcel_to_dimerdata`, this raises AssertionError for the
    wrong fragment count and KeyError for an unsupported element.
    """

    # this better be a monomer
    if len(monomer.fragments) != 1:
        raise AssertionError(
            f"A monomer must have exactly 1 molecular fragment, found {len(monomer.fragments)}"
        )

    Z = monomer.symbols
    Z = np.array([constants.elem_to_z[z] for z in Z])

    R = monomer.geometry * constants.au2ang

    n = len(monomer.symbols)
    aQ = monomer.molecular_charge / n

    return (R, Z, aQ)


def dimerdata_to_qcel(RA, RB, ZA, ZB, aQA, aQB):
    """Construct a QCElemental dimer without translation or reorientation.

    Parameters
    ----------
    RA, RB : numpy.ndarray
        Coordinates in ångströms, one row of three values per atom.
    ZA, ZB : sequence of int
        Atomic numbers in coordinate order.
    aQA, aQB : int or float
        The type of **aQA** selects the convention for both fragments.
        For a Python or NumPy integer, supply two total charges. Otherwise
        supply two mean charges per atom.

    Returns
    -------
    qcelemental.models.Molecule
        Two singlet fragments, A followed by B. Geometry is stored in bohr.

    Raises
    ------
    AssertionError
        If either mean charge times its atom count differs from the
        nearest integer by at least ``1e-6``.
    """

    nA = RA.shape[0]
    nB = RB.shape[0]
    ZA = [int(z) for z in ZA]
    ZB = [int(z) for z in ZB]

    # if type of aQA is int, then tQA is just aQA
    if isinstance(aQA, int) or isinstance(aQA, np.integer):
        tQA = aQA
        tQB = aQB
    else:
        tQA = int(round(aQA * nA))
        tQB = int(round(aQB * nB))

        assert abs(tQA - aQA * nA) < 1e-6
        assert abs(tQB - aQB * nB) < 1e-6

    blockA = f"{tQA} {1}\n"
    for ia in range(nA):
        blockA += f"{constants.z_to_elem[ZA[ia]]} {RA[ia, 0]} {RA[ia, 1]} {RA[ia, 2]}\n"

    blockB = f"{tQB} {1}\n"
    for ib in range(nB):
        blockB += f"{constants.z_to_elem[ZB[ib]]} {RB[ib, 0]} {RB[ib, 1]} {RB[ib, 2]}\n"

    dimer = blockA + "--\n" + blockB + "no_com\nno_reorient\nunits angstrom"
    dimer = qcel.models.Molecule.from_data(dimer)
    return dimer


def monomerdata_to_qcel(R, Z, aQ, multiplicity=1):
    """Build a monomer from ångström coordinates and atomic numbers.

    Supply ``R`` of shape ``(n, 3)`` and ``Z`` of length n. The charge
    ``aQ`` is always per atom, even for integer inputs. The product
    ``n * aQ`` must be within ``1e-6`` of an integer. The returned
    QCElemental molecule preserves the input frame and defaults to a singlet.
    """

    n = R.shape[0]

    tQ = int(round(aQ * n))

    assert abs(tQ - aQ * n) < 1e-6

    block = f"{tQ} {int(multiplicity)}\n"
    for i in range(n):
        block += f"{constants.z_to_elem[Z[i]]} {R[i, 0]} {R[i, 1]} {R[i, 2]}\n"

    monomer = block + "no_com\nno_reorient\nunits angstrom"
    monomer = qcel.models.Molecule.from_data(monomer)
    return monomer


def load_bms_dimer(file):
    """Read a BMS XYZ file with a comma-separated energy header.

    Returns
    -------
    dimer : qcelemental.models.Molecule
        Two singlet fragments from the final geometry lines in ångströms.
    labels : numpy.ndarray
        Five float64 values from header fields 14 through 18 (zero-based):
        total, electrostatics, exchange, induction and dispersion, without
        unit conversion.

    Raises
    ------
    AssertionError
        If fragment charges do not sum to the total or the component sum
        differs from the total energy by at least ``1e-6``.
    """

    lines = open(file, "r").readlines()

    natom = int(lines[0].strip())
    dimerinfo = ("".join(lines[1:-natom])).split(",")
    geom = lines[-natom:]

    nA = int(dimerinfo[-1])
    TQ = int(dimerinfo[1])
    TQA = int(dimerinfo[2])
    TQB = int(dimerinfo[3])
    assert TQ == (TQA + TQB)

    e_tot_aug = float(dimerinfo[14])
    e_elst_aug = float(dimerinfo[15])
    e_exch_aug = float(dimerinfo[16])
    e_ind_aug = float(dimerinfo[17])
    e_disp_aug = float(dimerinfo[18])

    assert abs(e_tot_aug - (e_elst_aug + e_exch_aug + e_ind_aug + e_disp_aug)) < 1e-6

    blockA = f"{TQA} 1\n" + "".join(geom[:nA])
    blockB = f"{TQB} 1\n" + "".join(geom[nA:])
    dimer = blockA + "--\n" + blockB + "no_com\nno_reorient\nunits angstrom"
    dimer = qcel.models.Molecule.from_data(dimer)

    label = np.array([e_tot_aug, e_elst_aug, e_exch_aug, e_ind_aug, e_disp_aug])
    return dimer, label


def _monomer_atom_indices(indices, offset: int, natom: int) -> list[int]:
    """Map one-based dimer indices to a list of zero-based monomer positions.

    For historical All/All fragment rows, accept the entire monomer
    preceded by the immediately previous atom and discard that one extra
    index. Empty selections and other out-of-bounds indices raise ValueError.
    """
    atoms = np.asarray(indices, dtype=np.int64) - offset - 1
    if len(atoms) == natom + 1 and np.array_equal(atoms, np.arange(-1, natom)):
        atoms = atoms[1:]
    if len(atoms) == 0 or atoms.min() < 0 or atoms.max() >= natom:
        raise ValueError(
            f"fragment atoms {np.asarray(indices).tolist()} are not all in "
            f"{offset + 1} to {offset + natom}; count them from 1 over the "
            "whole dimer"
        )
    return atoms.tolist()


def load_dimer_dataset(
    file,
    max_size=None,
    columns=["Total_aug", "Elst_aug", "Exch_aug", "Ind_aug", "Disp_aug"],
    return_qcel_mols=True,
    return_qcel_mons=False,
    return_fragment_indices=False,
    random_seed_shuffle=None,
):
    """Read dimers and aligned energy labels from a trusted pandas pickle.

    Parameters
    ----------
    file : path-like
        Table with ``qcel_molecule`` or the six columns ``RA``, ``RB``,
        ``ZA``, ``ZB``, ``TQA``, ``TQB``. Molecules take precedence.
    max_size : int or None, optional
        Maximum rows after filtering missing labels and unsupported elements.
    columns : list of str, optional
        Required labels in output order. Defaults to total, electrostatics,
        exchange, induction and dispersion with the ``_aug`` suffix.
        Pass an empty list for zero label columns.
    return_qcel_mols : bool, optional
        Reconstruct dimers (default True) rather than return arrays.
    return_qcel_mons : bool, optional
        Return separate monomer lists instead, overriding ``return_qcel_mols``.
    return_fragment_indices : bool, optional
        In array mode, convert one-based ``Frag1_indices`` and
        ``Frag2_indices`` to zero-based indices local to A and B.
        Incompatible with ``return_qcel_mons``.
    random_seed_shuffle : int or None, optional
        Shuffle before truncation with this pandas random state.

    Returns
    -------
    tuple
        ``(dimers, labels)`` by default or ``(monAs, monBs, labels)``
        for monomers. Array mode returns ``(RA, RB, ZA, ZB, TQA, TQB,
        labels)`` and optionally appends the two lists of fragment indices.
        R holds per-fragment ``(n, 3)`` coordinates in ångströms, Z holds
        atomic numbers and TQ holds **total** charges. The molecule path
        uses float32 coordinates and int64 numbers. Labels retain table
        units and have one row per retained dimer.

    Raises
    ------
    KeyError
        If a requested label column is absent when filtering missing values.
    ValueError
        If a fragment selection is empty or outside its monomer, except
        for the recognized legacy whole-monomer selection.
    """

    df = pd.read_pickle(file)
    if len(columns) > 0:
        df.dropna(subset=columns, inplace=True)
    if random_seed_shuffle is not None:
        df = df.sample(frac=1, random_state=random_seed_shuffle).reset_index(drop=True)
    allowed_elements = constants.z_to_elem.keys()

    assert not ((return_qcel_mons == True) and (return_fragment_indices == True)), (
        "Cannot return both monomers and fragment indices simultaneously presently."
    )

    # if qcel_molecules is a column, use this as the source of truth to generate RA, RB, ZA, ZB, TQA, TQB
    if 'qcel_molecule' in df.columns:
        # Filter and truncate df itself, so the labels and fragment indices taken
        # from it below keep matching the geometries.
        n_rows = len(df)
        df = df[
            [
                all(z in allowed_elements for z in mol.atomic_numbers)
                for mol in df["qcel_molecule"]
            ]
        ]
        if len(df) != n_rows:
            print(f"  Removed {n_rows - len(df)} rows with invalid elements")
        if max_size is not None:
            df = df.head(max_size)
        N = len(df)

        def extract_mol_data(mol):
            # Slicing is ~100x faster than get_fragment, which revalidates.
            """Slice the first two fragments into float32 ångström arrays, int64 atomic
            numbers and total fragment charges.
            """
            geometry = np.asarray(mol.geometry, dtype=np.float32).reshape(-1, 3)
            geometry = geometry * np.float32(constants.au2ang)
            numbers = np.asarray(mol.atomic_numbers, dtype=np.int64)
            A, B = mol.fragments[:2]
            TQA, TQB = mol.fragment_charges[:2]
            return geometry[A], geometry[B], numbers[A], numbers[B], TQA, TQB

        rows = [extract_mol_data(mol) for mol in df["qcel_molecule"]]
        RA, RB, ZA, ZB, TQA, TQB = zip(*rows) if rows else ([], [], [], [], [], [])
    else:
        len_df_start = len(df)
        df = df[df["ZA"].apply(lambda x: all([z in allowed_elements for z in x]))].copy()
        df = df[df["ZB"].apply(lambda x: all([z in allowed_elements for z in x]))].copy()
        len_df_end = len(df)
        if len_df_start != len_df_end:
            print(f"  Removed {len_df_start - len_df_end} rows with invalid elements")
        N = len(df.index)

        if max_size is not None and max_size < N:
            df = df.head(max_size)
            N = max_size

        RA = df.RA.tolist()
        RB = df.RB.tolist()
        ZA = df.ZA.tolist()
        ZB = df.ZB.tolist()
        TQA = df.TQA.tolist()
        TQB = df.TQB.tolist()
    aQA = [TQA[i] / np.sum(ZA[i] > 0) for i in range(N)]
    aQB = [TQB[i] / np.sum(ZB[i] > 0) for i in range(N)]
    try:
        labels = df[columns].to_numpy()
    except Exception:
        labels = None

    if return_qcel_mons:
        monAs, monBs = [], []
        for i in range(N):
            monAs.append(monomerdata_to_qcel(RA[i], ZA[i], aQA[i]))
            monBs.append(monomerdata_to_qcel(RB[i], ZB[i], aQB[i]))
        return monAs, monBs, labels
    if return_qcel_mols:
        dimers = []
        for i in range(N):
            dimers.append(dimerdata_to_qcel(RA[i], RB[i], ZA[i], ZB[i], aQA[i], aQB[i]))

        return dimers, labels
    if return_fragment_indices:
        frag1_indices, frag2_indices = [], []
        for i, (frag1, frag2) in enumerate(
            zip(df["Frag1_indices"], df["Frag2_indices"])
        ):
            nA, nB = len(ZA[i]), len(ZB[i])
            try:
                frag1_indices.append(_monomer_atom_indices(frag1, 0, nA))
                frag2_indices.append(_monomer_atom_indices(frag2, nA, nB))
            except ValueError as error:
                raise ValueError(f"{file}, row {i}: {error}") from None
        return RA, RB, ZA, ZB, TQA, TQB, labels, frag1_indices, frag2_indices
    return RA, RB, ZA, ZB, TQA, TQB, labels


def load_atomic_module_graph_dataset(
    file, R_c=5.0, edge_function="Bessel", max_size=None
):
    """Build the legacy, independently shuffled graph and target loaders.

    Parameters
    ----------
    file : path-like
        Trusted pandas pickle with monomer columns ``R`` (ångströms),
        ``Z``, ``total_charge`` and ``cartesian_multipoles``.
    R_c : float, optional
        Strict distance cutoff in ångströms, default 5.
    edge_function : str, optional
        Only ``"Bessel"`` is implemented.
    max_size : int or None, optional
        Read only the first rows if specified.

    Returns
    -------
    tuple
        Two PyG loaders with batch size 32. The first holds atomic numbers,
        edge lists and dense radial features; the second holds multipoles.
        Their shuffles are independent: do not zip them to align targets.
    """

    def distance_matrix(r):
        """Return the square matrix of Euclidean distances in the input coordinate
        units.
        """
        v = np.sqrt(
            np.sum(np.square(r[:, np.newaxis, :] - r[np.newaxis, :, :]), axis=-1)
        )
        return v

    if edge_function == "Bessel":
        # @jit(nopython=True, parallel=True)
        def vec_func(R_ij):
            """Return a dense Bessel feature matrix and both orientations for every
            ordered nonself pair below the cutoff.
            """
            edge_feature_vector = np.zeros((len(R_ij), len(R_ij)), dtype=np.float64)
            edge_index = []
            for i in range(R_ij.shape[0]):
                for j in range(R_ij.shape[1]):
                    if i != j and R_ij[i, j] < R_c:
                        r_ij = R_ij[i, j]
                        edge_feature_vector[i, j] = (
                            np.sqrt(2 / R_c) * np.sin(np.pi * r_ij / R_c) / r_ij
                        )
                        edge_index.append([i, j])
                        edge_index.append([j, i])
            return edge_feature_vector, edge_index

        def edge_function_system(R, r_c):
            """Print the distances and return edge indices before features, using the
            enclosing cutoff rather than ``r_c``.
            """
            edge_index = []
            dis_matrix = distance_matrix(R)
            print("dis_matrix:", dis_matrix)
            edge_feature_vector, edge_index = vec_func(dis_matrix)

            return edge_index, edge_feature_vector

        def edge_function_R(Rs, Zs, r_c):
            # edge_indices = []
            """Build one graph per geometry, retaining the dense feature matrix as
            ``edge_attr``.
            """
            edge_feature_vectors = []
            dataset = []
            for i in range(len(Rs)):
                edge_index, edge_feature_vector = edge_function_system(Rs[i], r_c)
                zs = Zs[i]
                d = Data(x=zs, edge_attr=edge_feature_vector, edge_index=edge_index)
                print(d)
                dataset.append(d)
                # edge_indices.append(edge_index)
                # edge_feature_vectors.append(edge_feature_vector)
            # return edge_indices, edge_feature_vectors
            return dataset

    else:
        raise NotImplementedError(f"Edge function {edge_function} not implemented")

    df = pd.read_pickle(file)
    N = len(df.index)

    if max_size is not None and max_size < N:
        df = df.head(max_size)
        N = max_size
    print(df)

    R = df.R.tolist()
    Z = df.Z.tolist()
    TQ = df.total_charge.tolist()
    aQ = [TQ[i] / np.sum(Z[i] > 0) for i in range(N)]
    print(f"R: {R}")
    print(f"Z: {Z}")
    print(f"TQ: {TQ}")
    print(f"aQ: {aQ}")

    # Need edge_index [2, N] tensor for which nodes are connected (need to include bidirectionally) and edge_feature_vector [N, N]
    # edge_indices, edge_feature_vectors = edge_function_R(R, R_c)
    dataset = edge_function_R(R, Z, R_c)
    print(dataset)

    # print(f"edge_indices: {edge_indices}")
    # print(f"edge_feature_vectors: {edge_feature_vectors}")

    try:
        cartesian_multipoles = df["cartesian_multipoles"].to_numpy()
    except:
        cartesian_multipoles = None

    x_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    y_loader = DataLoader(
        [i for i in cartesian_multipoles], batch_size=32, shuffle=True
    )

    try:
        volume_ratios = df["volume_ratios"].to_numpy()
    except:
        volume_ratios = None

    try:
        valence_widths = df["valence_widths"].to_numpy()
    except:
        valence_widths = None

    monomers = []
    for i in range(N):
        monomers.append(monomerdata_to_qcel(R[i], Z[i], aQ[i]))
    return x_loader, y_loader


def load_monomer_dataset(
    file,
    max_size=None,
    R_label="R",
    Z_label="Z",
    TQ_label="TQ",
    cartesian_multipoles_label="cartesian_multipoles",
    hirshfeld_props=False,
    return_qcel_mons=False,
):
    """Read monomers and aligned atomic properties from a trusted pickle.

    Parameters
    ----------
    file : path-like
        Pandas table with one row per molecule. ``molecular_multiplicity``
        defaults to 1 if absent.
    max_size : int or None, optional
        Limit rows after Hirshfeld filtering and before molecule conversion.
    R_label, Z_label, TQ_label : str, optional
        Column names for ``(n, 3)`` ångström coordinates, atomic numbers
        and total charge. Defaults are ``R``, ``Z`` and ``TQ``.
    cartesian_multipoles_label : str or None, optional
        Required column unless disabled with None. The usual atomic-unit
        layout is charge, x/y/z dipoles, then xx/xy/xz/yy/yz/zz quadrupoles.
    hirshfeld_props : bool, optional
        Require ``volume ratios`` and ``valence widths``, drop rows with
        missing values there and append both properties.
    return_qcel_mons : bool, optional
        Ignored. Molecules are always returned.

    Returns
    -------
    tuple
        Lists of QCElemental monomers, multipole entries and total charges,
        followed in Hirshfeld mode by two NumPy arrays in the order above.
        The multipole list is empty if disabled. Failed molecule conversions
        are reported and skipped; missing required columns raise KeyError.
    """

    df = pd.read_pickle(file)
    N = len(df.index)
    print(f"Reading {file} with {N} rows")
    if hirshfeld_props:
        # drop rows with missing hirshfeld properties
        pre_drop_N = len(df.index)
        df = df.dropna(subset=["volume ratios", "valence widths"])
        post_drop_N = len(df.index)
        if pre_drop_N != post_drop_N:
            print(
                f"Dropped {pre_drop_N - post_drop_N} rows with missing hirshfeld properties"
            )
        N = post_drop_N 

    if max_size is not None and max_size < N:
        print("Truncating dataset to max_size:", max_size)
        df = df.head(max_size)
        N = max_size

    R = df[R_label].tolist()
    Z = df[Z_label].tolist()
    TQ = df[TQ_label].tolist()
    aQ = [TQ[i] / np.sum(Z[i] > 0) for i in range(N)]

    if "molecular_multiplicity" in df.columns:
        multiplicity = df["molecular_multiplicity"].tolist()
    else:
        multiplicity = [1] * N

    # cartesian_multipoles_in = df['multipoles_A'].to_numpy()
    if cartesian_multipoles_label is not None:
        cartesian_multipoles_in = df[cartesian_multipoles_label].to_numpy()
    else:
        cartesian_multipoles_in = None

    if hirshfeld_props:
        volume_ratios = df["volume ratios"].to_numpy()
        valence_widths = df["valence widths"].to_numpy()

    monomers = []
    cartesian_multipoles = []
    total_charge = []
    kept = []
    for i in range(N):
        # try will catch any errors in the data and skip that row
        try:
            monomers.append(
                monomerdata_to_qcel(R[i], Z[i], aQ[i], multiplicity[i])
            )
            total_charge.append(TQ[i])
            if cartesian_multipoles_in is not None:
                cartesian_multipoles.append(cartesian_multipoles_in[i])
            kept.append(i)
        except Exception as e:
            print(f"  Skipping monomer {i}: {type(e).__name__}: {e}")

    if hirshfeld_props:
        return (
            monomers,
            cartesian_multipoles,
            total_charge,
            volume_ratios[kept],
            valence_widths[kept],
        )

    return monomers, cartesian_multipoles, total_charge


if __name__ == "__main__":
    mol = qcel.models.Molecule.from_data(
        """
    0 1
    O 0.000000 0.000000 0.100000
    H 1.000000 0.000000 0.000000
    CL 0.000000 1.000000 0.400000
    --
    0 1
    O -4.100000 0.000000 0.000000
    H -3.100000 0.000000 0.200000
    O -4.100000 1.000000 0.100000
    H -4.100000 2.000000 0.100000
    no_com
    no_reorient
    units angstrom
    """
    )
    print(mol.to_string("psi4"))
    print(mol)

    data = qcel_to_dimerdata(mol)

    mol2 = dimerdata_to_qcel(*data)
    print(mol2.to_string("psi4"))
    print(mol2)

    mol3 = qcel.models.Molecule.from_data(
        """
    -2 1
    O -4.100000 0.000000 0.000000
    H -3.100000 0.000000 0.200000
    O -4.100000 1.000000 0.100000
    H -4.100000 2.000000 0.100000
    no_com
    no_reorient
    units angstrom
    """
    )

    R, Z, aQ = qcel_to_monomerdata(mol3)
    print(mol3)
    print(R)
    print(Z)
    print(aQ)

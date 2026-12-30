"""Predict multipoles, interaction energies and corrections from checkpoints.

The atom, AP-Net2 and delta routes check the Hugging Face cache first.
Set ``QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1`` before the first cache miss
to permit downloads in a noninteractive process. If downloads are disabled
or fail and no packaged copy exists, resolution raises ``RuntimeError``.
"""

import copy
import logging
import os
import sys
import warnings
from importlib import resources

import numpy as np
import pandas as pd
from qcelemental.models.molecule import Molecule

from apnet_pt.pt_datasets.dapnet_ds import clean_str_for_filename

from . import AtomModels
from . import AtomPairwiseModels
from . import atomic_datasets
from .hf_pretrained import (
    DEFAULT_APNET2_WEIGHTS,
    apnet2_weight_paths,
    apnet2_weight_set_size,
)

# model_dir = os.path.dirname(os.path.realpath(__file__)) + "/models/"
model_dir = resources.files("apnet_pt").joinpath("models")
HF_REPO_ID = "awallace3/qcmlforge"
DAPNET2_BACKBONE_PATHS = {
    "atom": "dapnet2/backbone/am_0.pt",
    "apnet2": "dapnet2/backbone/ap2_0.pt",
}
_DOWNLOAD_APPROVED = None
LOGGER = logging.getLogger(__name__)


def _hf_hub_download(rel_path: str, local_files_only: bool) -> str:
    """Look up one checkpoint in the Hub cache, optionally fetching it on a miss."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to load pretrained models. "
            "Install qcmlforge with dependencies or `pip install huggingface_hub`."
        ) from exc

    return hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=rel_path,
        local_files_only=local_files_only,
    )


def _packaged_model_path(rel_path: str) -> str | None:
    """Return the path under ``apnet_pt/models`` if the file exists, else None."""
    model_path = resources.files("apnet_pt").joinpath("models", *rel_path.split("/"))
    return str(model_path) if model_path.is_file() else None


def _allow_model_download(missing_paths: list[str]) -> bool:
    """Cache one decision per process from the environment or a terminal prompt."""
    global _DOWNLOAD_APPROVED

    if _DOWNLOAD_APPROVED is not None:
        return _DOWNLOAD_APPROVED

    env_value = os.getenv("QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED", "").strip().lower()
    if env_value in {"1", "true", "yes", "y"}:
        _DOWNLOAD_APPROVED = True
        LOGGER.info(
            "QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED enabled pretrained downloads from %s",
            HF_REPO_ID,
        )
        return True
    if env_value in {"0", "false", "no", "n"}:
        _DOWNLOAD_APPROVED = False
        LOGGER.info(
            "QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED disabled pretrained downloads from %s",
            HF_REPO_ID,
        )
        return False

    if not sys.stdin.isatty():
        _DOWNLOAD_APPROVED = False
        return False

    preview = ", ".join(missing_paths[:3])
    if len(missing_paths) > 3:
        preview += ", ..."
    try:
        answer = (
            input(
                "Pretrained model weights are not available locally and need to be "
                f"downloaded from https://huggingface.co/{HF_REPO_ID} "
                f"(missing: {preview}). Download now? [y/N]: "
            )
            .strip()
            .lower()
        )
    except (EOFError, KeyboardInterrupt):
        _DOWNLOAD_APPROVED = False
        return False
    _DOWNLOAD_APPROVED = answer in {"y", "yes"}
    return _DOWNLOAD_APPROVED


def _resolve_pretrained_paths(rel_paths: list[str]) -> dict[str, str]:
    """Map Hub names to cached, downloaded or packaged files in that priority order."""
    resolved = {}
    missing = []

    for rel_path in rel_paths:
        try:
            resolved[rel_path] = _hf_hub_download(rel_path, local_files_only=True)
        except ImportError:
            raise
        except Exception:
            missing.append(rel_path)

    if not missing:
        return resolved

    if not _allow_model_download(missing):
        for rel_path in missing:
            fallback = _packaged_model_path(rel_path)
            if fallback is not None:
                resolved[rel_path] = fallback
                continue
            raise RuntimeError(
                "Missing pretrained model in local cache. "
                "Set QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1 to auto-download, "
                f"or run interactively and accept download for '{rel_path}'."
            )
        return resolved

    for rel_path in missing:
        try:
            resolved[rel_path] = _hf_hub_download(rel_path, local_files_only=False)
        except ImportError:
            raise
        except Exception as exc:
            fallback = _packaged_model_path(rel_path)
            if fallback is not None:
                resolved[rel_path] = fallback
                continue
            raise RuntimeError(
                f"Unable to load pretrained model '{rel_path}' from "
                f"https://huggingface.co/{HF_REPO_ID}."
            ) from exc

    return resolved


# The only published fused APNet2_AM_MPNN checkpoints (``ap2-fused_ensemble/``)
# belong to the ``qcmlforge_v1`` generation: their atom weights predate the
# ``AtomMPNN`` scatter fix, and no fused counterpart of the current default
# ensemble exists yet.
FUSED_APNET2_WEIGHTS = "qcmlforge_v1"


def _check_fused_weights(weights: str) -> None:
    """Validate ``weights`` against the one fused ensemble that is published.

    The fused route ignores the weight-set registry and always loads
    ``ap2-fused_ensemble/``, so it cannot honour a ``weights=`` request. Asking
    for the default set warns instead of silently passing pre-fix weights off as
    the current default; asking for anything else with no fused counterpart
    raises.
    """
    if weights == FUSED_APNET2_WEIGHTS:
        return
    if weights == DEFAULT_APNET2_WEIGHTS:
        warnings.warn(
            f"ap2_fused=True has no {DEFAULT_APNET2_WEIGHTS!r} checkpoints, so "
            f"the {FUSED_APNET2_WEIGHTS!r} fused ensemble is loaded instead. "
            "Its atom weights predate the AtomMPNN scatter fix (0.4351 vs "
            "0.2043 kcal/mol total MAE on the paper's test split). Pass "
            "ap2_fused=False to use the default weights.",
            UserWarning,
            stacklevel=3,
        )
        return
    raise ValueError(
        f"weights={weights!r} has no fused ensemble; the fused "
        "APNet2_AM_MPNN state dict is incompatible with the separate "
        "atom/pair checkpoints. Pass ap2_fused=False."
    )


def atom_model_predict(
    mols: list[Molecule],
    compile: bool = True,
    batch_size: int = 3,
    return_mol_arrays: bool = True,
    weights: str = DEFAULT_APNET2_WEIGHTS,
    use_GPU: bool | None = None,
):
    """Average atom-centered multipoles over all members of one weight set.

    Parameters
    ----------
    mols : list of Molecule
        Nonempty sequence of QCElemental molecules, each treated as one graph.
    compile : bool, optional
        Compile each member after loading its weights (default True).
    batch_size : int, optional
        Molecules per forward pass, default 3.
    return_mol_arrays : bool, optional
        Split each property by molecule (default) rather than concatenate atoms.
    weights : str, optional
        AP-Net2 weight set, default ``"qcmlforge"``.
    use_GPU : bool or None, optional
        False selects CPU; None uses CUDA when available.

    Returns
    -------
    tuple
        Three lists of float64 arrays in input order: charges ``(n,)``,
        dipoles ``(n, 3)`` and quadrupoles ``(n, 3, 3)`` in atomic units
        for each molecule of n atoms. With ``return_mol_arrays=False``,
        returns three arrays with the combined atom axis and a fourth item:
        a list of exclusive end offsets, including the total atom count.
    """
    num_models = apnet2_weight_set_size(weights)
    atom_rel_paths = [
        apnet2_weight_paths(i, weights)["atom"] for i in range(num_models)
    ]
    model_paths = _resolve_pretrained_paths(atom_rel_paths)
    am = AtomModels.ap2_atom_model.AtomModel(
        pre_trained_model_path=model_paths[atom_rel_paths[0]],
        use_GPU=use_GPU,
    )
    models = [copy.deepcopy(am) for _ in range(num_models)]
    for i in range(1, num_models):
        models[i].set_pretrained_model(
            model_path=model_paths[atom_rel_paths[i]],
        )
    if compile:
        # Compile after loading: state dicts have no ``_orig_mod.`` prefix, so
        # loading into an already-compiled module fails on missing keys.
        print("Compiling models...")
        for model in models:
            model.compile_model()
    print("Processing mols...")
    data = [
        atomic_datasets.qcel_mon_to_pyg_data(mol, r_cut=am.model.r_cut) for mol in mols
    ]
    batched_data = [
        atomic_datasets.atomic_collate_update_no_target(data[i : i + batch_size])
        for i in range(0, len(data), batch_size)
    ]
    print("Predicting...")
    atom_count = sum([len(d.x) for d in data])
    pred_qs = np.zeros((atom_count))
    pred_ds = np.zeros((atom_count, 3))
    pred_qps = np.zeros((atom_count, 3, 3))
    atom_idx = 0
    mol_ids = []
    for batch in batched_data:
        # Intermediates which get averaged from num_models
        qs_t = np.zeros((len(batch.x)))
        ds_t = np.zeros((len(batch.x), 3))
        qps_t = np.zeros((len(batch.x), 3, 3))
        for i in range(num_models):
            q, d, qp, _ = models[i].predict_multipoles_batch(
                batch,
                isolate_predictions=False,
            )
            qs_t += q.numpy()
            ds_t += d.numpy()
            qps_t += qp.numpy()
        qs_t /= num_models
        ds_t /= num_models
        qps_t /= num_models
        pred_qs[atom_idx : atom_idx + len(batch.x)] = qs_t
        pred_ds[atom_idx : atom_idx + len(batch.x)] = ds_t
        pred_qps[atom_idx : atom_idx + len(batch.x)] = qps_t
        unique_values, repeats = np.unique(
            [batch.molecule_ind[i] for i in range(len(batch.molecule_ind))],
            return_counts=True,
        )
        mol_id_ranges = []
        for i in repeats:
            mol_id_ranges.append(int(i) + atom_idx)
            atom_idx += int(i)
        mol_ids.extend(mol_id_ranges)
    if return_mol_arrays:
        # Drop the final mol_ids because the split will take the full last
        # slice
        pred_qs = np.split(pred_qs, mol_ids[:-1])
        pred_ds = np.split(pred_ds, mol_ids[:-1])
        pred_qps = np.split(pred_qps, mol_ids[:-1])
        return pred_qs, pred_ds, pred_qps
    return pred_qs, pred_ds, pred_qps, mol_ids


def apnet2_model_predict(
    mols: list[Molecule],
    compile: bool = True,
    batch_size: int = 16,
    ensemble_model_dir: str = model_dir,
    ap2_fused: bool = False,
    weights: str = DEFAULT_APNET2_WEIGHTS,
    use_GPU: bool | None = None,
):
    """Average interaction energies over AP-Net2 checkpoints.

    Parameters
    ----------
    mols : list of Molecule
        QCElemental dimers with two fragments each.
    compile : bool, optional
        Compile the loaded models (default True).
    batch_size : int, optional
        Dimers per forward pass, default 16.
    ensemble_model_dir : str, optional
        Unused. Checkpoints are resolved by repository-relative name.
    ap2_fused : bool, optional
        False (default) uses matched atom and pair models. The experimental
        fused route averages four copies loaded from members 1, 1, 2 and 3.
    weights : str, optional
        ``"qcmlforge"`` (default), ``"qcmlforge_v1"`` or ``"ap2_tf_paper"``.
        Only v1 has fused weights. Fused inference warns and substitutes v1
        for the default, and rejects the paper weights with ``ValueError``.
    use_GPU : bool or None, optional
        False forces CPU; None selects CUDA when available.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape ``(len(mols), 5)`` in kcal/mol. Each row
        contains total, electrostatics, exchange, induction and dispersion.
        The total is the sum of the four components, up to rounding.
    """
    if ap2_fused:
        _check_fused_weights(weights)
        num_models = 4
        additional_models_start = 2
        model_paths = _resolve_pretrained_paths(
            ["ap2-fused_ensemble/ap2_1.pt"]
            + [f"ap2-fused_ensemble/ap2_{i}.pt" for i in range(2, num_models)]
        )
        ap2 = AtomPairwiseModels.apnet2_fused.APNet2_AM_Model(
            pre_trained_model_path=model_paths["ap2-fused_ensemble/ap2_1.pt"],
            use_GPU=use_GPU,
        )
    else:
        num_models = apnet2_weight_set_size(weights)
        additional_models_start = 1
        rel_paths = [apnet2_weight_paths(i, weights) for i in range(num_models)]
        model_paths = _resolve_pretrained_paths(
            [rel["pair"] for rel in rel_paths]
            + [rel["atom"] for rel in rel_paths]
        )
        ap2 = AtomPairwiseModels.apnet2.APNet2Model(
            pre_trained_model_path=model_paths[rel_paths[0]["pair"]],
            atom_model_pre_trained_path=model_paths[rel_paths[0]["atom"]],
            use_GPU=use_GPU,
        )
    models = [copy.deepcopy(ap2) for _ in range(num_models)]
    for i in range(additional_models_start, num_models):
        if ap2_fused:
            models[i].set_pretrained_model(
                ap2_model_path=model_paths[f"ap2-fused_ensemble/ap2_{i}.pt"]
            )
        else:
            models[i].set_pretrained_model(
                ap2_model_path=model_paths[rel_paths[i]["pair"]],
                am_model_path=model_paths[rel_paths[i]["atom"]],
            )
    if compile:
        # Compile after loading: state dicts have no ``_orig_mod.`` prefix, so
        # loading into an already-compiled module fails on missing keys.
        print("Compiling models...")
        for model in models:
            model.compile_model()
    pred_IEs = np.zeros((len(mols), 5))
    print("Processing mols...")
    for i in range(num_models):
        IEs = models[i].predict_qcel_mols(
            mols,
            batch_size=batch_size,
        )
        pred_IEs[:, 1:] += IEs
        pred_IEs[:, 0] += np.sum(IEs, axis=1)
    pred_IEs /= num_models
    return pred_IEs


def apnet2_model_predict_pairs(
    mols: list[Molecule],
    compile: bool = True,
    batch_size: int = 16,
    ensemble_model_dir: str = model_dir,
    fAs: list[dict[str, list[int]]] | None = None,
    fBs: list[dict[str, list[int]]] | None = None,
    print_results: bool = False,
    ap2_fused: bool = True,
    weights: str = DEFAULT_APNET2_WEIGHTS,
    use_GPU: bool | None = None,
):
    """Sum AP-Net2 atom-pair contributions over named groups of atoms.

    Parameters
    ----------
    mols : list of Molecule
        QCElemental dimers, with all atoms of A before those of B.
    compile : bool, optional
        Compile each model after loading (default True).
    batch_size : int, optional
        Number of dimers per batch, default 16.
    ensemble_model_dir : str, optional
        Unused; this does not override checkpoint resolution.
    fAs, fBs : list of dict
        Required, one mapping per dimer from group name to a nonempty list
        of **one-based dimer** atom numbers. For two waters, for example,
        use ``fAs=[{"A": [1, 2, 3]}]`` and ``fBs=[{"B": [4, 5, 6]}]``.
    print_results : bool, optional
        Print a formatted table. Group indices and molecules are printed
        even when False.
    ap2_fused : bool, optional
        Defaults to True here, unlike :func:`apnet2_model_predict`. Set
        False for the separate atom and pair ensemble.
    weights : str, optional
        Defaults to ``"qcmlforge"``. Fused inference warns and uses
        ``"qcmlforge_v1"`` instead (members 1, 1, 2, 3).
    use_GPU : bool or None, optional
        False forces CPU; None selects CUDA when available.

    Returns
    -------
    energies : numpy.ndarray
        Float64 ``(N, 5)`` array in kcal/mol: total, electrostatics,
        exchange, induction and dispersion for each of N dimers.
    pairs : list of numpy.ndarray
        One ``(4, nA, nB)`` array per dimer in the same component order
        without the total. Atom axes are zero-based and local to each monomer.
    groups : pandas.DataFrame
        One row per group combination in dimer and mapping order. Columns
        are ``fA-fB``, ``total``, ``elst``, ``exch``, ``indu``, ``disp``.
        All energies are in kcal/mol. There is no dimer ID column.

    Raises
    ------
    AssertionError
        If either mapping list is None or a B index is at most nA.
    ValueError
        If the requested weight set is unknown or unavailable for fusion
        (except for the default fallback).
    """
    if ap2_fused:
        _check_fused_weights(weights)
    assert fAs is not None, (
        "fAs must be provided. Example: [{'Methyl1_A': [1, 2, 7, 8], 'Methyl2_A': [3, 4, 5, 6]}...]"
    )
    assert fBs is not None, (
        "fBs must be provided, Example: [{'Peptide_B': [9, 10, 11, 16, 26], 'T-Butyl_B': [12, 13, 14, 15]}...]"
    )
    if ap2_fused:
        # Note: experimental, not finalized
        additional_models_start = 2
        num_models = 4
        model_paths = _resolve_pretrained_paths(
            ["ap2-fused_ensemble/ap2_1.pt"]
            + [f"ap2-fused_ensemble/ap2_{i}.pt" for i in range(2, num_models)]
        )
        ap2 = AtomPairwiseModels.apnet2_fused.APNet2_AM_Model(
            pre_trained_model_path=model_paths["ap2-fused_ensemble/ap2_1.pt"],
            use_GPU=use_GPU,
        )
    else:
        # models[0] is member 0, so loading must start at 1; starting at 2
        # double-counted member 0 and dropped member 1.
        additional_models_start = 1
        num_models = apnet2_weight_set_size(weights)
        rel_paths = [apnet2_weight_paths(i, weights) for i in range(num_models)]
        model_paths = _resolve_pretrained_paths(
            [rel["pair"] for rel in rel_paths]
            + [rel["atom"] for rel in rel_paths]
        )
        ap2 = AtomPairwiseModels.apnet2.APNet2Model(
            pre_trained_model_path=model_paths[rel_paths[0]["pair"]],
            atom_model_pre_trained_path=model_paths[rel_paths[0]["atom"]],
            use_GPU=use_GPU,
        )
    models = [copy.deepcopy(ap2) for _ in range(num_models)]
    for i in range(additional_models_start, num_models):
        if ap2_fused:
            models[i].set_pretrained_model(
                ap2_model_path=model_paths[f"ap2-fused_ensemble/ap2_{i}.pt"]
            )
        else:
            models[i].set_pretrained_model(
                ap2_model_path=model_paths[rel_paths[i]["pair"]],
                am_model_path=model_paths[rel_paths[i]["atom"]],
            )
    if compile:
        # Compile after loading: state dicts have no ``_orig_mod.`` prefix, so
        # loading into an already-compiled module fails on missing keys.
        print("Compiling models...")
        for model in models:
            model.compile_model()
    pred_IEs = np.zeros((len(mols), 5))
    print("Processing mols...")
    IEs, pairwise_energies = models[0].predict_qcel_mols(
        mols,
        batch_size=batch_size,
        return_pairs=True,
    )
    pred_IEs[:, 1:] += IEs
    pred_IEs[:, 0] += np.sum(IEs, axis=1)
    for model_idx in range(1, num_models):
        IEs, pairs = models[model_idx].predict_qcel_mols(
            mols,
            batch_size=batch_size,
            return_pairs=True,
        )
        for pair_idx in range(len(pairs)):
            for component_idx in range(len(pairs[pair_idx])):
                pairwise_energies[pair_idx][component_idx] += pairs[pair_idx][
                    component_idx
                ]
        pred_IEs[:, 1:] += IEs
        pred_IEs[:, 0] += np.sum(IEs, axis=1)
    for pair_idx in range(len(pairwise_energies)):
        for component_idx in range(len(pairwise_energies[pair_idx])):
            pairwise_energies[pair_idx][component_idx] /= num_models
    pred_IEs /= num_models

    data_dict = {
        # 'mol': [],
        "fA-fB": [],
        "total": [],
        "elst": [],
        "exch": [],
        "indu": [],
        "disp": [],
    }
    for i, mol in enumerate(mols):
        if print_results:
            # Analyze results
            print(f"")
            header = f"""==> AP2-FSAPT <==
monA-monB full IE: {pred_IEs[i]}

 Frag1      Frag2         Elst       Exch       Ind        Disp       Total
            """
            print(header)
        monA = mol.get_fragment([0])
        monB = mol.get_fragment([1])
        nA = len(monA.atomic_numbers)
        nB = len(monB.atomic_numbers)
        for kA, vA in fAs[i].items():
            for kB, vB in fBs[i].items():
                print(f"{kA}, {vA}, {kB}, {vB}")
                print(monA, nA, monB, nB)
                assert min(vB) > nA, (
                    "fB atom indices must be for fragment B. min(vB) <= nA, meaning atom index in fragment A. Please check your input."
                )
                elst_sum = 0.0
                exch_sum = 0.0
                indu_sum = 0.0
                disp_sum = 0.0
                total_sum = 0.0
                for iA in vA:
                    for iB in vB:
                        # Subtract 1 to convert to 0-based indexing
                        elst_sum += pairwise_energies[i][0, iA - 1, iB - nA - 1]
                        exch_sum += pairwise_energies[i][1, iA - 1, iB - nA - 1]
                        indu_sum += pairwise_energies[i][2, iA - 1, iB - nA - 1]
                        disp_sum += pairwise_energies[i][3, iA - 1, iB - nA - 1]
                total_sum = elst_sum + exch_sum + indu_sum + disp_sum
                if print_results:
                    print(
                        f"{kA:10s} {kB:10s} {elst_sum:10.6f} {exch_sum:10.6f} "
                        f"{indu_sum:10.6f} {disp_sum:10.6f} {total_sum:10.6f}"
                    )
                # data_dict["mol"].append(mol)
                data_dict["fA-fB"].append(f"{kA}-{kB}")
                data_dict["elst"].append(elst_sum)
                data_dict["exch"].append(exch_sum)
                data_dict["indu"].append(indu_sum)
                data_dict["disp"].append(disp_sum)
                data_dict["total"].append(total_sum)
    df = pd.DataFrame(data_dict)
    return pred_IEs, pairwise_energies, df


def apnet3_model_predict_pairs(
    mols: list[Molecule],
    compile: bool = True,
    batch_size: int = 16,
    ensemble_model_dir: str = model_dir,
    fAs: list[dict[str, list[int]]] | None = None,
    fBs: list[dict[str, list[int]]] | None = None,
    print_results: bool = False,
):
    """Evaluate one experimental AP-Net3 model on named atom groups.

    This requires local test checkpoints in ``tests/test_models/ap3_ensemble_0``;
    it does not resolve published weights. Neither ``compile`` nor
    ``ensemble_model_dir`` is used.

    Parameters
    ----------
    mols : list of Molecule
        QCElemental dimers with fragment A first.
    compile : bool, optional
        Ignored.
    batch_size : int, optional
        Dimers per prediction batch, default 16.
    ensemble_model_dir : str, optional
        Ignored.
    fAs, fBs : list of dict
        Required group names and one-based dimer indices, as for
        :func:`apnet2_model_predict_pairs`.
    print_results : bool, optional
        Print geometries and group energies in addition to progress messages.

    Returns
    -------
    tuple
        Dimer energies, atom-pair arrays and group DataFrame in the layout
        of :func:`apnet2_model_predict_pairs`, without ensemble averaging.
    """

    current_file_path = os.path.dirname(os.path.realpath(__file__))
    am_path = f"{current_file_path}/../../tests/test_models/ap3_ensemble_0/am_3.pt"
    at_hf_vw_path = (
        f"{current_file_path}/../../tests/test_models/ap3_ensemble_0/am_h+1_3.pt"
    )
    at_elst_path = (
        f"{current_file_path}/../../tests/test_models/ap3_ensemble_0/am_elst_h+1_3.pt"
    )
    ap3_path = f"{current_file_path}/../../tests/test_models/ap3_ensemble_0/ap3_.pt"
    print("THIS MODEL IS EXPERIMENTAL AND MAY NOT YIELD ACCURATE RESULTS")
    atom_type_hf_vw_model = AtomPairwiseModels.mtp_mtp.AtomTypeParamModel(
        ds_root=None,
        use_GPU=False,
        ignore_database_null=True,
        atom_model_pre_trained_path=am_path,
        pre_trained_model_path=at_hf_vw_path,
    )
    atom_type_elst_model = AtomPairwiseModels.mtp_mtp.AM_DimerParam_Model(
        ds_root=None,
        use_GPU=False,
        ignore_database_null=True,
        atom_model=atom_type_hf_vw_model.model,
        atom_model_type="AtomTypeParamNN",
        pre_trained_model_path=at_elst_path,
    )

    # Initialize AP3 model for FSAPT training

    ap3 = AtomPairwiseModels.apnet3_fused.APNet3_AtomType_Model(
        # ds_root=temp_dir,
        ds_root=None,
        atom_type_model=atom_type_hf_vw_model.model,
        dimer_prop_model=atom_type_elst_model.dimer_model,
        am_dimer_param_model=atom_type_elst_model,
        use_precomputed_classical=False,
        ignore_database_null=True,
        ds_spec_type=6,  # NOTE spec_type 5 for FSAPT
        ds_type="fsapt_energies",  # Important: set ds_type for FSAPT
        pre_trained_model_path=ap3_path,
    )
    assert fAs is not None, (
        "fAs must be provided. Example: [{'Methyl1_A': [1, 2, 7, 8], 'Methyl2_A': [3, 4, 5, 6]}...]"
    )
    assert fBs is not None, (
        "fBs must be provided, Example: [{'Peptide_B': [9, 10, 11, 16, 26], 'T-Butyl_B': [12, 13, 14, 15]}...]"
    )
    pred_IEs = np.zeros((len(mols), 5))
    print("Processing mols...")
    IEs, pairwise_energies = ap3.predict_qcel_mols(
        mols,
        batch_size=batch_size,
        return_pairs=True,
    )
    pred_IEs[:, 1:] += IEs
    pred_IEs[:, 0] += np.sum(IEs, axis=1)

    data_dict = {
        "fA-fB": [],
        "total": [],
        "elst": [],
        "exch": [],
        "indu": [],
        "disp": [],
    }
    for i, mol in enumerate(mols):
        if print_results:
            # Analyze results
            print(f"")
            header = f"""==> AP2-FSAPT <==
monA-monB full IE: {pred_IEs[i]}

 Frag1      Frag2         Elst       Exch       Ind        Disp       Total
            """
            print(header)
        if print_results:
            print(mol.to_string("psi4"))
        monA = mol.get_fragment([0])
        nA = len(monA.atomic_numbers)
        for kA, vA in fAs[i].items():
            for kB, vB in fBs[i].items():
                assert min(vB) > nA, (
                    "fB atom indices must be for fragment B. min(vB) <= nA, meaning atom index in fragment A. Please check your input."
                )
                elst_sum = 0.0
                exch_sum = 0.0
                indu_sum = 0.0
                disp_sum = 0.0
                total_sum = 0.0
                for iA in vA:
                    for iB in vB:
                        # Subtract 1 to convert to 0-based indexing
                        elst_sum += pairwise_energies[i][0, iA - 1, iB - nA - 1]
                        exch_sum += pairwise_energies[i][1, iA - 1, iB - nA - 1]
                        indu_sum += pairwise_energies[i][2, iA - 1, iB - nA - 1]
                        disp_sum += pairwise_energies[i][3, iA - 1, iB - nA - 1]
                total_sum = elst_sum + exch_sum + indu_sum + disp_sum
                if print_results:
                    print(
                        f"{kA:10s} {kB:10s} {elst_sum:10.6f} {exch_sum:10.6f} "
                        f"{indu_sum:10.6f} {disp_sum:10.6f} {total_sum:10.6f}"
                    )
                # data_dict["mol"].append(mol)
                data_dict["fA-fB"].append(f"{kA}-{kB}")
                data_dict["elst"].append(elst_sum)
                data_dict["exch"].append(exch_sum)
                data_dict["indu"].append(indu_sum)
                data_dict["disp"].append(disp_sum)
                data_dict["total"].append(total_sum)
    df = pd.DataFrame(data_dict)
    return pred_IEs, pairwise_energies, df


DAPNET2_PRETRAINED_MODEL_FILENAMES = [
    "B2PLYP-D2aug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "B2PLYP-D3aug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "B2PLYP-D3aug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "B2PLYPaug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "B2PLYPaug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "B3LYP-D2aug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "B3LYP-D3BJ_adz_CCSD_LP_T_RP_CBSCP.pt",
    "B3LYP-D3aug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "B3LYP-D3aug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "B3LYPaug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "B3LYPaug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "B97-D2aug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "B97-D3aug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "B97-D3aug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "B97aug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "CCSD-F12aaug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "CCSD-F12baug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "CCSD_LP_T_RP_-F12aaug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "CCSD_LP_T_RP_-F12baug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "DW-CCSD_LP_T_RP_-F12aug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "DW-MP2aug-cc-pVDTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "DW-MP2aug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "DW-MP2aug-cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "DW-MP2aug-cc-pVTQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "DW-MP2aug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "DW-MP2cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "HF-CABSaug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "HFaug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "HFaug-cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "HFaug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "HFcc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "M05-2Xaug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "M05-2Xaug-cc-pVDZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "MP2-F12aug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "MP2aug-cc-pVDTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "MP2aug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "MP2aug-cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "MP2aug-cc-pVTQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "MP2aug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "MP2cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "PBE-D2aug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "PBE-D3BJ_adz_CCSD_LP_T_RP_CBSCP.pt",
    "PBE-D3aug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "PBE-D3aug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "PBEH3C_adz_CCSD_LP_T_RP_CBSCP.pt",
    "PBEaug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "PBEaug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "SAPT0aug-cc-pVDZSA_CCSD_LP_T_RP_CBSCP.pt",
    "SAPT0jun-cc-pVDZSA_CCSD_LP_T_RP_CBSCP.pt",
    "SAPT2aug-cc-pVDZSA_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-CCSD-F12aaug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-CCSD-F12baug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-MP2-F12aug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-MP2aug-cc-pVDTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-MP2aug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-MP2aug-cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-MP2aug-cc-pVTQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-MP2aug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-MP2cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS-SAPT0jun-cc-pVDZSA_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_MI_RP_-CCSD-F12aaug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_MI_RP_-CCSD-F12baug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_MI_RP_-MP2aug-cc-pVDTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_MI_RP_-MP2aug-cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_MI_RP_-MP2aug-cc-pVTQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_MI_RP_-MP2aug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_MI_RP_-MP2cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_N_RP_-MP2-F12aug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_N_RP_-MP2aug-cc-pVDTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_N_RP_-MP2aug-cc-pVDZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_N_RP_-MP2aug-cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_N_RP_-MP2aug-cc-pVTQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_N_RP_-MP2aug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "SCS_LP_N_RP_-MP2cc-pVQZCP_CCSD_LP_T_RP_CBSCP.pt",
    "sSAPT0aug-cc-pVDZSA_CCSD_LP_T_RP_CBSCP.pt",
    "sSAPT0jun-cc-pVDZSA_CCSD_LP_T_RP_CBSCP.pt",
    "wB97X-Daug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "wB97X-Daug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
    "wB97X-Vaug-cc-pVTZCP_CCSD_LP_T_RP_CBSCP.pt",
    "wB97X-Vaug-cc-pVTZunCP_CCSD_LP_T_RP_CBSCP.pt",
]


_DAPNET2_BASIS_NAMES = (
    "aug-cc-pVDTZ",
    "aug-cc-pVTQZ",
    "aug-cc-pVDZ",
    "aug-cc-pVTZ",
    "aug-cc-pVQZ",
    "jun-cc-pVDZ",
    "cc-pVQZ",
)
_DAPNET2_CP_LABELS = ("unCP", "CP", "SA")
_DAPNET2_TARGET_SUFFIX = f"_{clean_str_for_filename('CCSD(T)/CBS/CP')}.pt"


def _decode_dapnet2_method(method: str) -> str:
    """Restore parentheses and plus signs in a checkpoint's method label."""
    return method.replace("_LP_", "(").replace("_RP_", ")").replace("plus", "+")


def _format_dapnet2_level_of_theory(filename: str) -> str:
    """Parse a source level ending in a known basis and correction or ``_adz``."""
    level = filename.removesuffix(_DAPNET2_TARGET_SUFFIX)
    if level.endswith("_adz"):
        return f"{_decode_dapnet2_method(level.removesuffix('_adz'))}/adz"

    for basis in _DAPNET2_BASIS_NAMES:
        basis_start = level.rfind(basis)
        if basis_start < 1:
            continue
        cp_label = level[basis_start + len(basis) :]
        if cp_label in _DAPNET2_CP_LABELS:
            method = _decode_dapnet2_method(level[:basis_start])
            return f"{method}/{basis}/{cp_label}"

    raise ValueError(f"Cannot parse dAPNet2 level from checkpoint {filename!r}")


DAPNET2_PRETRAINED_LEVELS = {
    _format_dapnet2_level_of_theory(name): name
    for name in DAPNET2_PRETRAINED_MODEL_FILENAMES
}


def dapnet2_levels_of_theory_pretrained() -> list[str]:
    """List the source levels accepted as ``m1`` for published corrections.

    Most use ``method/basis/correction`` notation. Short labels such as
    ``B3LYP-D3BJ/adz`` have no correction suffix. This lists registered
    names, not locally cached files.
    """
    return list(DAPNET2_PRETRAINED_LEVELS)


def _resolve_dapnet2_pretrained_path(m1: str, m2: str) -> str:
    """Try both filename conventions and registered aliases before raising RuntimeError."""
    m1_clean = clean_str_for_filename(m1)
    m2_clean = clean_str_for_filename(m2)
    rel_paths = [
        f"dapnet2/{m1_clean}_to_{m2_clean}_0.pt",
        f"dapnet2/{m1_clean}_{m2_clean}.pt",
    ]
    rel_paths.extend(
        f"dapnet2/{filename}"
        for level, filename in DAPNET2_PRETRAINED_LEVELS.items()
        if m1 == level
        or m1_clean == filename.removesuffix(_DAPNET2_TARGET_SUFFIX)
    )

    errors = []
    for rel_path in dict.fromkeys(rel_paths):
        try:
            return _resolve_pretrained_paths([rel_path])[rel_path]
        except RuntimeError as exc:
            errors.append(str(exc))

    raise RuntimeError(
        f"Pretrained dAPNet2 model for m1={m1!r}, m2={m2!r} not found. "
        "Available m1 values include: "
        f"{dapnet2_levels_of_theory_pretrained()}"
    ) from RuntimeError("\n".join(errors))


def dapnet2_model_predict(
    mols: list[Molecule],
    m1: str,
    m2: str,
    compile: bool = True,
    pre_trained_model_path: str = None,
    batch_size: int = 16,
    use_GPU: bool = None,
) -> np.ndarray:
    """Predict a signed interaction-energy error, not a corrected total.

    Parameters
    ----------
    mols : list of Molecule
        Two-fragment QCElemental dimers.
    m1 : str
        Source level from :func:`dapnet2_levels_of_theory_pretrained`.
    m2 : str
        Target level. Published models require ``"CCSD(T)/CBS/CP"``.
    compile : bool, optional
        Unused; the function does not call the harness compilation method.
    pre_trained_model_path : str or None, optional
        Local delta checkpoint. Supplying a path bypasses both level names
        but does not replace the pretrained atom and AP-Net2 backbones.
    batch_size : int, optional
        Dimers per batch, default 16.
    use_GPU : bool or None, optional
        False forces CPU; None uses CUDA when available.

    Returns
    -------
    numpy.ndarray
        Float64 vector of length ``len(mols)``. For published weights,
        the training target is ``E(m1) - E(m2)`` in kcal/mol. Subtract
        this estimate from the source energy to approximate the target.

    Raises
    ------
    ValueError
        If no explicit delta path is given and the target is unsupported.
    RuntimeError
        If the required pretrained files cannot be resolved.
    """
    base_model_paths = _resolve_pretrained_paths(
        list(DAPNET2_BACKBONE_PATHS.values())
    )
    atom_model_path = base_model_paths[DAPNET2_BACKBONE_PATHS["atom"]]
    apnet2_model_path = base_model_paths[DAPNET2_BACKBONE_PATHS["apnet2"]]
    atom_model = AtomModels.ap2_atom_model.AtomModel(
        ds_root=None,
        ignore_database_null=True,
        use_GPU=use_GPU,
    ).set_pretrained_model(model_path=atom_model_path)
    apnet2 = AtomPairwiseModels.apnet2.APNet2Model(
        atom_model=atom_model.model,
        use_GPU=use_GPU,
    ).set_pretrained_model(
        ap2_model_path=apnet2_model_path,
        am_model_path=atom_model_path,
    )
    apnet2.model.return_hidden_states = True
    if pre_trained_model_path is None:
        if m2 != "CCSD(T)/CBS/CP":
            raise ValueError("Pretrained models only predict m2=CCSD(T)/CBS/CP")
        pre_trained_model_path = _resolve_dapnet2_pretrained_path(m1, m2)
    dapnet2 = AtomPairwiseModels.dapnet2.dAPNet2Model(
        atom_model=atom_model,
        apnet2_model=apnet2,
        pre_trained_model_path=pre_trained_model_path,
        use_GPU=use_GPU,
    )
    return dapnet2.predict_qcel_mols(mols, batch_size=batch_size)

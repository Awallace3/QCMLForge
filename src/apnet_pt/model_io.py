"""Save and inspect PyTorch checkpoints without constructing a model.

A v2 checkpoint contains ``checkpoint_version``, ``model_state_dict``,
``config``, ``model_type`` and ``metadata``. Optional ``submodels`` map
names to nested state, configuration and type dictionaries. Legacy files
can also contain a bare state dictionary.
"""

import warnings
from datetime import datetime
from typing import Any

import torch
import torch.nn as nn

from . import __version__

# Current checkpoint version
CHECKPOINT_VERSION = 2


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return ``model.module`` if present, otherwise the original model; unwrap only one
    level.
    """
    if hasattr(model, "module"):
        return model.module
    return model


def strip_prefix_from_state_dict(
    state_dict: dict[str, Any], prefix: str = "_orig_mod."
) -> dict[str, Any]:
    """Copy a state mapping, removing one leading occurrence of the prefix from each
    matching key.
    """
    new_state_dict = {}
    for key, value in state_dict.items():
        if key.startswith(prefix):
            new_key = key[len(prefix) :]
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value
    return new_state_dict


def add_prefix_to_state_dict(
    state_dict: dict[str, Any], prefix: str = "_orig_mod."
) -> dict[str, Any]:
    """Copy a state mapping, prepending the prefix only to keys that lack it."""
    new_state_dict = {}
    for key, value in state_dict.items():
        if not key.startswith(prefix):
            new_key = prefix + key
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value
    return new_state_dict


def get_checkpoint_version(checkpoint: dict[str, Any]) -> int:
    """Read ``checkpoint_version`` without validation, assuming version 1 when absent."""
    return checkpoint.get("checkpoint_version", 1)


def create_checkpoint(
    model: nn.Module,
    config: dict[str, Any],
    model_type: str,
    submodels: dict[str, dict] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect the current model state and reconstruction settings.

    Parameters
    ----------
    model : torch.nn.Module
        Network, optionally wrapped. Leading ``_orig_mod.`` is stripped.
    config : dict
        Constructor settings to store alongside the weights.
    model_type : str
        Architecture identifier used when checking compatibility.
    submodels : dict or None, optional
        Named nested checkpoints. Omitted from the result if empty.
    metadata : dict or None, optional
        Extra fields overriding the default package version and local timestamp.

    Returns
    -------
    dict
        Versioned checkpoint, not a file. State tensors can share storage
        with the model; save before further training to retain this state.
    """
    unwrapped = unwrap_model(model)
    state_dict = unwrapped.state_dict()
    state_dict = strip_prefix_from_state_dict(state_dict)

    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_state_dict": state_dict,
        "config": config,
        "model_type": model_type,
        "metadata": {
            "apnet_version": __version__,
            "save_date": datetime.now().isoformat(),
            **(metadata or {}),
        },
    }

    if submodels:
        checkpoint["submodels"] = submodels

    return checkpoint


def create_submodel_checkpoint(
    model: nn.Module,
    config: dict[str, Any],
    model_type: str,
    submodels: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """Build the value for one entry in a parent checkpoint's ``submodels``.

    Contains prefix-stripped state, configuration, type and optionally
    further submodels, without a top-level version or metadata.
    """
    unwrapped = unwrap_model(model)
    state_dict = unwrapped.state_dict()
    state_dict = strip_prefix_from_state_dict(state_dict)

    submodel_checkpoint = {
        "model_state_dict": state_dict,
        "config": config,
        "model_type": model_type,
    }

    if submodels:
        submodel_checkpoint["submodels"] = submodels

    return submodel_checkpoint


def save_checkpoint(checkpoint: dict[str, Any], path: str) -> None:
    """Serialize the supplied mapping to ``path`` with ``torch.save`` without validating
    it.
    """
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str, map_location: str | torch.device | None = None
) -> dict[str, Any]:
    """Deserialize a checkpoint with PyTorch's weights-only loader.

    Parameters
    ----------
    path : path-like
        Checkpoint file. Lazy ``UninitializedParameter`` objects are allowed.
    map_location : str, torch.device or None, optional
        Destination for tensor storage. None explicitly selects CPU.

    Returns
    -------
    dict
        The stored mapping, without format validation or prefix changes.
    """
    if map_location is None:
        map_location = "cpu"
    with torch.serialization.safe_globals(
        [torch.nn.parameter.UninitializedParameter]
    ):
        return torch.load(path, map_location=map_location, weights_only=True)


def load_state_dict_from_checkpoint(
    checkpoint: dict[str, Any],
    strip_compile_prefix: bool = True,
) -> dict[str, Any]:
    """Read ``model_state_dict`` or treat the entire mapping as weights.

    By default return a shallow copy with ``_orig_mod.`` stripped from
    keys. With ``strip_compile_prefix=False`` return the original mapping.
    """
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    if strip_compile_prefix:
        state_dict = strip_prefix_from_state_dict(state_dict)

    return state_dict


def load_config_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, Any] | None:
    """Return the stored configuration by reference, or None if absent."""
    return checkpoint.get("config")


def get_submodel_checkpoint(
    checkpoint: dict[str, Any],
    submodel_name: str,
) -> dict[str, Any] | None:
    """Look up an immediate child by name, returning None if not embedded."""
    submodels = checkpoint.get("submodels", {})
    return submodels.get(submodel_name)


def has_embedded_submodel(checkpoint: dict[str, Any], submodel_name: str) -> bool:
    """Test whether the named child checkpoint exists and is not None."""
    return get_submodel_checkpoint(checkpoint, submodel_name) is not None


def embedded_submodel_matches_external(
    checkpoint: dict[str, Any],
    submodel_name: str,
    external_path: str,
    map_location=None,
) -> bool:
    """Compare the configuration and weights of an embedded and a saved model.

    Returns False for a missing child, unreadable file, incompatible config
    or different state keys. Corresponding tensors must pass ``torch.equal``
    after prefix removal. Metadata and model type are not compared.
    """
    embedded = get_submodel_checkpoint(checkpoint, submodel_name)
    if embedded is None:
        return False
    try:
        external = load_checkpoint(external_path, map_location=map_location)
    except Exception:
        return False
    if load_config_from_checkpoint(embedded) != load_config_from_checkpoint(external):
        return False
    try:
        embedded_state = load_state_dict_from_checkpoint(embedded)
        external_state = load_state_dict_from_checkpoint(external)
    except Exception:
        return False
    if set(embedded_state) != set(external_state):
        return False
    return all(
        torch.equal(embedded_state[key], external_state[key])
        for key in embedded_state
    )


def warn_submodel_override(
    submodel_name: str,
    embedded_type: str | None = None,
    external_path: str | None = None,
) -> None:
    """Issue a UserWarning that the embedded child takes precedence over the external
    path.
    """
    msg = f"Checkpoint contains embedded '{submodel_name}' (type: {embedded_type}). "
    if external_path:
        msg += f"Ignoring externally provided path: {external_path}. "
    msg += "Using embedded submodel for consistency."
    warnings.warn(msg, UserWarning)


def validate_checkpoint(
    checkpoint: dict[str, Any], expected_type: str | None = None
) -> bool:
    """Check the top-level checkpoint layout without loading network parameters.

    Returns True on success and raises ValueError for missing v2 keys,
    a v2 ``expected_type`` mismatch or an unrecognized legacy layout.
    Legacy detection is heuristic and does not verify ``expected_type``.
    """
    version = get_checkpoint_version(checkpoint)

    if version >= 2:
        required_keys = ["model_state_dict", "config", "model_type"]
        for key in required_keys:
            if key not in checkpoint:
                raise ValueError(f"Checkpoint missing required key: {key}")

        if expected_type and checkpoint["model_type"] != expected_type:
            raise ValueError(
                f"Checkpoint model_type mismatch: expected {expected_type}, "
                f"got {checkpoint['model_type']}"
            )
    else:
        # v1 checkpoints just need model_state_dict (or be a raw state dict)
        if "model_state_dict" not in checkpoint and not isinstance(
            next(iter(checkpoint.values()), None), torch.Tensor
        ):
            # Check if it looks like a state dict (keys are parameter names)
            if not any("weight" in k or "bias" in k for k in checkpoint.keys()):
                raise ValueError("Checkpoint appears to be neither v1 nor v2 format")

    return True


def upgrade_v1_checkpoint(
    checkpoint: dict[str, Any],
    config: dict[str, Any],
    model_type: str,
) -> dict[str, Any]:
    """Wrap legacy weights in a new v2 mapping, leaving the original unchanged.

    Supplied settings win over existing configuration values. This does
    not strip compile prefixes, embed children or copy old metadata.
    """
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    existing_config = checkpoint.get("config", {})

    # Merge existing config with provided config (provided takes precedence)
    merged_config = {**existing_config, **config}

    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_state_dict": state_dict,
        "config": merged_config,
        "model_type": model_type,
        "metadata": {
            "apnet_version": __version__,
            "upgraded_from_v1": True,
        },
    }

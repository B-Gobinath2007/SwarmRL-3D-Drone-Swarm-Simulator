"""Safe safetensors checkpointing and restoration for SwarmRL actor and critic."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from swarmrl.learning.actor import DecentralizedActor
from swarmrl.learning.critic import CentralizedCritic

CHECKPOINT_FORMAT_NAME: Final[str] = "swarmrl_mappo_checkpoint"
CHECKPOINT_FORMAT_VERSION: Final[str] = "1"

_ACTOR_PREFIX: Final[str] = "actor."
_CRITIC_PREFIX: Final[str] = "critic."
_RESERVED_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "format",
        "version",
        "actor_class",
        "actor_hidden_dim",
        "critic_class",
        "critic_input_dim",
        "critic_hidden_dim",
    }
)


def _validate_models(actor: object, critic: object) -> tuple[DecentralizedActor, CentralizedCritic]:
    if not isinstance(actor, DecentralizedActor):
        raise TypeError(
            f"actor must be a DecentralizedActor, got {type(actor).__name__}"
        )
    if not isinstance(critic, CentralizedCritic):
        raise TypeError(
            f"critic must be a CentralizedCritic, got {type(critic).__name__}"
        )
    return actor, critic


def _validate_path(path: str | os.PathLike[str]) -> Path:
    if isinstance(path, bool) or not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a str or PathLike, got {type(path).__name__}")
    raw = os.fspath(path)
    if not raw or not raw.strip():
        raise ValueError("path must not be empty")
    return Path(raw)


def _validate_metadata_mapping(
    metadata: Mapping[str, str] | None,
    *,
    name: str,
    allow_reserved: bool,
) -> dict[str, str]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError(f"{name} must be a mapping of str to str, got {type(metadata).__name__}")
    validated: dict[str, str] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"{name} keys must be non-empty strings, got {key!r}")
        if not isinstance(value, str):
            raise TypeError(
                f"{name}[{key!r}] must be a str, got {type(value).__name__}"
            )
        if not allow_reserved and key in _RESERVED_METADATA_KEYS:
            raise ValueError(
                f"{name} key {key!r} is reserved for checkpoint format metadata"
            )
        validated[key] = value
    return validated


def save_checkpoint(
    path: str | os.PathLike[str],
    actor: DecentralizedActor,
    critic: CentralizedCritic,
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Save ``actor`` and ``critic`` parameters atomically to a safetensors file.

    Requires the destination parent directory to exist. Writes to a temporary
    file in the destination directory, closes it, and atomically replaces
    ``path`` via :func:`os.replace`. Does not serialize optimizer, rollout,
    environment, or RNG state.
    """
    actor_mod, critic_mod = _validate_models(actor, critic)
    dest = _validate_path(path)
    if dest.exists() and dest.is_dir():
        raise IsADirectoryError(f"checkpoint path points to a directory: {dest}")
    if not dest.parent.is_dir():
        raise FileNotFoundError(
            f"checkpoint destination directory does not exist: {dest.parent}"
        )

    user_metadata = _validate_metadata_mapping(
        metadata,
        name="metadata",
        allow_reserved=False,
    )
    full_metadata: dict[str, str] = {
        **user_metadata,
        "format": CHECKPOINT_FORMAT_NAME,
        "version": CHECKPOINT_FORMAT_VERSION,
        "actor_class": type(actor_mod).__name__,
        "actor_hidden_dim": str(actor_mod.hidden_dim),
        "critic_class": type(critic_mod).__name__,
        "critic_input_dim": str(critic_mod.input_dim),
        "critic_hidden_dim": str(critic_mod.hidden_dim),
    }

    tensors: dict[str, torch.Tensor] = {}
    for key, tensor in actor_mod.state_dict().items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"actor parameter {key!r} contains non-finite values")
        tensors[f"{_ACTOR_PREFIX}{key}"] = tensor.detach().cpu().clone()

    for key, tensor in critic_mod.state_dict().items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"critic parameter {key!r} contains non-finite values")
        tensors[f"{_CRITIC_PREFIX}{key}"] = tensor.detach().cpu().clone()

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)

        save_file(tensors, str(tmp_path), metadata=full_metadata)
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return dest


def _validate_and_prepare_state_dict(
    prefix: str,
    expected_state: Mapping[str, torch.Tensor],
    loaded_tensors: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    prepared: dict[str, torch.Tensor] = {}
    for raw_key, target_tensor in expected_state.items():
        full_key = f"{prefix}{raw_key}"
        tensor = loaded_tensors[full_key]
        if tensor.shape != target_tensor.shape:
            raise ValueError(
                f"shape mismatch for {full_key!r}: "
                f"expected {tuple(target_tensor.shape)}, got {tuple(tensor.shape)}"
            )
        if tensor.dtype != target_tensor.dtype:
            raise ValueError(
                f"dtype mismatch for {full_key!r}: "
                f"expected {target_tensor.dtype}, got {tensor.dtype}"
            )
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"checkpoint tensor {full_key!r} contains non-finite values")
        prepared[raw_key] = tensor.to(device=target_tensor.device).clone()
    return prepared


def load_checkpoint(
    path: str | os.PathLike[str],
    actor: DecentralizedActor,
    critic: CentralizedCritic,
    *,
    expected_metadata: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Validate and restore ``actor`` and ``critic`` parameters from safetensors.

    Loads tensors on CPU, validates format metadata, key sets, shapes, dtypes,
    and finite floating-point values for both models before mutating either
    model. Preserves each model's original training/evaluation mode and device.
    """
    actor_mod, critic_mod = _validate_models(actor, critic)
    src = _validate_path(path)
    expected_meta = _validate_metadata_mapping(
        expected_metadata,
        name="expected_metadata",
        allow_reserved=True,
    )

    if not src.exists():
        raise FileNotFoundError(f"checkpoint file does not exist: {src}")
    if not src.is_file():
        raise ValueError(f"checkpoint path is not a file: {src}")

    try:
        with safe_open(str(src), framework="pt", device="cpu") as reader:
            raw_metadata = reader.metadata()
            loaded_keys = list(reader.keys())
            loaded_tensors = {key: reader.get_tensor(key) for key in loaded_keys}
    except (SafetensorError, OSError, RuntimeError, ValueError) as exc:
        raise ValueError(f"failed to read safetensors checkpoint {src}: {exc}") from exc

    if raw_metadata is None:
        raise ValueError("checkpoint is missing required metadata")
    loaded_metadata = dict(raw_metadata)

    if loaded_metadata.get("format") != CHECKPOINT_FORMAT_NAME:
        raise ValueError(
            f"unsupported checkpoint format: {loaded_metadata.get('format')!r}"
        )
    if loaded_metadata.get("version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"unsupported checkpoint version: {loaded_metadata.get('version')!r}"
        )

    expected_arch = {
        "actor_class": type(actor_mod).__name__,
        "actor_hidden_dim": str(actor_mod.hidden_dim),
        "critic_class": type(critic_mod).__name__,
        "critic_input_dim": str(critic_mod.input_dim),
        "critic_hidden_dim": str(critic_mod.hidden_dim),
    }
    for key, expected_val in expected_arch.items():
        actual_val = loaded_metadata.get(key)
        if actual_val != expected_val:
            raise ValueError(
                f"checkpoint {key} mismatch: expected {expected_val!r}, got {actual_val!r}"
            )

    for key, expected_val in expected_meta.items():
        actual_val = loaded_metadata.get(key)
        if actual_val != expected_val:
            raise ValueError(
                f"checkpoint metadata[{key!r}] mismatch: "
                f"expected {expected_val!r}, got {actual_val!r}"
            )

    expected_actor_state = actor_mod.state_dict()
    expected_critic_state = critic_mod.state_dict()
    expected_actor_keys = {f"{_ACTOR_PREFIX}{k}": v for k, v in expected_actor_state.items()}
    expected_critic_keys = {f"{_CRITIC_PREFIX}{k}": v for k, v in expected_critic_state.items()}
    expected_all_keys = set(expected_actor_keys) | set(expected_critic_keys)
    actual_all_keys = set(loaded_tensors)

    missing_keys = expected_all_keys - actual_all_keys
    if missing_keys:
        raise ValueError(
            f"checkpoint is missing required tensor keys: {sorted(missing_keys)}"
        )
    unexpected_keys = actual_all_keys - expected_all_keys
    if unexpected_keys:
        raise ValueError(
            f"checkpoint contains unexpected tensor keys: {sorted(unexpected_keys)}"
        )

    actor_to_load = _validate_and_prepare_state_dict(
        _ACTOR_PREFIX,
        expected_actor_state,
        loaded_tensors,
    )
    critic_to_load = _validate_and_prepare_state_dict(
        _CRITIC_PREFIX,
        expected_critic_state,
        loaded_tensors,
    )

    actor_was_training = actor_mod.training
    critic_was_training = critic_mod.training
    actor_mod.load_state_dict(actor_to_load, strict=True)
    critic_mod.load_state_dict(critic_to_load, strict=True)
    actor_mod.train(actor_was_training)
    critic_mod.train(critic_was_training)

    return loaded_metadata

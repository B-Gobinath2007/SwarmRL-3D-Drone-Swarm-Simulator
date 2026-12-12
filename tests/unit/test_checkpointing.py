"""Unit tests for Day 33 safetensors checkpointing and restoration."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from swarmrl.learning import (
    CHECKPOINT_FORMAT_NAME,
    CHECKPOINT_FORMAT_VERSION,
    JOINT_STATE_DIM,
    CentralizedCritic,
    DecentralizedActor,
    load_checkpoint,
    save_checkpoint,
)
from swarmrl.learning import checkpointing as checkpointing_mod


def _clone_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _assert_state_equal(
    module: torch.nn.Module,
    expected: dict[str, torch.Tensor],
) -> None:
    actual = module.state_dict()
    assert set(actual.keys()) == set(expected.keys())
    for key, tensor in expected.items():
        assert torch.equal(actual[key], tensor)


def test_save_and_load_checkpoint_roundtrip_and_matching_outputs(tmp_path: Path) -> None:
    torch.manual_seed(10)
    actor_src = DecentralizedActor(hidden_dim=16)
    critic_src = CentralizedCritic(hidden_dim=16)
    ckpt_path = tmp_path / "model.safetensors"

    saved_path = save_checkpoint(
        ckpt_path,
        actor_src,
        critic_src,
        metadata={"step": "42", "experiment": "unit-test"},
    )
    assert saved_path == ckpt_path
    assert ckpt_path.is_file()

    with safe_open(str(ckpt_path), framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        meta = reader.metadata()
    assert meta is not None
    assert meta["format"] == CHECKPOINT_FORMAT_NAME
    assert meta["version"] == CHECKPOINT_FORMAT_VERSION
    assert meta["actor_class"] == "DecentralizedActor"
    assert meta["actor_hidden_dim"] == "16"
    assert meta["critic_class"] == "CentralizedCritic"
    assert meta["critic_input_dim"] == str(JOINT_STATE_DIM)
    assert meta["critic_hidden_dim"] == "16"
    assert meta["step"] == "42"
    assert meta["experiment"] == "unit-test"

    expected_keys = {f"actor.{k}" for k in actor_src.state_dict()} | {
        f"critic.{k}" for k in critic_src.state_dict()
    }
    assert keys == expected_keys

    torch.manual_seed(99)
    actor_dst = DecentralizedActor(hidden_dim=16)
    critic_dst = CentralizedCritic(hidden_dim=16)
    loaded_meta = load_checkpoint(
        ckpt_path,
        actor_dst,
        critic_dst,
        expected_metadata={"step": "42"},
    )
    assert loaded_meta["experiment"] == "unit-test"

    obs = torch.randint(0, 6, (3, 5, 5), dtype=torch.int32)
    joint = torch.randn(3, JOINT_STATE_DIM, dtype=torch.float32)
    actor_src.eval()
    actor_dst.eval()
    critic_src.eval()
    critic_dst.eval()
    with torch.no_grad():
        assert torch.equal(actor_src(obs), actor_dst(obs))
        assert torch.equal(critic_src(joint), critic_dst(joint))


def test_load_checkpoint_preserves_training_modes(tmp_path: Path) -> None:
    actor_src = DecentralizedActor(hidden_dim=8)
    critic_src = CentralizedCritic(hidden_dim=8)
    ckpt_path = tmp_path / "modes.safetensors"
    save_checkpoint(ckpt_path, actor_src, critic_src)

    actor_dst = DecentralizedActor(hidden_dim=8)
    critic_dst = CentralizedCritic(hidden_dim=8)
    actor_dst.eval()
    critic_dst.train()

    load_checkpoint(ckpt_path, actor_dst, critic_dst)
    assert actor_dst.training is False
    assert critic_dst.training is True


def test_load_checkpoint_rejects_missing_and_corrupt_files(tmp_path: Path) -> None:
    actor = DecentralizedActor(hidden_dim=8)
    critic = CentralizedCritic(hidden_dim=8)
    actor_before = _clone_state(actor)
    critic_before = _clone_state(critic)

    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_checkpoint(tmp_path / "missing.safetensors", actor, critic)

    corrupt_path = tmp_path / "corrupt.safetensors"
    corrupt_path.write_bytes(b"not-a-valid-safetensors-header")
    with pytest.raises(ValueError, match="failed to read"):
        load_checkpoint(corrupt_path, actor, critic)

    _assert_state_equal(actor, actor_before)
    _assert_state_equal(critic, critic_before)


def _save_raw_from_models(
    path: Path,
    actor: DecentralizedActor,
    critic: CentralizedCritic,
    *,
    meta_overrides: dict[str, str] | None = None,
    drop_keys: set[str] | None = None,
    extra_tensors: dict[str, torch.Tensor] | None = None,
    replace_tensors: dict[str, torch.Tensor] | None = None,
) -> None:
    tensors: dict[str, torch.Tensor] = {}
    for k, v in actor.state_dict().items():
        tensors[f"actor.{k}"] = v.detach().cpu().clone()
    for k, v in critic.state_dict().items():
        tensors[f"critic.{k}"] = v.detach().cpu().clone()
    if drop_keys:
        for k in drop_keys:
            tensors.pop(k, None)
    if replace_tensors:
        tensors.update(replace_tensors)
    if extra_tensors:
        tensors.update(extra_tensors)

    metadata: dict[str, str] = {
        "format": CHECKPOINT_FORMAT_NAME,
        "version": CHECKPOINT_FORMAT_VERSION,
        "actor_class": "DecentralizedActor",
        "actor_hidden_dim": str(actor.hidden_dim),
        "critic_class": "CentralizedCritic",
        "critic_input_dim": str(critic.input_dim),
        "critic_hidden_dim": str(critic.hidden_dim),
    }
    if meta_overrides:
        metadata.update(meta_overrides)

    save_file(tensors, str(path), metadata=metadata)


def test_load_checkpoint_rejects_invalid_keys_shapes_dtypes_and_non_finite_atomically(
    tmp_path: Path,
) -> None:
    torch.manual_seed(1)
    actor_src = DecentralizedActor(hidden_dim=8)
    critic_src = CentralizedCritic(hidden_dim=8)

    torch.manual_seed(2)
    actor_dst = DecentralizedActor(hidden_dim=8)
    critic_dst = CentralizedCritic(hidden_dim=8)
    actor_before = _clone_state(actor_dst)
    critic_before = _clone_state(critic_dst)

    # 1. Missing key
    missing_key_path = tmp_path / "missing_key.safetensors"
    first_critic_key = f"critic.{next(iter(critic_src.state_dict()))}"
    _save_raw_from_models(missing_key_path, actor_src, critic_src, drop_keys={first_critic_key})
    with pytest.raises(ValueError, match="missing required tensor keys"):
        load_checkpoint(missing_key_path, actor_dst, critic_dst)
    _assert_state_equal(actor_dst, actor_before)
    _assert_state_equal(critic_dst, critic_before)

    # 2. Unexpected key
    extra_key_path = tmp_path / "extra_key.safetensors"
    _save_raw_from_models(
        extra_key_path,
        actor_src,
        critic_src,
        extra_tensors={"critic.extra_param": torch.ones(1)},
    )
    with pytest.raises(ValueError, match="unexpected tensor keys"):
        load_checkpoint(extra_key_path, actor_dst, critic_dst)
    _assert_state_equal(actor_dst, actor_before)
    _assert_state_equal(critic_dst, critic_before)

    # 3. Shape mismatch on critic -> actor must remain unchanged
    bad_shape_path = tmp_path / "bad_shape.safetensors"
    _save_raw_from_models(
        bad_shape_path,
        actor_src,
        critic_src,
        replace_tensors={first_critic_key: torch.ones(2, 2, dtype=torch.float32)},
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        load_checkpoint(bad_shape_path, actor_dst, critic_dst)
    _assert_state_equal(actor_dst, actor_before)
    _assert_state_equal(critic_dst, critic_before)

    # 4. Dtype mismatch on critic -> actor must remain unchanged
    bad_dtype_path = tmp_path / "bad_dtype.safetensors"
    orig_tensor = critic_src.state_dict()[next(iter(critic_src.state_dict()))]
    _save_raw_from_models(
        bad_dtype_path,
        actor_src,
        critic_src,
        replace_tensors={first_critic_key: orig_tensor.to(dtype=torch.float64)},
    )
    with pytest.raises(ValueError, match="dtype mismatch"):
        load_checkpoint(bad_dtype_path, actor_dst, critic_dst)
    _assert_state_equal(actor_dst, actor_before)
    _assert_state_equal(critic_dst, critic_before)

    # 5. Non-finite critic weight -> actor must remain unchanged
    nan_path = tmp_path / "nan_critic.safetensors"
    nan_tensor = orig_tensor.clone()
    nan_tensor.view(-1)[0] = float("nan")
    _save_raw_from_models(
        nan_path,
        actor_src,
        critic_src,
        replace_tensors={first_critic_key: nan_tensor},
    )
    with pytest.raises(ValueError, match="non-finite"):
        load_checkpoint(nan_path, actor_dst, critic_dst)
    _assert_state_equal(actor_dst, actor_before)
    _assert_state_equal(critic_dst, critic_before)


def test_load_checkpoint_rejects_bad_version_architecture_and_expected_metadata(
    tmp_path: Path,
) -> None:
    actor_src = DecentralizedActor(hidden_dim=8)
    critic_src = CentralizedCritic(hidden_dim=8)
    actor_dst = DecentralizedActor(hidden_dim=8)
    critic_dst = CentralizedCritic(hidden_dim=8)
    actor_before = _clone_state(actor_dst)
    critic_before = _clone_state(critic_dst)

    bad_ver = tmp_path / "bad_ver.safetensors"
    _save_raw_from_models(bad_ver, actor_src, critic_src, meta_overrides={"version": "999"})
    with pytest.raises(ValueError, match="unsupported checkpoint version"):
        load_checkpoint(bad_ver, actor_dst, critic_dst)
    _assert_state_equal(actor_dst, actor_before)
    _assert_state_equal(critic_dst, critic_before)

    ckpt_valid = tmp_path / "valid.safetensors"
    save_checkpoint(ckpt_valid, actor_src, critic_src, metadata={"tag": "v1"})

    wrong_arch_actor = DecentralizedActor(hidden_dim=16)
    with pytest.raises(ValueError, match="actor_hidden_dim mismatch"):
        load_checkpoint(ckpt_valid, wrong_arch_actor, critic_dst)

    with pytest.raises(ValueError, match="metadata\\['tag'\\] mismatch"):
        load_checkpoint(ckpt_valid, actor_dst, critic_dst, expected_metadata={"tag": "v2"})
    _assert_state_equal(actor_dst, actor_before)
    _assert_state_equal(critic_dst, critic_before)


def test_save_checkpoint_failure_preserves_existing_file_and_cleans_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor_v1 = DecentralizedActor(hidden_dim=8)
    critic_v1 = CentralizedCritic(hidden_dim=8)
    ckpt_path = tmp_path / "model.safetensors"
    save_checkpoint(ckpt_path, actor_v1, critic_v1, metadata={"rev": "1"})
    original_bytes = ckpt_path.read_bytes()

    def _failing_save_file(*args: object, **kwargs: object) -> None:
        raise OSError("simulated disk write failure")

    monkeypatch.setattr(checkpointing_mod, "save_file", _failing_save_file)
    actor_v2 = DecentralizedActor(hidden_dim=8)
    critic_v2 = CentralizedCritic(hidden_dim=8)

    with pytest.raises(OSError, match="simulated disk write failure"):
        save_checkpoint(ckpt_path, actor_v2, critic_v2, metadata={"rev": "2"})

    assert ckpt_path.read_bytes() == original_bytes
    assert list(tmp_path.iterdir()) == [ckpt_path]


def test_save_checkpoint_requires_existing_parent_and_rejects_reserved_metadata(
    tmp_path: Path,
) -> None:
    actor = DecentralizedActor(hidden_dim=8)
    critic = CentralizedCritic(hidden_dim=8)

    with pytest.raises(FileNotFoundError, match="does not exist"):
        save_checkpoint(tmp_path / "missing_dir" / "ckpt.safetensors", actor, critic)

    with pytest.raises(ValueError, match="reserved"):
        save_checkpoint(
            tmp_path / "reserved.safetensors",
            actor,
            critic,
            metadata={"version": "2"},
        )

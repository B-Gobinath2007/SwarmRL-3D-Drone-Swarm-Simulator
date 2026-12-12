"""Unit tests for Day 35 YAML configuration and experiment runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from swarmrl.learning import (
    ExperimentConfig,
    ExperimentRunResult,
    load_checkpoint,
    load_experiment_config,
    run_experiment,
)
from swarmrl.learning import experiment as exp_mod
from swarmrl.learning.actor import DecentralizedActor
from swarmrl.learning.critic import CentralizedCritic


def test_load_baseline_example_config_and_defaults(tmp_path: Path) -> None:
    example_path = Path(__file__).resolve().parents[2] / "configs" / "baseline_experiment.yaml"
    cfg = load_experiment_config(example_path)
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.name == "baseline_smoke"
    assert cfg.seed == 42
    assert cfg.environment.num_drones == 3
    assert cfg.training.iterations == 2

    minimal = tmp_path / "minimal.yaml"
    minimal.write_text("name: minimal_run\n", encoding="utf-8")
    min_cfg = load_experiment_config(minimal)
    assert min_cfg.name == "minimal_run"
    assert min_cfg.seed is None
    assert min_cfg.environment.grid_width == 8
    assert min_cfg.training.iterations == 1
    assert min_cfg.checkpoint.path is None


def test_load_experiment_config_rejects_invalid_and_unsafe_yaml(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_experiment_config(tmp_path / "missing.yaml")

    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_experiment_config(empty_file)

    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed YAML"):
        load_experiment_config(malformed)

    unsafe = tmp_path / "unsafe.yaml"
    unsafe.write_text("name: !!python/object/apply:os.system ['echo pwned']\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed YAML"):
        load_experiment_config(unsafe)

    unknown_root = tmp_path / "unknown_root.yaml"
    unknown_root.write_text("name: test\nextra_field: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown configuration keys in root"):
        load_experiment_config(unknown_root)

    unknown_sub = tmp_path / "unknown_sub.yaml"
    unknown_sub.write_text("training:\n  unknown_opt: 5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown configuration keys in training"):
        load_experiment_config(unknown_sub)

    bool_int = tmp_path / "bool_int.yaml"
    bool_int.write_text("environment:\n  num_drones: true\n", encoding="utf-8")
    with pytest.raises(TypeError, match="must be an int"):
        load_experiment_config(bool_int)

    bad_drones = tmp_path / "bad_drones.yaml"
    bad_drones.write_text("environment:\n  num_drones: 51\n", encoding="utf-8")
    with pytest.raises(ValueError, match="<= 50"):
        load_experiment_config(bad_drones)

    bad_gamma = tmp_path / "bad_gamma.yaml"
    bad_gamma.write_text("training:\n  gamma: 1.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="gamma"):
        load_experiment_config(bad_gamma)


def test_run_experiment_reproducible_and_with_checkpoint(tmp_path: Path) -> None:
    ckpt_a = tmp_path / "exp_a.safetensors"
    ckpt_b = tmp_path / "exp_b.safetensors"

    def _write_cfg(yaml_path: Path, ckpt_path: Path) -> None:
        yaml_path.write_text(
            f"""
name: repro_test
seed: 19
environment:
  grid_width: 5
  grid_height: 5
  num_drones: 2
  max_steps: 5
model:
  actor_hidden_dim: 8
  critic_hidden_dim: 8
  actor_lr: 0.005
  critic_lr: 0.005
training:
  iterations: 2
  rollout_steps: 4
  epochs: 1
  minibatch_size: 4
checkpoint:
  path: {ckpt_path.as_posix()}
  save_every_iteration: false
  metadata:
    tag: unit
""",
            encoding="utf-8",
        )

    yaml_a = tmp_path / "a.yaml"
    yaml_b = tmp_path / "b.yaml"
    _write_cfg(yaml_a, ckpt_a)
    _write_cfg(yaml_b, ckpt_b)

    res_a = run_experiment(yaml_a)
    res_b = run_experiment(yaml_b)

    assert isinstance(res_a, ExperimentRunResult)
    assert len(res_a.iteration_results) == 2
    assert res_a.iteration_results[0].checkpoint_path is None
    assert res_a.iteration_results[1].checkpoint_path == ckpt_a
    assert res_a.final_checkpoint_path == ckpt_a
    assert ckpt_a.is_file()

    for r1, r2 in zip(res_a.iteration_results, res_b.iteration_results, strict=True):
        assert r1.training_result.total_loss == pytest.approx(r2.training_result.total_loss)

    actor = DecentralizedActor(hidden_dim=8)
    critic = CentralizedCritic(hidden_dim=8)
    meta = load_checkpoint(
        ckpt_a,
        actor,
        critic,
        expected_metadata={"experiment": "repro_test", "iteration": "2", "tag": "unit"},
    )
    assert meta["tag"] == "unit"


def test_run_experiment_forwards_parameters_and_prevalidates_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_yaml = tmp_path / "bad_ckpt.yaml"
    bad_yaml.write_text(
        f"""
checkpoint:
  path: {(tmp_path / "missing_dir" / "model.safetensors").as_posix()}
""",
        encoding="utf-8",
    )

    called = False

    def _should_not_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("run_training_iteration should not be called")

    monkeypatch.setattr(exp_mod, "run_training_iteration", _should_not_run)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        run_experiment(bad_yaml)
    assert called is False

    # Now test parameter forwarding and save_every_iteration=True
    good_ckpt = tmp_path / "every.safetensors"
    good_yaml = tmp_path / "forward.yaml"
    good_yaml.write_text(
        f"""
name: forward_test
seed: 10
environment:
  grid_width: 6
  grid_height: 7
  num_drones: 2
  max_steps: 6
model:
  actor_hidden_dim: 12
  critic_hidden_dim: 16
  actor_lr: 0.002
  critic_lr: 0.004
training:
  iterations: 2
  rollout_steps: 4
  epochs: 2
  minibatch_size: 4
  gamma: 0.95
  gae_lambda: 0.9
  normalize_advantages: false
  advantage_norm_eps: 1.0e-6
  clip_epsilon: 0.15
  value_loss_coef: 0.25
  entropy_coef: 0.02
  max_grad_norm: 0.75
  shuffle: false
checkpoint:
  path: {good_ckpt.as_posix()}
  save_every_iteration: true
""",
        encoding="utf-8",
    )

    forwarded: list[dict[str, Any]] = []
    from swarmrl.learning.training_pipeline import run_training_iteration as real_run

    def _spy_run(*args: Any, **kwargs: Any) -> Any:
        forwarded.append({"args": args, "kwargs": kwargs})
        return real_run(*args, **kwargs)

    monkeypatch.setattr(exp_mod, "run_training_iteration", _spy_run)
    res = run_experiment(good_yaml)

    assert len(forwarded) == 2
    assert len(res.iteration_results) == 2
    assert res.iteration_results[0].checkpoint_path == good_ckpt
    assert res.iteration_results[1].checkpoint_path == good_ckpt

    first_kw = forwarded[0]["kwargs"]
    assert first_kw["rollout_steps"] == 4
    assert first_kw["epochs"] == 2
    assert first_kw["minibatch_size"] == 4
    assert first_kw["gamma"] == 0.95
    assert first_kw["gae_lambda"] == 0.9
    assert first_kw["normalize_advantages_enabled"] is False
    assert first_kw["advantage_norm_eps"] == 1e-6
    assert first_kw["clip_epsilon"] == 0.15
    assert first_kw["value_loss_coef"] == 0.25
    assert first_kw["entropy_coef"] == 0.02
    assert first_kw["max_grad_norm"] == 0.75
    assert first_kw["shuffle"] is False
    assert first_kw["seed"] == 10
    assert forwarded[1]["kwargs"]["seed"] == 11
    assert isinstance(first_kw["action_generator"], torch.Generator)
    assert isinstance(first_kw["minibatch_generator"], torch.Generator)

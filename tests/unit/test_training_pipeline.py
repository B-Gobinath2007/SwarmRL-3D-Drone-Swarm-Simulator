"""Unit tests for Day 34 end-to-end PPO training pipeline runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.learning import (
    CentralizedCritic,
    DecentralizedActor,
    PPOTrainingBatch,
    PPOTrainingIterationResult,
    load_checkpoint,
    run_training_iteration,
)
from swarmrl.learning import training_pipeline as tp_mod


def _clone_params(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def test_run_training_iteration_end_to_end_with_checkpoint_and_reproducibility(
    tmp_path: Path,
) -> None:
    def _run_once(
        ckpt_file: Path,
    ) -> tuple[PPOTrainingIterationResult, list[torch.Tensor], list[torch.Tensor]]:
        torch.manual_seed(123)
        cfg = SimulationConfig(grid=GridConfig(width=6, height=6), num_drones=2, max_steps=5)
        env = SwarmDisasterEnv(cfg)
        actor = DecentralizedActor(hidden_dim=16)
        critic = CentralizedCritic(hidden_dim=16)
        actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-2)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-2)

        actor.eval()
        critic.train()
        result = run_training_iteration(
            env,
            actor,
            critic,
            actor_opt,
            critic_opt,
            rollout_steps=6,
            epochs=2,
            minibatch_size=4,
            seed=7,
            action_generator=torch.Generator().manual_seed(17),
            minibatch_generator=torch.Generator().manual_seed(29),
            checkpoint_path=ckpt_file,
            checkpoint_metadata={"iter": "1"},
        )
        assert actor.training is False
        assert critic.training is True
        return result, _clone_params(actor), _clone_params(critic)

    ckpt_a = tmp_path / "run_a.safetensors"
    ckpt_b = tmp_path / "run_b.safetensors"
    res_a, actor_a, critic_a = _run_once(ckpt_a)
    res_b, actor_b, critic_b = _run_once(ckpt_b)

    assert isinstance(res_a, PPOTrainingIterationResult)
    assert res_a.rollout_summary.steps_collected == 6
    assert res_a.training_result.epochs_completed == 2
    assert res_a.advantages_normalized is True
    assert res_a.batch_num_samples > 0
    assert res_a.checkpoint_path == ckpt_a
    assert ckpt_a.is_file()

    assert res_a.training_result.total_loss == pytest.approx(res_b.training_result.total_loss)
    for pa, pb in zip(actor_a, actor_b, strict=True):
        assert torch.equal(pa, pb)
    for pa, pb in zip(critic_a, critic_b, strict=True):
        assert torch.equal(pa, pb)

    # Verify saved checkpoint restores matching weights and metadata
    actor_loaded = DecentralizedActor(hidden_dim=16)
    critic_loaded = CentralizedCritic(hidden_dim=16)
    meta = load_checkpoint(
        ckpt_a,
        actor_loaded,
        critic_loaded,
        expected_metadata={"iter": "1"},
    )
    assert meta["iter"] == "1"
    for p_expected, p_loaded in zip(actor_a, actor_loaded.parameters(), strict=True):
        assert torch.equal(p_expected, p_loaded)


def test_run_training_iteration_without_checkpoint_or_normalization() -> None:
    torch.manual_seed(5)
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=4)
    env = SwarmDisasterEnv(cfg)
    actor = DecentralizedActor(hidden_dim=8)
    critic = CentralizedCritic(hidden_dim=8)
    actor_opt = torch.optim.SGD(actor.parameters(), lr=1e-2)
    critic_opt = torch.optim.SGD(critic.parameters(), lr=1e-2)

    result = run_training_iteration(
        env,
        actor,
        critic,
        actor_opt,
        critic_opt,
        rollout_steps=4,
        epochs=1,
        minibatch_size=4,
        normalize_advantages_enabled=False,
        seed=3,
    )
    assert result.advantages_normalized is False
    assert result.checkpoint_path is None
    assert result.rollout_summary.steps_collected == 4


def test_run_training_iteration_call_order_and_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    actor = DecentralizedActor(hidden_dim=8)
    critic = CentralizedCritic(hidden_dim=8)
    actor_opt = torch.optim.SGD(actor.parameters(), lr=1e-2)
    critic_opt = torch.optim.SGD(critic.parameters(), lr=1e-2)

    calls: list[str] = []
    captured: dict[str, Any] = {}

    orig_collect = tp_mod.collect_rollout
    orig_prepare = tp_mod.prepare_ppo_batch
    orig_norm = tp_mod.normalize_advantages
    orig_train = tp_mod.train_ppo_epochs
    orig_save = tp_mod.save_checkpoint

    def spy_collect(*args: Any, **kwargs: Any) -> Any:
        calls.append("collect")
        captured["collect_kwargs"] = kwargs
        return orig_collect(*args, **kwargs)

    def spy_prepare(*args: Any, **kwargs: Any) -> Any:
        calls.append("prepare")
        captured["prepare_kwargs"] = kwargs
        return orig_prepare(*args, **kwargs)

    def spy_norm(advantages: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        calls.append("normalize")
        captured["norm_eps"] = eps
        captured["raw_advantages"] = advantages.clone()
        return orig_norm(advantages, eps=eps)

    def spy_train(*args: Any, **kwargs: Any) -> Any:
        calls.append("train")
        captured["train_batch"] = args[4]
        captured["train_kwargs"] = kwargs
        return orig_train(*args, **kwargs)

    def spy_save(*args: Any, **kwargs: Any) -> Path:
        calls.append("save")
        captured["save_kwargs"] = kwargs
        return orig_save(*args, **kwargs)

    monkeypatch.setattr(tp_mod, "collect_rollout", spy_collect)
    monkeypatch.setattr(tp_mod, "prepare_ppo_batch", spy_prepare)
    monkeypatch.setattr(tp_mod, "normalize_advantages", spy_norm)
    monkeypatch.setattr(tp_mod, "train_ppo_epochs", spy_train)
    monkeypatch.setattr(tp_mod, "save_checkpoint", spy_save)

    action_gen = torch.Generator().manual_seed(11)
    mb_gen = torch.Generator().manual_seed(13)
    ckpt = tmp_path / "ordered.safetensors"

    run_training_iteration(
        env,
        actor,
        critic,
        actor_opt,
        critic_opt,
        rollout_steps=5,
        epochs=2,
        minibatch_size=3,
        gamma=0.95,
        gae_lambda=0.9,
        normalize_advantages_enabled=True,
        advantage_norm_eps=1e-6,
        clip_epsilon=0.15,
        value_loss_coef=0.25,
        entropy_coef=0.02,
        max_grad_norm=0.75,
        shuffle=False,
        seed=42,
        action_generator=action_gen,
        minibatch_generator=mb_gen,
        checkpoint_path=ckpt,
        checkpoint_metadata={"tag": "ordered"},
    )

    assert calls == ["collect", "prepare", "normalize", "train", "save"]
    assert captured["collect_kwargs"]["num_steps"] == 5
    assert captured["collect_kwargs"]["seed"] == 42
    assert captured["collect_kwargs"]["action_generator"] is action_gen
    assert captured["prepare_kwargs"]["gamma"] == 0.95
    assert captured["prepare_kwargs"]["gae_lambda"] == 0.9
    assert captured["norm_eps"] == 1e-6
    assert isinstance(captured["train_batch"], PPOTrainingBatch)
    assert captured["train_kwargs"]["epochs"] == 2
    assert captured["train_kwargs"]["minibatch_size"] == 3
    assert captured["train_kwargs"]["clip_epsilon"] == 0.15
    assert captured["train_kwargs"]["value_loss_coef"] == 0.25
    assert captured["train_kwargs"]["entropy_coef"] == 0.02
    assert captured["train_kwargs"]["max_grad_norm"] == 0.75
    assert captured["train_kwargs"]["shuffle"] is False
    assert captured["train_kwargs"]["generator"] is mb_gen
    assert captured["save_kwargs"]["metadata"] == {"tag": "ordered"}


def test_run_training_iteration_prevalidation_prevents_updates(tmp_path: Path) -> None:
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    actor = DecentralizedActor(hidden_dim=8)
    critic = CentralizedCritic(hidden_dim=8)
    actor_opt = torch.optim.SGD(actor.parameters(), lr=1e-2)
    critic_opt = torch.optim.SGD(critic.parameters(), lr=1e-2)
    actor_before = _clone_params(actor)
    critic_before = _clone_params(critic)

    with pytest.raises(ValueError, match="rollout_steps"):
        run_training_iteration(env, actor, critic, actor_opt, critic_opt, rollout_steps=0)

    with pytest.raises(ValueError, match="gamma"):
        run_training_iteration(
            env, actor, critic, actor_opt, critic_opt, rollout_steps=2, gamma=1.5
        )

    with pytest.raises(FileNotFoundError, match="does not exist"):
        run_training_iteration(
            env,
            actor,
            critic,
            actor_opt,
            critic_opt,
            rollout_steps=2,
            checkpoint_path=tmp_path / "missing_dir" / "ckpt.safetensors",
        )

    with pytest.raises(ValueError, match="reserved"):
        run_training_iteration(
            env,
            actor,
            critic,
            actor_opt,
            critic_opt,
            rollout_steps=2,
            checkpoint_path=tmp_path / "ok.safetensors",
            checkpoint_metadata={"version": "99"},
        )

    for p0, p1 in zip(actor_before, actor.parameters(), strict=True):
        assert torch.equal(p0, p1)
    for p0, p1 in zip(critic_before, critic.parameters(), strict=True):
        assert torch.equal(p0, p1)


def test_run_training_iteration_failure_propagation_skips_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    actor = DecentralizedActor(hidden_dim=8)
    critic = CentralizedCritic(hidden_dim=8)
    actor_opt = torch.optim.SGD(actor.parameters(), lr=1e-2)
    critic_opt = torch.optim.SGD(critic.parameters(), lr=1e-2)
    ckpt = tmp_path / "should_not_exist.safetensors"

    def _fail_train(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated training failure")

    monkeypatch.setattr(tp_mod, "train_ppo_epochs", _fail_train)
    with pytest.raises(RuntimeError, match="simulated training failure"):
        run_training_iteration(
            env,
            actor,
            critic,
            actor_opt,
            critic_opt,
            rollout_steps=3,
            checkpoint_path=ckpt,
        )
    assert not ckpt.exists()


def test_run_training_iteration_checkpoint_failure_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    actor = DecentralizedActor(hidden_dim=8)
    critic = CentralizedCritic(hidden_dim=8)
    actor_opt = torch.optim.SGD(actor.parameters(), lr=1e-2)
    critic_opt = torch.optim.SGD(critic.parameters(), lr=1e-2)
    ckpt = tmp_path / "fail_save.safetensors"

    def _fail_save(*args: Any, **kwargs: Any) -> Path:
        raise OSError("simulated checkpoint write failure")

    monkeypatch.setattr(tp_mod, "save_checkpoint", _fail_save)
    with pytest.raises(OSError, match="simulated checkpoint write failure"):
        run_training_iteration(
            env,
            actor,
            critic,
            actor_opt,
            critic_opt,
            rollout_steps=3,
            epochs=1,
            minibatch_size=4,
            checkpoint_path=ckpt,
        )

"""Unit tests for Day 36 deterministic evaluation harness."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.learning import (
    DecentralizedActor,
    EpisodeEvaluation,
    EvaluationSummary,
    evaluate_actor,
)


def _clone_params(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def test_evaluate_actor_reproducible_no_grad_no_mutation_and_mode_restored() -> None:
    torch.manual_seed(42)
    actor = DecentralizedActor(hidden_dim=16)
    params_before = _clone_params(actor)

    grad_enabled_seen: list[bool] = []
    orig_forward = actor.forward

    def _spy_forward(obs: torch.Tensor) -> torch.Tensor:
        grad_enabled_seen.append(torch.is_grad_enabled())
        return orig_forward(obs)

    actor.forward = _spy_forward  # type: ignore[method-assign]
    actor.train(True)

    cfg = SimulationConfig(grid=GridConfig(width=6, height=6), num_drones=2, max_steps=5)
    res_a = evaluate_actor(actor, cfg, num_episodes=3, seed=100)
    res_b = evaluate_actor(actor, SwarmDisasterEnv(cfg), num_episodes=3, seed=100)

    assert actor.training is True
    assert grad_enabled_seen and all(not flag for flag in grad_enabled_seen)

    for p0, p1 in zip(params_before, actor.parameters(), strict=True):
        assert torch.equal(p0, p1)
        assert p1.grad is None

    assert isinstance(res_a, EvaluationSummary)
    assert res_a.num_episodes == 3
    assert [ep.seed for ep in res_a.episodes] == [100, 101, 102]
    assert res_a.mean_return == pytest.approx(res_b.mean_return)
    assert res_a.std_return == pytest.approx(res_b.std_return)
    assert res_a.mean_length == pytest.approx(res_b.mean_length)
    assert res_a.terminated_episodes == res_b.terminated_episodes
    assert res_a.truncated_episodes == res_b.truncated_episodes
    for ep_a, ep_b in zip(res_a.episodes, res_b.episodes, strict=True):
        assert isinstance(ep_a, EpisodeEvaluation)
        assert ep_a == ep_b


def test_evaluate_actor_exact_metrics_termination_truncation_and_tie_breaking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = DecentralizedActor(hidden_dim=8)
    chosen_actions_log: list[dict[str, int]] = []

    # Force tied logits where action 1 and action 3 tie at 2.0 -> lowest index 1 must win.
    def _tied_forward(obs: torch.Tensor) -> torch.Tensor:
        batch = obs.shape[0]
        row = torch.tensor([0.5, 2.0, -1.0, 2.0, 0.0], dtype=torch.float32)
        return row.unsqueeze(0).repeat(batch, 1)

    monkeypatch.setattr(actor, "forward", _tied_forward)

    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=4)
    env = SwarmDisasterEnv(cfg)

    episode_counter = {"idx": -1}
    step_in_ep = {"count": 0}
    seen_seeds: list[int | None] = []

    def _mock_reset(
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        del options
        seen_seeds.append(seed)
        episode_counter["idx"] += 1
        step_in_ep["count"] = 0
        env.agents = ["drone_0", "drone_1"]
        obs = {
            "drone_0": np.zeros((5, 5), dtype=np.int32),
            "drone_1": np.zeros((5, 5), dtype=np.int32),
        }
        return obs, {"drone_0": {}, "drone_1": {}}

    def _mock_step(
        actions: dict[str, int],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        chosen_actions_log.append(dict(actions))
        step_in_ep["count"] += 1
        ep = episode_counter["idx"]
        obs = {
            "drone_0": np.zeros((5, 5), dtype=np.int32),
            "drone_1": np.zeros((5, 5), dtype=np.int32),
        }
        if ep == 0:
            # Episode 0: 1 step, terminated=True, total_return = 1.0 + 2.0 = 3.0
            env.agents = []
            return (
                obs,
                {"drone_0": 1.0, "drone_1": 2.0},
                {"drone_0": True, "drone_1": True},
                {"drone_0": False, "drone_1": False},
                {"drone_0": {}, "drone_1": {}},
            )
        # Episode 1: 2 steps, truncated=True on step 2, return = 1.0 + 6.0 = 7.0
        if step_in_ep["count"] == 1:
            return (
                obs,
                {"drone_0": 0.5, "drone_1": 0.5},
                {"drone_0": False, "drone_1": False},
                {"drone_0": False, "drone_1": False},
                {"drone_0": {}, "drone_1": {}},
            )
        env.agents = []
        return (
            obs,
            {"drone_0": 3.0, "drone_1": 3.0},
            {"drone_0": False, "drone_1": False},
            {"drone_0": True, "drone_1": True},
            {"drone_0": {}, "drone_1": {}},
        )

    monkeypatch.setattr(env, "reset", _mock_reset)
    monkeypatch.setattr(env, "step", _mock_step)
    monkeypatch.setattr(env, "get_coverage_percentage", lambda: 25.0)

    summary = evaluate_actor(actor, env, num_episodes=2, seed=10)
    assert seen_seeds == [10, 11]
    assert all(act == {"drone_0": 1, "drone_1": 1} for act in chosen_actions_log)

    assert summary.num_episodes == 2
    assert summary.terminated_episodes == 1
    assert summary.truncated_episodes == 1
    assert summary.episodes[0].total_return == pytest.approx(3.0)
    assert summary.episodes[0].length == 1
    assert summary.episodes[1].total_return == pytest.approx(7.0)
    assert summary.episodes[1].length == 2
    assert summary.mean_return == pytest.approx(5.0)
    # Population std dev of [3.0, 7.0] is sqrt(((3-5)^2 + (7-5)^2) / 2) = 2.0
    assert summary.std_return == pytest.approx(2.0)
    assert summary.mean_length == pytest.approx(1.5)
    assert summary.mean_coverage_percentage == pytest.approx(25.0)


def test_evaluate_actor_restores_mode_on_exception_and_validates_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = DecentralizedActor(hidden_dim=8)
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=4)
    env = SwarmDisasterEnv(cfg)

    with pytest.raises(TypeError, match="DecentralizedActor"):
        evaluate_actor("not-an-actor", env, num_episodes=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="SwarmDisasterEnv or SimulationConfig"):
        evaluate_actor(actor, "not-an-env", num_episodes=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="num_episodes"):
        evaluate_actor(actor, env, num_episodes=0)

    with pytest.raises(TypeError, match="num_episodes"):
        evaluate_actor(actor, env, num_episodes=True)

    with pytest.raises(ValueError, match="seed"):
        evaluate_actor(actor, env, num_episodes=1, seed=-1)

    with pytest.raises(TypeError, match="seed"):
        evaluate_actor(actor, env, num_episodes=1, seed=False)

    actor.train(True)

    def _failing_step(actions: dict[str, int]) -> Any:
        raise RuntimeError("simulated step failure")

    monkeypatch.setattr(env, "step", _failing_step)
    with pytest.raises(RuntimeError, match="simulated step failure"):
        evaluate_actor(actor, env, num_episodes=1, seed=0)
    assert actor.training is True

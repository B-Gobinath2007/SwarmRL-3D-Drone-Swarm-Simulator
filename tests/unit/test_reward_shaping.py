"""Unit tests for Day 37 configurable reward-shaping experiments."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from swarmrl.domain import DroneAction, GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.learning import (
    DecentralizedActor,
    RewardComparisonEntry,
    RewardShapedSwarmEnv,
    RewardShapingConfig,
    evaluate_with_reward_shaping,
    load_experiment_config,
    run_experiment,
)


def test_reward_shaping_none_matches_baseline_env_exactly() -> None:
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=6)
    base_env = SwarmDisasterEnv(cfg)
    shaped_env = RewardShapedSwarmEnv(cfg, RewardShapingConfig(strategy="none"))

    obs_b, _ = base_env.reset(seed=12)
    obs_s, _ = shaped_env.reset(seed=12)
    assert obs_b.keys() == obs_s.keys()

    actions = {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.LEFT)}
    for _ in range(3):
        if not base_env.agents:
            break
        _, r_b, term_b, trunc_b, _ = base_env.step(actions)
        _, r_s, term_s, trunc_s, _ = shaped_env.step(actions)
        assert r_s == r_b
        assert term_s == term_b
        assert trunc_s == trunc_b
        assert shaped_env.last_base_rewards == r_b
        assert all(v == 0.0 for v in shaped_env.last_shaping_rewards.values())


def test_step_penalty_strategy_adds_exact_penalty_and_preserves_base() -> None:
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=6)
    shaped_env = RewardShapedSwarmEnv(
        cfg,
        RewardShapingConfig(strategy="step_penalty", step_penalty=-0.25),
    )
    shaped_env.reset(seed=4)
    _, total_r, _, _, _ = shaped_env.step(
        {"drone_0": int(DroneAction.STAY), "drone_1": int(DroneAction.STAY)}
    )
    for agent, total_val in total_r.items():
        assert shaped_env.last_shaping_rewards[agent] == pytest.approx(-0.25)
        assert total_val == pytest.approx(shaped_env.last_base_rewards[agent] - 0.25)


def test_potential_coverage_math_on_nonterminal_and_terminal_transitions() -> None:
    # 4x1 grid with 2 drones: reset places 2 drones (coverage = 50%).
    cfg = SimulationConfig(grid=GridConfig(width=4, height=1), num_drones=2, max_steps=5)
    shaping = RewardShapingConfig(
        strategy="potential_coverage",
        potential_scale=2.0,
        gamma=0.5,
    )
    env = RewardShapedSwarmEnv(cfg, shaping)
    env.reset(seed=3)
    phi_0 = 2.0 * (env.get_coverage_percentage() / 100.0)

    # Step 1: drone_0 moves RIGHT (explores new cell -> coverage increases), drone_1 stays.
    _, r1, term1, trunc1, _ = env.step(
        {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)}
    )
    assert not any(term1.values())
    assert not any(trunc1.values())
    phi_1 = 2.0 * (env.get_coverage_percentage() / 100.0)
    expected_f1 = 0.5 * phi_1 - phi_0
    for agent in r1:
        assert env.last_shaping_rewards[agent] == pytest.approx(expected_f1)
        assert r1[agent] == pytest.approx(env.last_base_rewards[agent] + expected_f1)

    # Step 2: drone_0 collides with drone_1 -> all_collided (terminated=True) -> Phi(s_term) = 0.0
    _, r2, term2, _, _ = env.step(
        {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)}
    )
    assert all(term2.values())
    expected_f2 = 0.5 * 0.0 - phi_1
    for agent in r2:
        assert env.last_shaping_rewards[agent] == pytest.approx(expected_f2)
        assert r2[agent] == pytest.approx(env.last_base_rewards[agent] + expected_f2)


def test_potential_coverage_truncation_uses_real_horizon_potential() -> None:
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=1)
    shaping = RewardShapingConfig(
        strategy="potential_coverage",
        potential_scale=4.0,
        gamma=0.9,
    )
    env = RewardShapedSwarmEnv(cfg, shaping)
    env.reset(seed=1)
    phi_0 = 4.0 * (env.get_coverage_percentage() / 100.0)

    _, r1, term1, trunc1, _ = env.step(
        {"drone_0": int(DroneAction.STAY), "drone_1": int(DroneAction.STAY)}
    )
    assert not any(term1.values())
    assert all(trunc1.values())
    phi_1 = 4.0 * (env.get_coverage_percentage() / 100.0)
    expected_f = 0.9 * phi_1 - phi_0
    for agent in r1:
        assert env.last_shaping_rewards[agent] == pytest.approx(expected_f)


def test_reward_shaping_config_validation() -> None:
    with pytest.raises(ValueError, match="strategy"):
        RewardShapingConfig(strategy="unknown")

    with pytest.raises(ValueError, match="step_penalty"):
        RewardShapingConfig(strategy="step_penalty", step_penalty=0.1)

    with pytest.raises(ValueError, match="potential_scale"):
        RewardShapingConfig(strategy="potential_coverage", potential_scale=-1.0)

    with pytest.raises(ValueError, match="gamma"):
        RewardShapingConfig(strategy="potential_coverage", gamma=1.2)

    with pytest.raises(ValueError, match="finite"):
        RewardShapingConfig(strategy="step_penalty", step_penalty=float("nan"))

    with pytest.raises(TypeError, match="numeric"):
        RewardShapingConfig(strategy="step_penalty", step_penalty=True)  # type: ignore[arg-type]


def test_experiment_and_evaluation_consistency_across_strategies(tmp_path: Path) -> None:
    yaml_file = tmp_path / "shaped_exp.yaml"
    yaml_file.write_text(
        """
name: shaped_run
seed: 15
environment:
  grid_width: 5
  grid_height: 5
  num_drones: 2
  max_steps: 4
model:
  actor_hidden_dim: 8
  critic_hidden_dim: 8
training:
  iterations: 1
  rollout_steps: 4
  epochs: 1
  minibatch_size: 4
reward_shaping:
  strategy: step_penalty
  step_penalty: -0.05
""",
        encoding="utf-8",
    )
    cfg = load_experiment_config(yaml_file)
    assert cfg.reward_shaping.strategy == "step_penalty"
    assert cfg.reward_shaping.step_penalty == pytest.approx(-0.05)

    res = run_experiment(cfg)
    assert len(res.iteration_results) == 1

    torch.manual_seed(15)
    actor = DecentralizedActor(hidden_dim=8)
    sim_cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=4)
    base_entry = evaluate_with_reward_shaping(
        actor,
        sim_cfg,
        RewardShapingConfig(strategy="none"),
        num_episodes=2,
        seed=50,
    )
    shaped_entry = evaluate_with_reward_shaping(
        actor,
        sim_cfg,
        RewardShapingConfig(strategy="step_penalty", step_penalty=-0.05),
        num_episodes=2,
        seed=50,
    )
    assert isinstance(base_entry, RewardComparisonEntry)
    assert base_entry.strategy == "none"
    assert shaped_entry.strategy == "step_penalty"
    assert "not directly comparable" in shaped_entry.reward_scale_note
    assert shaped_entry.evaluation.mean_return < base_entry.evaluation.mean_return


def test_potential_coverage_rejects_mismatched_training_gamma(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "mismatched_gamma.yaml"
    bad_yaml.write_text(
        """
training:
  gamma: 0.95
reward_shaping:
  strategy: potential_coverage
  gamma: 0.99
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reward_shaping.gamma must match training.gamma"):
        load_experiment_config(bad_yaml)

    # Matching gamma succeeds
    good_yaml = tmp_path / "matched_gamma.yaml"
    good_yaml.write_text(
        """
training:
  gamma: 0.95
reward_shaping:
  strategy: potential_coverage
  gamma: 0.95
""",
        encoding="utf-8",
    )
    cfg = load_experiment_config(good_yaml)
    assert cfg.reward_shaping.gamma == pytest.approx(0.95)

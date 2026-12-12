"""Unit tests for Day 38 scaling (up to 50 drones) and baseline comparison."""

from __future__ import annotations

import math

import pytest
import torch

from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig
from swarmrl.learning import (
    BaselineComparisonResult,
    DecentralizedActor,
    LearningScalingResult,
    benchmark_learning_scaling,
    compare_actor_with_random_baseline,
)


def test_benchmark_learning_scaling_up_to_50_drones() -> None:
    results = benchmark_learning_scaling(
        drone_counts=(1, 10, 25, 50),
        grid_width=15,
        grid_height=15,
        max_steps=4,
        rollout_steps=2,
        epochs=1,
        minibatch_size=16,
        eval_episodes=1,
        seed=42,
    )

    assert len(results) == 4
    assert [r.drone_count for r in results] == [1, 10, 25, 50]

    for res in results:
        assert isinstance(res, LearningScalingResult)
        assert res.batch_num_samples >= res.drone_count
        assert res.iteration_seconds > 0.0
        assert res.eval_seconds > 0.0
        assert math.isfinite(res.eval_mean_return)
        assert 0.0 <= res.eval_mean_coverage_percentage <= 100.0


def test_compare_actor_with_random_baseline_reproducible_and_exact_deltas() -> None:
    torch.manual_seed(7)
    actor = DecentralizedActor(hidden_dim=16)
    params_before = [p.detach().clone() for p in actor.parameters()]
    sim_cfg = SimulationConfig(
        grid=GridConfig(width=8, height=8),
        num_drones=4,
        max_steps=6,
    )

    res_a = compare_actor_with_random_baseline(
        actor,
        sim_cfg,
        num_episodes=3,
        env_seed=21,
        policy_seed=99,
    )
    res_b = compare_actor_with_random_baseline(
        actor,
        sim_cfg,
        num_episodes=3,
        env_seed=21,
        policy_seed=99,
    )

    assert isinstance(res_a, BaselineComparisonResult)
    assert res_a.num_episodes == 3
    assert res_a.actor_evaluation.mean_return == pytest.approx(
        res_b.actor_evaluation.mean_return
    )
    assert res_a.random_baseline.total_reward.mean == pytest.approx(
        res_b.random_baseline.total_reward.mean
    )
    assert res_a.return_delta_actor_minus_random == pytest.approx(
        res_a.actor_evaluation.mean_return - res_a.random_baseline.total_reward.mean
    )
    assert res_a.coverage_delta_actor_minus_random == pytest.approx(
        res_a.actor_evaluation.mean_coverage_percentage
        - res_a.random_baseline.coverage_percentage.mean
    )

    for p0, p1 in zip(params_before, actor.parameters(), strict=True):
        assert torch.equal(p0, p1)


def test_benchmark_and_comparison_validation_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        benchmark_learning_scaling(drone_counts=())

    with pytest.raises(ValueError, match="<= 50"):
        benchmark_learning_scaling(drone_counts=(51,))

    with pytest.raises(ValueError, match="grid area"):
        benchmark_learning_scaling(drone_counts=(10,), grid_width=3, grid_height=3)

    actor = DecentralizedActor(hidden_dim=8)
    sim_cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=4)

    with pytest.raises(TypeError, match="DecentralizedActor"):
        compare_actor_with_random_baseline("bad", sim_cfg)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="SimulationConfig"):
        compare_actor_with_random_baseline(actor, "bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="num_episodes"):
        compare_actor_with_random_baseline(actor, sim_cfg, num_episodes=0)

    with pytest.raises(ValueError, match="env_seed"):
        compare_actor_with_random_baseline(actor, sim_cfg, env_seed=-1)

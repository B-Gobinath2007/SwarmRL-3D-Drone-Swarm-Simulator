"""Unit and integration tests for multi-episode random-baseline benchmarking."""

from types import MappingProxyType

import pytest

import swarmrl.evaluation.random_baseline as rb_mod
from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.evaluation import (
    MAX_SEED,
    BenchmarkSummary,
    EpisodeSummary,
    RandomBaselineResult,
    aggregate_metric,
    run_random_baseline_benchmark,
    summarize_benchmark,
)


def test_aggregate_metric_known_values_and_single_element() -> None:
    """aggregate_metric computes exact mean, min, max, and ddof=0 std_dev."""
    stats = aggregate_metric([2, 4, 4, 4, 5, 5, 7, 9])
    assert stats.mean == pytest.approx(5.0)
    assert stats.minimum == pytest.approx(2.0)
    assert stats.maximum == pytest.approx(9.0)
    assert stats.std_dev == pytest.approx(2.0)

    single = aggregate_metric([42.5])
    assert single.mean == pytest.approx(42.5)
    assert single.minimum == pytest.approx(42.5)
    assert single.maximum == pytest.approx(42.5)
    assert single.std_dev == pytest.approx(0.0)


def test_aggregate_and_summarize_reject_invalid_inputs() -> None:
    """Empty sequences, bools, non-finite values, and bad types are rejected."""
    with pytest.raises(ValueError, match="at least one"):
        aggregate_metric([])

    with pytest.raises(TypeError):
        aggregate_metric([True])

    with pytest.raises(ValueError, match="finite"):
        aggregate_metric([float("nan")])

    with pytest.raises(ValueError, match="at least one"):
        summarize_benchmark([])

    with pytest.raises(TypeError):
        summarize_benchmark(["not_a_result"])  # type: ignore[list-item]


def test_summarize_benchmark_preserves_episode_per_agent_rewards() -> None:
    """summarize_benchmark preserves each episode's summary without mutating inputs."""
    ep1 = RandomBaselineResult(
        environment_seed=0,
        policy_seed=10,
        summary=EpisodeSummary(
            steps=4,
            coverage_percentage=50.0,
            total_reward=2.0,
            per_agent_rewards=MappingProxyType({"drone_0": 1.0, "drone_1": 1.0}),
            collided_drones=0,
            active_drones=2,
        ),
    )
    ep2 = RandomBaselineResult(
        environment_seed=1,
        policy_seed=11,
        summary=EpisodeSummary(
            steps=2,
            coverage_percentage=25.0,
            total_reward=-199.0,
            per_agent_rewards=MappingProxyType({"drone_0": -99.0, "drone_1": -100.0}),
            collided_drones=2,
            active_drones=0,
        ),
    )
    source = [ep1, ep2]
    summary = summarize_benchmark(source, base_env_seed=0, base_policy_seed=10)

    assert summary.num_episodes == 2
    assert summary.episodes == (ep1, ep2)
    assert summary.episodes[0].summary.per_agent_rewards["drone_0"] == 1.0
    assert summary.episodes[1].summary.per_agent_rewards["drone_0"] == -99.0
    assert summary.steps.mean == pytest.approx(3.0)
    assert summary.coverage_percentage.mean == pytest.approx(37.5)
    assert summary.total_reward.mean == pytest.approx(-98.5)
    assert summary.collided_drones.mean == pytest.approx(1.0)
    assert summary.active_drones.mean == pytest.approx(1.0)


def test_benchmark_seed_derivation_and_reproducibility() -> None:
    """Benchmark derives deterministic seeds and reproduces identical results."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=8)

    res_a = run_random_baseline_benchmark(
        cfg, num_episodes=3, base_env_seed=10, base_policy_seed=100
    )
    res_b = run_random_baseline_benchmark(
        cfg, num_episodes=3, base_env_seed=10, base_policy_seed=100
    )
    assert isinstance(res_a, BenchmarkSummary)
    assert res_a == res_b
    assert [ep.environment_seed for ep in res_a.episodes] == [10, 11, 12]
    assert [ep.policy_seed for ep in res_a.episodes] == [100, 101, 102]

    res_default = run_random_baseline_benchmark(cfg, num_episodes=3, base_env_seed=5)
    assert [ep.environment_seed for ep in res_default.episodes] == [5, 6, 7]
    assert [ep.policy_seed for ep in res_default.episodes] == [8, 9, 10]


def test_benchmark_rejects_invalid_episode_counts_and_seed_overflow() -> None:
    """Invalid episode counts, negative seeds, and seed-range overflows are rejected."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=5)

    for bad_count in (0, -2, True, "3"):
        with pytest.raises((TypeError, ValueError)):
            run_random_baseline_benchmark(cfg, num_episodes=bad_count)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=">= 0"):
        run_random_baseline_benchmark(cfg, num_episodes=2, base_env_seed=-1)

    with pytest.raises(ValueError, match="MAX_SEED"):
        run_random_baseline_benchmark(
            cfg, num_episodes=2, base_env_seed=MAX_SEED, base_policy_seed=0
        )


def test_benchmark_single_episode_has_zero_std_dev() -> None:
    """A one-episode benchmark has zero population standard deviation for all metrics."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=6)
    summary = run_random_baseline_benchmark(cfg, num_episodes=1, base_env_seed=0)

    assert summary.steps.std_dev == 0.0
    assert summary.coverage_percentage.std_dev == 0.0
    assert summary.total_reward.std_dev == 0.0
    assert summary.collided_drones.std_dev == 0.0
    assert summary.active_drones.std_dev == 0.0


def test_benchmark_uses_independent_envs_closes_all_and_propagates_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each episode creates and closes its own env; exceptions propagate after cleanup."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=5)
    created_envs: list[SwarmDisasterEnv] = []
    closed_flags: list[bool] = []

    class TrackingEnv(SwarmDisasterEnv):
        def __init__(self, config: SimulationConfig) -> None:
            super().__init__(config)
            created_envs.append(self)
            self._idx = len(created_envs)

        def step(self, actions):  # type: ignore[override]
            if self._idx == 2:
                raise RuntimeError("simulated episode failure")
            return super().step(actions)

        def close(self) -> None:
            closed_flags.append(True)

    monkeypatch.setattr(rb_mod, "SwarmDisasterEnv", TrackingEnv)

    with pytest.raises(RuntimeError, match="simulated episode failure"):
        run_random_baseline_benchmark(cfg, num_episodes=3, base_env_seed=0)

    assert len(created_envs) == 2
    assert len(closed_flags) == 2

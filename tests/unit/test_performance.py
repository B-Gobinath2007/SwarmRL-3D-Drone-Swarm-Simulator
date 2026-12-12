"""Unit tests for SwarmRL scaling and performance benchmarking utilities."""

import json

import pytest

import swarmrl.evaluation.performance as perf_mod
from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.evaluation import (
    PerformanceBenchmarkResult,
    benchmark_configuration,
    compute_latency_stats_ms,
)


def test_compute_latency_stats_ms_known_values_and_p95_threshold() -> None:
    """compute_latency_stats_ms computes exact stats and gates p95 on >= 20 samples."""
    small = compute_latency_stats_ms([1.0, 2.0, 3.0, 4.0])
    assert small.samples == 4
    assert small.mean_ms == pytest.approx(2.5)
    assert small.median_ms == pytest.approx(2.5)
    assert small.min_ms == pytest.approx(1.0)
    assert small.max_ms == pytest.approx(4.0)
    assert small.p95_ms is None

    large_samples = [float(i) for i in range(1, 21)]
    large = compute_latency_stats_ms(large_samples)
    assert large.samples == 20
    assert large.mean_ms == pytest.approx(10.5)
    assert large.median_ms == pytest.approx(10.5)
    assert large.p95_ms == pytest.approx(19.05)


def test_compute_latency_stats_ms_rejects_invalid_inputs() -> None:
    """compute_latency_stats_ms rejects empty, bool, negative, and non-finite samples."""
    with pytest.raises(ValueError, match="at least one"):
        compute_latency_stats_ms([])

    with pytest.raises(TypeError):
        compute_latency_stats_ms([True])

    with pytest.raises(ValueError, match=">= 0"):
        compute_latency_stats_ms([-0.1])

    with pytest.raises(ValueError, match="finite"):
        compute_latency_stats_ms([float("nan")])


def test_benchmark_configuration_validates_inputs() -> None:
    """benchmark_configuration validates config, repeats, and seeds."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=5)

    with pytest.raises(TypeError):
        benchmark_configuration("bad_cfg")  # type: ignore[arg-type]

    for bad_repeats in (0, -1, True):
        with pytest.raises((TypeError, ValueError)):
            benchmark_configuration(cfg, repeats=bad_repeats)

    with pytest.raises(ValueError, match=">= 0"):
        benchmark_configuration(cfg, repeats=1, environment_seed=-1)

    with pytest.raises(TypeError):
        benchmark_configuration(cfg, repeats=1, policy_seed=True)


def test_benchmark_handles_early_termination_and_zero_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-step episodes report step_latency_ms=None and steps_per_second=None."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=10)
    closed_calls: list[bool] = []

    class ZeroStepEnv(SwarmDisasterEnv):
        def reset(self, seed=None, options=None):  # type: ignore[override]
            obs, infos = super().reset(seed=seed, options=options)
            self.agents = []
            return obs, infos

        def close(self) -> None:
            closed_calls.append(True)

    monkeypatch.setattr(perf_mod, "SwarmDisasterEnv", ZeroStepEnv)
    result = benchmark_configuration(cfg, repeats=2, environment_seed=5, policy_seed=10)

    assert len(closed_calls) == 2
    assert result.actual_steps_per_repeat == (0, 0)
    assert result.total_steps_completed == 0
    assert result.step_latency_ms is None
    assert result.steps_per_second is None


def test_benchmark_closes_env_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment close() is called even when step() raises an exception."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=5)
    closed_calls: list[bool] = []

    class FailingEnv(SwarmDisasterEnv):
        def step(self, actions):  # type: ignore[override]
            raise RuntimeError("boom")

        def close(self) -> None:
            closed_calls.append(True)

    monkeypatch.setattr(perf_mod, "SwarmDisasterEnv", FailingEnv)
    with pytest.raises(RuntimeError, match="boom"):
        benchmark_configuration(cfg, repeats=1)

    assert closed_calls == [True]


def test_benchmark_integration_and_json_serialization() -> None:
    """Small real-environment benchmark produces valid metrics and JSON output."""
    cfg = SimulationConfig(grid=GridConfig(width=6, height=6), num_drones=3, max_steps=10)
    result = benchmark_configuration(
        cfg,
        repeats=2,
        environment_seed=42,
        policy_seed=100,
    )

    assert isinstance(result, PerformanceBenchmarkResult)
    assert result.drone_count == 3
    assert result.repeats == 2
    assert len(result.actual_steps_per_repeat) == 2
    assert result.total_steps_completed == sum(result.actual_steps_per_repeat)
    assert result.setup_ms.samples == 2
    assert result.reset_ms.samples == 2
    if result.total_steps_completed > 0:
        assert result.step_latency_ms is not None
        assert result.step_latency_ms.samples == result.total_steps_completed
        assert result.steps_per_second is not None

    parsed = json.loads(result.to_json())
    assert parsed["drone_count"] == 3
    assert parsed["memory_measurement"] == "not_collected"
    assert parsed["dependency_versions"]["swarmrl"] == "0.1.0"

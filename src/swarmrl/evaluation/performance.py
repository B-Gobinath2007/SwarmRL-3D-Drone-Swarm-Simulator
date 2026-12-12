"""Controlled scaling and performance benchmarking for SwarmDisasterEnv."""

import json
import math
import platform
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Final

import gymnasium as gym
import numpy as np
import pettingzoo

from swarmrl import __version__ as swarmrl_version
from swarmrl.baselines import RandomAgentPolicy
from swarmrl.domain import GridConfig, GridPosition, ObstacleMap
from swarmrl.env import SimulationConfig, SwarmDisasterEnv

P95_MIN_SAMPLES: Final[int] = 20
DEFAULT_SCALING_DRONE_COUNTS: Final[tuple[int, ...]] = (1, 10, 25, 50)


@dataclass(frozen=True, slots=True)
class LatencyStatsMs:
    """Latency summary statistics in milliseconds (p95 via linear interpolation)."""

    samples: int
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    p95_ms: float | None


@dataclass(frozen=True, slots=True)
class PerformanceBenchmarkResult:
    """Structured performance benchmark result for one simulation configuration."""

    drone_count: int
    grid_width: int
    grid_height: int
    obstacle_count: int
    environment_seed: int
    policy_seed: int
    requested_max_steps: int
    repeats: int
    actual_steps_per_repeat: tuple[int, ...]
    total_steps_completed: int
    setup_ms: LatencyStatsMs
    reset_ms: LatencyStatsMs
    step_latency_ms: LatencyStatsMs | None
    total_episode_runtime_seconds: float
    steps_per_second: float | None
    memory_measurement: str
    python_version: str
    dependency_versions: Mapping[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Convert result into a JSON-serializable dictionary."""
        return {
            "drone_count": self.drone_count,
            "grid_width": self.grid_width,
            "grid_height": self.grid_height,
            "obstacle_count": self.obstacle_count,
            "environment_seed": self.environment_seed,
            "policy_seed": self.policy_seed,
            "requested_max_steps": self.requested_max_steps,
            "repeats": self.repeats,
            "actual_steps_per_repeat": list(self.actual_steps_per_repeat),
            "total_steps_completed": self.total_steps_completed,
            "setup_ms": asdict(self.setup_ms),
            "reset_ms": asdict(self.reset_ms),
            "step_latency_ms": (
                asdict(self.step_latency_ms)
                if self.step_latency_ms is not None
                else None
            ),
            "total_episode_runtime_seconds": self.total_episode_runtime_seconds,
            "steps_per_second": self.steps_per_second,
            "memory_measurement": self.memory_measurement,
            "python_version": self.python_version,
            "dependency_versions": dict(self.dependency_versions),
        }

    def to_json(self, indent: int | None = 2) -> str:
        """Serialize result to JSON."""
        return json.dumps(self.to_dict(), indent=indent)


def compute_latency_stats_ms(samples_ms: Sequence[float]) -> LatencyStatsMs:
    """Compute mean, median, min, max, and optional p95 (samples >= 20) in ms."""
    if isinstance(samples_ms, (str, bytes)) or not isinstance(samples_ms, Sequence):
        raise TypeError(
            f"samples_ms must be a Sequence, got {type(samples_ms).__name__}"
        )
    if len(samples_ms) == 0:
        raise ValueError("samples_ms must contain at least one measurement")

    values: list[float] = []
    for sample in samples_ms:
        if isinstance(sample, bool) or not isinstance(sample, (int, float)):
            raise TypeError(
                f"latency sample must be numeric, got {type(sample).__name__}"
            )
        val = float(sample)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"latency sample must be finite and >= 0, got {sample}")
        values.append(val)

    p95 = (
        float(np.percentile(np.asarray(values, dtype=np.float64), 95, method="linear"))
        if len(values) >= P95_MIN_SAMPLES
        else None
    )
    return LatencyStatsMs(
        samples=len(values),
        mean_ms=statistics.fmean(values),
        median_ms=statistics.median(values),
        min_ms=min(values),
        max_ms=max(values),
        p95_ms=p95,
    )


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _validate_positive_int(value: object, name: str) -> int:
    val = _validate_non_negative_int(value, name)
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return val


def _verify_post_episode_correctness(
    env: SwarmDisasterEnv,
    config: SimulationConfig,
    actual_steps: int,
    step_rewards: Sequence[Mapping[str, float]],
) -> None:
    if env.get_step_count() != actual_steps:
        raise AssertionError(
            f"step count mismatch: env={env.get_step_count()} vs executed={actual_steps}"
        )
    pct = env.get_coverage_percentage()
    if not (0.0 <= pct <= 100.0):
        raise AssertionError(f"coverage out of range: {pct}")

    states = env.get_drone_states()
    positions = [s.position for s in states.values()]
    if len(positions) != len(set(positions)):
        raise AssertionError("overlapping drone positions detected")
    for state in states.values():
        if not config.grid.contains(state.position):
            raise AssertionError(f"drone out of bounds: {state.position}")
        if config.obstacles is not None and config.obstacles.has_obstacle(state.position):
            raise AssertionError(f"drone on obstacle: {state.position}")

    for reward_map in step_rewards:
        for reward in reward_map.values():
            if not math.isfinite(reward):
                raise AssertionError(f"non-finite reward detected: {reward}")


def benchmark_configuration(
    config: SimulationConfig,
    repeats: int = 3,
    environment_seed: int = 42,
    policy_seed: int = 1000,
    verify_correctness: bool = True,
) -> PerformanceBenchmarkResult:
    """Measure setup, reset, step latency, and throughput for a SimulationConfig."""
    if not isinstance(config, SimulationConfig):
        raise TypeError(
            f"config must be a SimulationConfig, got {type(config).__name__}"
        )
    repeat_count = _validate_positive_int(repeats, "repeats")
    env_seed_base = _validate_non_negative_int(environment_seed, "environment_seed")
    policy_seed_base = _validate_non_negative_int(policy_seed, "policy_seed")

    setup_samples: list[float] = []
    reset_samples: list[float] = []
    step_samples: list[float] = []
    steps_per_repeat: list[int] = []
    total_runtime_sec = 0.0

    for idx in range(repeat_count):
        t0 = time.perf_counter()
        env = SwarmDisasterEnv(config)
        setup_samples.append((time.perf_counter() - t0) * 1000.0)

        policy = RandomAgentPolicy(seed=policy_seed_base + idx)
        step_rewards: list[Mapping[str, float]] = []
        actual_steps = 0

        try:
            r0 = time.perf_counter()
            env.reset(seed=env_seed_base + idx)
            reset_samples.append((time.perf_counter() - r0) * 1000.0)

            ep_start = time.perf_counter()
            while env.agents:
                actions = policy.select_actions(env.agents, env.action_space)
                s0 = time.perf_counter()
                _, rewards, _, _, _ = env.step(actions)
                step_samples.append((time.perf_counter() - s0) * 1000.0)
                actual_steps += 1
                if verify_correctness:
                    step_rewards.append(rewards)
            total_runtime_sec += time.perf_counter() - ep_start

            if verify_correctness:
                _verify_post_episode_correctness(env, config, actual_steps, step_rewards)
        finally:
            env.close()

        steps_per_repeat.append(actual_steps)

    total_steps = sum(steps_per_repeat)
    throughput = (
        total_steps / total_runtime_sec
        if total_steps > 0 and total_runtime_sec > 0.0
        else None
    )
    dep_versions = MappingProxyType(
        {
            "swarmrl": swarmrl_version,
            "pettingzoo": pettingzoo.__version__,
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        }
    )

    return PerformanceBenchmarkResult(
        drone_count=config.num_drones,
        grid_width=config.grid.width,
        grid_height=config.grid.height,
        obstacle_count=len(config.obstacles) if config.obstacles is not None else 0,
        environment_seed=env_seed_base,
        policy_seed=policy_seed_base,
        requested_max_steps=config.max_steps,
        repeats=repeat_count,
        actual_steps_per_repeat=tuple(steps_per_repeat),
        total_steps_completed=total_steps,
        setup_ms=compute_latency_stats_ms(setup_samples),
        reset_ms=compute_latency_stats_ms(reset_samples),
        step_latency_ms=(
            compute_latency_stats_ms(step_samples) if step_samples else None
        ),
        total_episode_runtime_seconds=total_runtime_sec,
        steps_per_second=throughput,
        memory_measurement="not_collected",
        python_version=platform.python_version(),
        dependency_versions=dep_versions,
    )


def build_default_obstacle_map(
    grid: GridConfig,
    obstacle_count: int = 100,
    seed: int = 7,
) -> ObstacleMap:
    """Create a deterministic ObstacleMap on grid for scaling benchmarks."""
    count = _validate_non_negative_int(obstacle_count, "obstacle_count")
    if count > grid.width * grid.height:
        raise ValueError("obstacle_count exceeds grid capacity")
    rng = np.random.default_rng(seed)
    all_cells = [GridPosition(x=x, y=y) for y in range(grid.height) for x in range(grid.width)]
    chosen = rng.choice(len(all_cells), size=count, replace=False)
    return ObstacleMap.from_positions(grid, [all_cells[int(i)] for i in chosen])


def run_scaling_benchmark(
    drone_counts: Sequence[int] = DEFAULT_SCALING_DRONE_COUNTS,
    grid: GridConfig | None = None,
    obstacles: ObstacleMap | None = None,
    max_steps: int = 100,
    repeats: int = 3,
    environment_seed: int = 42,
    policy_seed: int = 1000,
) -> tuple[PerformanceBenchmarkResult, ...]:
    """Run controlled scaling benchmarks across drone_counts on a shared grid/obstacles."""
    target_grid = grid if grid is not None else GridConfig(width=50, height=50)
    target_obstacles = (
        obstacles
        if obstacles is not None
        else build_default_obstacle_map(target_grid, obstacle_count=100, seed=7)
    )
    results: list[PerformanceBenchmarkResult] = []
    for count in drone_counts:
        cfg = SimulationConfig(
            grid=target_grid,
            num_drones=count,
            max_steps=max_steps,
            obstacles=target_obstacles,
        )
        results.append(
            benchmark_configuration(
                config=cfg,
                repeats=repeats,
                environment_seed=environment_seed,
                policy_seed=policy_seed,
            )
        )
    return tuple(results)


if __name__ == "__main__":
    scaling_results = run_scaling_benchmark()
    print(json.dumps([r.to_dict() for r in scaling_results], indent=2))

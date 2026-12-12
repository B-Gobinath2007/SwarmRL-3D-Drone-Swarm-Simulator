"""Multi-episode random-baseline benchmarking and statistical summaries."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from swarmrl.env import SimulationConfig
from swarmrl.evaluation.random_baseline import (
    RandomBaselineResult,
    run_random_baseline_episode,
)

MAX_SEED: Final[int] = (2**63) - 1


@dataclass(frozen=True, slots=True)
class MetricStats:
    """Summary statistics (ddof=0 population std dev) for a single metric."""

    mean: float
    minimum: float
    maximum: float
    std_dev: float


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    """Immutable aggregate summary across multiple random-baseline episodes."""

    num_episodes: int
    base_env_seed: int
    base_policy_seed: int
    episodes: tuple[RandomBaselineResult, ...]
    steps: MetricStats
    coverage_percentage: MetricStats
    total_reward: MetricStats
    collided_drones: MetricStats
    active_drones: MetricStats


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _validate_seed_range(value: object, name: str, num_episodes: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    if value + (num_episodes - 1) > MAX_SEED:
        raise ValueError(
            f"{name} ({value}) + num_episodes - 1 exceeds MAX_SEED ({MAX_SEED})"
        )
    return value


def aggregate_metric(values: Sequence[float | int]) -> MetricStats:
    """Compute mean, min, max, and population std dev (ddof=0) without rounding."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"values must be a Sequence, got {type(values).__name__}")
    if len(values) == 0:
        raise ValueError("values must contain at least one element")

    floats: list[float] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise TypeError(
                f"metric values must be numeric, got {type(item).__name__}"
            )
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"metric value must be finite, got {item}")
        floats.append(val)

    n = len(floats)
    mean = sum(floats) / n
    variance = sum((v - mean) ** 2 for v in floats) / n
    return MetricStats(
        mean=mean,
        minimum=min(floats),
        maximum=max(floats),
        std_dev=math.sqrt(variance),
    )


def summarize_benchmark(
    episodes: Sequence[RandomBaselineResult],
    base_env_seed: int = 0,
    base_policy_seed: int = 0,
) -> BenchmarkSummary:
    """Aggregate existing RandomBaselineResult records into a BenchmarkSummary."""
    if isinstance(episodes, (str, bytes)) or not isinstance(episodes, Sequence):
        raise TypeError(f"episodes must be a Sequence, got {type(episodes).__name__}")
    if len(episodes) == 0:
        raise ValueError("episodes must contain at least one RandomBaselineResult")
    for ep in episodes:
        if not isinstance(ep, RandomBaselineResult):
            raise TypeError(
                f"each item must be RandomBaselineResult, got {type(ep).__name__}"
            )

    episode_tuple = tuple(episodes)
    return BenchmarkSummary(
        num_episodes=len(episode_tuple),
        base_env_seed=base_env_seed,
        base_policy_seed=base_policy_seed,
        episodes=episode_tuple,
        steps=aggregate_metric([ep.summary.steps for ep in episode_tuple]),
        coverage_percentage=aggregate_metric(
            [ep.summary.coverage_percentage for ep in episode_tuple]
        ),
        total_reward=aggregate_metric(
            [ep.summary.total_reward for ep in episode_tuple]
        ),
        collided_drones=aggregate_metric(
            [ep.summary.collided_drones for ep in episode_tuple]
        ),
        active_drones=aggregate_metric(
            [ep.summary.active_drones for ep in episode_tuple]
        ),
    )


def run_random_baseline_benchmark(
    config: SimulationConfig,
    num_episodes: int,
    base_env_seed: int = 0,
    base_policy_seed: int | None = None,
) -> BenchmarkSummary:
    """Run num_episodes independent episodes and return aggregate statistics."""
    if not isinstance(config, SimulationConfig):
        raise TypeError(
            f"config must be a SimulationConfig, got {type(config).__name__}"
        )
    count = _validate_positive_int(num_episodes, "num_episodes")
    env_seed_base = _validate_seed_range(base_env_seed, "base_env_seed", count)

    if base_policy_seed is None:
        if env_seed_base + (2 * count) - 1 > MAX_SEED:
            raise ValueError(
                "derived policy seed range exceeds MAX_SEED; provide base_policy_seed explicitly"
            )
        policy_seed_base = env_seed_base + count
    else:
        policy_seed_base = _validate_seed_range(
            base_policy_seed, "base_policy_seed", count
        )

    results: list[RandomBaselineResult] = []
    for idx in range(count):
        result = run_random_baseline_episode(
            config=config,
            environment_seed=env_seed_base + idx,
            policy_seed=policy_seed_base + idx,
        )
        results.append(result)

    return summarize_benchmark(
        episodes=results,
        base_env_seed=env_seed_base,
        base_policy_seed=policy_seed_base,
    )

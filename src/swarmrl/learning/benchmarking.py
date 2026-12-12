"""Learning scaling benchmarks (up to 50 drones) and random-baseline comparisons."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from swarmrl import MAX_DRONES
from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.evaluation.benchmark import BenchmarkSummary, run_random_baseline_benchmark
from swarmrl.learning.actor import DecentralizedActor
from swarmrl.learning.critic import CentralizedCritic
from swarmrl.learning.evaluation import EvaluationSummary, evaluate_actor
from swarmrl.learning.trainer import _validate_positive_int
from swarmrl.learning.training_pipeline import run_training_iteration


@dataclass(frozen=True, slots=True)
class LearningScalingResult:
    """Measured end-to-end learning + evaluation metrics for one drone count."""

    drone_count: int
    grid_width: int
    grid_height: int
    rollout_steps: int
    batch_num_samples: int
    epochs: int
    minibatch_size: int
    iteration_seconds: float
    eval_seconds: float
    eval_mean_return: float
    eval_mean_coverage_percentage: float
    peak_memory_note: str


@dataclass(frozen=True, slots=True)
class BaselineComparisonResult:
    """Comparison between a deterministic actor and the Phase 1 random baseline."""

    num_episodes: int
    env_seed: int
    policy_seed: int
    random_baseline: BenchmarkSummary
    actor_evaluation: EvaluationSummary
    return_delta_actor_minus_random: float
    coverage_delta_actor_minus_random: float


def _validate_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def benchmark_learning_scaling(
    drone_counts: Sequence[int] = (1, 10, 25, 50),
    *,
    grid_width: int = 20,
    grid_height: int = 20,
    max_steps: int = 10,
    rollout_steps: int = 4,
    epochs: int = 1,
    minibatch_size: int = 16,
    eval_episodes: int = 2,
    seed: int = 42,
) -> tuple[LearningScalingResult, ...]:
    """Run controlled CPU scaling benchmarks for PPO iteration + evaluation up to 50 drones."""
    if isinstance(drone_counts, (str, bytes)) or not isinstance(drone_counts, Sequence):
        raise TypeError(
            f"drone_counts must be a Sequence of ints, got {type(drone_counts).__name__}"
        )
    if not drone_counts:
        raise ValueError("drone_counts must not be empty")

    validated_counts: list[int] = []
    for idx, count in enumerate(drone_counts):
        c = _validate_positive_int(count, f"drone_counts[{idx}]")
        if c > MAX_DRONES:
            raise ValueError(
                f"drone_counts[{idx}] must be <= {MAX_DRONES}, got {c}"
            )
        validated_counts.append(c)

    width = _validate_positive_int(grid_width, "grid_width")
    height = _validate_positive_int(grid_height, "grid_height")
    steps_limit = _validate_positive_int(max_steps, "max_steps")
    rollout_len = _validate_positive_int(rollout_steps, "rollout_steps")
    num_epochs = _validate_positive_int(epochs, "epochs")
    mb_size = _validate_positive_int(minibatch_size, "minibatch_size")
    num_eval = _validate_positive_int(eval_episodes, "eval_episodes")
    base_seed = _validate_non_negative_int(seed, "seed")

    if width * height < max(validated_counts):
        raise ValueError(
            f"grid area ({width * height}) must be >= max drone count ({max(validated_counts)})"
        )

    results: list[LearningScalingResult] = []
    for idx, count in enumerate(validated_counts):
        run_seed = base_seed + idx * 100
        torch.manual_seed(run_seed)
        sim_cfg = SimulationConfig(
            grid=GridConfig(width=width, height=height),
            num_drones=count,
            max_steps=steps_limit,
        )
        env = SwarmDisasterEnv(sim_cfg)
        actor = DecentralizedActor()
        critic = CentralizedCritic()
        actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)

        action_gen = torch.Generator().manual_seed(run_seed + 1)
        mb_gen = torch.Generator().manual_seed(run_seed + 2)

        t0 = time.perf_counter()
        iter_res = run_training_iteration(
            env,
            actor,
            critic,
            actor_opt,
            critic_opt,
            rollout_steps=rollout_len,
            epochs=num_epochs,
            minibatch_size=mb_size,
            seed=run_seed,
            action_generator=action_gen,
            minibatch_generator=mb_gen,
        )
        iter_seconds = time.perf_counter() - t0

        t1 = time.perf_counter()
        eval_res = evaluate_actor(
            actor,
            sim_cfg,
            num_episodes=num_eval,
            seed=run_seed,
        )
        eval_seconds = time.perf_counter() - t1

        results.append(
            LearningScalingResult(
                drone_count=count,
                grid_width=width,
                grid_height=height,
                rollout_steps=rollout_len,
                batch_num_samples=iter_res.batch_num_samples,
                epochs=num_epochs,
                minibatch_size=mb_size,
                iteration_seconds=iter_seconds,
                eval_seconds=eval_seconds,
                eval_mean_return=eval_res.mean_return,
                eval_mean_coverage_percentage=eval_res.mean_coverage_percentage,
                peak_memory_note="CPU wall-clock benchmark only; peak RSS not instrumented",
            )
        )

    return tuple(results)


def compare_actor_with_random_baseline(
    actor: DecentralizedActor,
    sim_config: SimulationConfig,
    *,
    num_episodes: int = 5,
    env_seed: int = 42,
    policy_seed: int = 100,
) -> BaselineComparisonResult:
    """Compare deterministic ``actor`` evaluation against ``run_random_baseline_benchmark``."""
    if not isinstance(actor, DecentralizedActor):
        raise TypeError(
            f"actor must be a DecentralizedActor, got {type(actor).__name__}"
        )
    if not isinstance(sim_config, SimulationConfig):
        raise TypeError(
            f"sim_config must be a SimulationConfig, got {type(sim_config).__name__}"
        )
    episodes = _validate_positive_int(num_episodes, "num_episodes")
    base_env_seed = _validate_non_negative_int(env_seed, "env_seed")
    base_policy_seed = _validate_non_negative_int(policy_seed, "policy_seed")

    random_summary = run_random_baseline_benchmark(
        sim_config,
        num_episodes=episodes,
        base_env_seed=base_env_seed,
        base_policy_seed=base_policy_seed,
    )
    actor_summary = evaluate_actor(
        actor,
        sim_config,
        num_episodes=episodes,
        seed=base_env_seed,
    )
    return BaselineComparisonResult(
        num_episodes=episodes,
        env_seed=base_env_seed,
        policy_seed=base_policy_seed,
        random_baseline=random_summary,
        actor_evaluation=actor_summary,
        return_delta_actor_minus_random=(
            actor_summary.mean_return - random_summary.total_reward.mean
        ),
        coverage_delta_actor_minus_random=(
            actor_summary.mean_coverage_percentage
            - random_summary.coverage_percentage.mean
        ),
    )

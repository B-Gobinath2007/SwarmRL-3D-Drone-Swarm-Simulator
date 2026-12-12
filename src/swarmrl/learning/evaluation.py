"""Deterministic policy evaluation harness for SwarmRL."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.learning.actor import DecentralizedActor
from swarmrl.learning.trainer import _validate_positive_int


@dataclass(frozen=True, slots=True)
class EpisodeEvaluation:
    """Result of evaluating an actor deterministically for one episode."""

    episode_index: int
    seed: int | None
    total_return: float
    length: int
    terminated: bool
    truncated: bool
    coverage_percentage: float


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Aggregated deterministic evaluation metrics across episodes.

    ``std_return`` uses the population standard deviation (``ddof=0``) over
    ``episodes``; it is ``0.0`` when ``num_episodes == 1``.
    """

    num_episodes: int
    episodes: tuple[EpisodeEvaluation, ...]
    mean_return: float
    std_return: float
    mean_length: float
    mean_coverage_percentage: float
    terminated_episodes: int
    truncated_episodes: int


def evaluate_actor(
    actor: DecentralizedActor,
    env: SwarmDisasterEnv | SimulationConfig,
    *,
    num_episodes: int,
    seed: int | None = None,
) -> EvaluationSummary:
    """Evaluate ``actor`` deterministically on ``env`` without training updates.

    Selects actions via ``torch.argmax(logits, dim=-1)`` under
    ``torch.no_grad()`` in ``eval()`` mode (breaking exact logit ties by the
    lowest action index), keeps termination and truncation distinct, and
    restores ``actor.training`` even if an exception occurs.
    """
    if not isinstance(actor, DecentralizedActor):
        raise TypeError(
            f"actor must be a DecentralizedActor, got {type(actor).__name__}"
        )

    if isinstance(env, SimulationConfig):
        target_env = SwarmDisasterEnv(env)
    elif isinstance(env, SwarmDisasterEnv):
        target_env = env
    else:
        raise TypeError(
            "env must be a SwarmDisasterEnv or SimulationConfig, "
            f"got {type(env).__name__}"
        )

    episode_count = _validate_positive_int(num_episodes, "num_episodes")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")
        if seed < 0:
            raise ValueError(f"seed must be >= 0, got {seed}")

    first_param = next(actor.parameters(), None)
    actor_device = first_param.device if first_param is not None else torch.device("cpu")

    was_training = actor.training
    episode_results: list[EpisodeEvaluation] = []

    try:
        actor.eval()
        with torch.no_grad():
            for ep_idx in range(episode_count):
                ep_seed = (seed + ep_idx) if seed is not None else None
                observations, _ = target_env.reset(seed=ep_seed)
                if not target_env.agents:
                    raise RuntimeError(
                        f"environment has no active agents after reset at episode {ep_idx}"
                    )

                ep_return = 0.0
                ep_length = 0
                ep_terminated = False
                ep_truncated = False

                while target_env.agents:
                    active_agents = [
                        agent
                        for agent in target_env.possible_agents
                        if agent in target_env.agents
                    ]
                    if not active_agents:
                        break

                    obs_tensors = [
                        torch.as_tensor(observations[agent], dtype=torch.int32)
                        for agent in active_agents
                    ]
                    obs_batch = torch.stack(obs_tensors, dim=0).to(device=actor_device)
                    logits = actor(obs_batch)
                    if not bool(torch.isfinite(logits).all().item()):
                        raise ValueError(
                            f"actor produced non-finite logits during episode {ep_idx}"
                        )

                    # Deterministic greedy selection: lowest index wins exact ties.
                    chosen_indices = torch.argmax(logits, dim=-1)
                    actions = {
                        agent: int(chosen_indices[i].item())
                        for i, agent in enumerate(active_agents)
                    }

                    observations, rewards, terminations, truncations, _ = (
                        target_env.step(actions)
                    )
                    for agent in active_agents:
                        reward_val = float(rewards[agent])
                        if not math.isfinite(reward_val):
                            raise ValueError(
                                f"environment returned non-finite reward {reward_val!r} "
                                f"for {agent!r} in episode {ep_idx}"
                            )
                        ep_return += reward_val

                    ep_length += 1
                    ep_terminated = any(terminations.values())
                    ep_truncated = any(truncations.values())
                    if ep_terminated or ep_truncated:
                        break

                episode_results.append(
                    EpisodeEvaluation(
                        episode_index=ep_idx,
                        seed=ep_seed,
                        total_return=ep_return,
                        length=ep_length,
                        terminated=ep_terminated,
                        truncated=ep_truncated,
                        coverage_percentage=float(target_env.get_coverage_percentage()),
                    )
                )
    finally:
        actor.train(was_training)

    returns = [ep.total_return for ep in episode_results]
    mean_return = sum(returns) / episode_count
    variance = sum((r - mean_return) ** 2 for r in returns) / episode_count
    std_return = math.sqrt(variance)

    mean_length = sum(ep.length for ep in episode_results) / episode_count
    mean_coverage = sum(ep.coverage_percentage for ep in episode_results) / episode_count
    terminated_episodes = sum(1 for ep in episode_results if ep.terminated)
    truncated_episodes = sum(1 for ep in episode_results if ep.truncated)

    return EvaluationSummary(
        num_episodes=episode_count,
        episodes=tuple(episode_results),
        mean_return=mean_return,
        std_return=std_return,
        mean_length=mean_length,
        mean_coverage_percentage=mean_coverage,
        terminated_episodes=terminated_episodes,
        truncated_episodes=truncated_episodes,
    )

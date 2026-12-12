"""Deterministic episode evaluation metrics for SwarmRL."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from swarmrl.domain import DroneStatus
from swarmrl.env.swarm_env import SwarmDisasterEnv


@dataclass(frozen=True, slots=True)
class EpisodeSummary:
    """Immutable summary of a SwarmDisasterEnv episode."""

    steps: int
    coverage_percentage: float
    total_reward: float
    per_agent_rewards: Mapping[str, float]
    collided_drones: int
    active_drones: int


def summarize_episode(
    env: SwarmDisasterEnv,
    step_rewards: Sequence[Mapping[str, float]],
) -> EpisodeSummary:
    """Compute deterministic episode metrics without mutating environment state."""
    if not isinstance(env, SwarmDisasterEnv):
        raise TypeError(
            f"env must be a SwarmDisasterEnv, got {type(env).__name__}"
        )
    if isinstance(step_rewards, (str, bytes)) or not isinstance(step_rewards, Sequence):
        raise TypeError(
            f"step_rewards must be a Sequence, got {type(step_rewards).__name__}"
        )

    possible = set(env.possible_agents)
    cumulative: dict[str, float] = {agent: 0.0 for agent in env.possible_agents}

    for step_map in step_rewards:
        if not isinstance(step_map, Mapping):
            raise TypeError(
                f"each step_rewards entry must be a Mapping, got {type(step_map).__name__}"
            )
        for agent, reward in step_map.items():
            if agent not in possible:
                raise ValueError(f"Unknown agent in step_rewards: {agent}")
            if isinstance(reward, bool) or not isinstance(reward, (int, float)):
                raise TypeError(
                    f"reward for {agent} must be numeric, got {type(reward).__name__}"
                )
            val = float(reward)
            if not math.isfinite(val):
                raise ValueError(f"reward for {agent} must be finite, got {reward}")
            cumulative[agent] += val

    states = env.get_drone_states()
    collided_drones = sum(
        1 for state in states.values() if state.status is DroneStatus.COLLIDED
    )
    active_drones = sum(
        1 for state in states.values() if state.status is DroneStatus.ACTIVE
    )

    return EpisodeSummary(
        steps=env.get_step_count(),
        coverage_percentage=env.get_coverage_percentage(),
        total_reward=sum(cumulative.values()),
        per_agent_rewards=MappingProxyType(cumulative),
        collided_drones=collided_drones,
        active_drones=active_drones,
    )

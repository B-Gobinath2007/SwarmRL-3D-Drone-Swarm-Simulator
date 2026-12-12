"""Baseline reward calculation models and functions for SwarmRL."""

import math
from collections.abc import Iterable
from dataclasses import dataclass


def _validate_finite_number(value: object, field_name: str) -> float:
    """Validate that a reward parameter is a finite int or float (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a float, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {value}")
    return val


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Immutable baseline reward weights (initial hypotheses pending tuning)."""

    exploration_reward: float = 1.0
    collision_penalty: float = -100.0
    step_reward: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "exploration_reward",
            _validate_finite_number(self.exploration_reward, "exploration_reward"),
        )
        object.__setattr__(
            self,
            "collision_penalty",
            _validate_finite_number(self.collision_penalty, "collision_penalty"),
        )
        object.__setattr__(
            self,
            "step_reward",
            _validate_finite_number(self.step_reward, "step_reward"),
        )


def compute_step_rewards(
    agent_ids: Iterable[str],
    newly_explored_agents: set[str] | frozenset[str],
    newly_collided_agents: set[str] | frozenset[str],
    config: RewardConfig | None = None,
) -> dict[str, float]:
    """Compute deterministic per-agent rewards from resolved step outcomes."""
    cfg = config if config is not None else RewardConfig()
    if not isinstance(cfg, RewardConfig):
        raise TypeError(f"config must be a RewardConfig, got {type(cfg).__name__}")
    if not isinstance(newly_explored_agents, (set, frozenset)):
        raise TypeError(
            "newly_explored_agents must be a set or frozenset, "
            f"got {type(newly_explored_agents).__name__}"
        )
    if not isinstance(newly_collided_agents, (set, frozenset)):
        raise TypeError(
            "newly_collided_agents must be a set or frozenset, "
            f"got {type(newly_collided_agents).__name__}"
        )

    rewards: dict[str, float] = {}
    for agent in agent_ids:
        if not isinstance(agent, str):
            raise TypeError(f"agent id must be a str, got {type(agent).__name__}")
        if agent in newly_collided_agents:
            rewards[agent] = cfg.collision_penalty
        elif agent in newly_explored_agents:
            rewards[agent] = cfg.exploration_reward
        else:
            rewards[agent] = cfg.step_reward
    return rewards

"""Configurable reward-shaping strategies and comparison utilities for SwarmRL."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.learning.evaluation import EvaluationSummary, evaluate_actor

VALID_SHAPING_STRATEGIES: Final[frozenset[str]] = frozenset(
    {"none", "step_penalty", "potential_coverage"}
)


def _validate_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value}")
    return val


@dataclass(frozen=True, slots=True)
class RewardShapingConfig:
    """Validated opt-in reward-shaping strategy configuration.

    Strategies:
    - ``"none"``: Baseline unmodified environment rewards (``F = 0.0``).
    - ``"step_penalty"``: Adds constant ``step_penalty <= 0.0`` per active agent step.
    - ``"potential_coverage"``: Potential-based shaping
      ``F(s, s') = gamma * Phi(s') - Phi(s)`` where
      ``Phi(s) = potential_scale * (coverage_percentage / 100.0)`` and
      ``Phi(s_terminal) = 0.0`` on genuinely terminated transitions.
      Note: ``build_joint_state()`` encodes local 5x5 observations rather than the
      global coverage mask, so ``Phi(s)`` is not strictly recoverable from
      ``joint_state`` alone (the critic Markov-state assumption is approximate).
    """

    strategy: str = "none"
    step_penalty: float = -0.01
    potential_scale: float = 1.0
    gamma: float = 0.99

    def __post_init__(self) -> None:
        if not isinstance(self.strategy, str) or self.strategy not in VALID_SHAPING_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {sorted(VALID_SHAPING_STRATEGIES)}, "
                f"got {self.strategy!r}"
            )
        penalty = _validate_finite_float(self.step_penalty, "step_penalty")
        if penalty > 0.0:
            raise ValueError(f"step_penalty must be <= 0.0, got {penalty}")
        object.__setattr__(self, "step_penalty", penalty)

        scale = _validate_finite_float(self.potential_scale, "potential_scale")
        if scale < 0.0:
            raise ValueError(f"potential_scale must be >= 0.0, got {scale}")
        object.__setattr__(self, "potential_scale", scale)

        gamma_val = _validate_finite_float(self.gamma, "gamma")
        if not 0.0 <= gamma_val <= 1.0:
            raise ValueError(f"gamma must be in [0.0, 1.0], got {gamma_val}")
        object.__setattr__(self, "gamma", gamma_val)


class RewardShapedSwarmEnv(SwarmDisasterEnv):
    """SwarmDisasterEnv subclass applying opt-in reward shaping without altering termination.

    Preserves ``SwarmDisasterEnv`` compatibility (``isinstance(..., SwarmDisasterEnv)``)
    while recording ``last_base_rewards`` and ``last_shaping_rewards`` separately on
    every step.
    """

    def __init__(
        self,
        config: SimulationConfig,
        shaping_config: RewardShapingConfig | None = None,
    ) -> None:
        super().__init__(config)
        cfg = shaping_config if shaping_config is not None else RewardShapingConfig()
        if not isinstance(cfg, RewardShapingConfig):
            raise TypeError(
                f"shaping_config must be a RewardShapingConfig, got {type(cfg).__name__}"
            )
        self.shaping_config = cfg
        self._last_potential: float = 0.0
        self.last_base_rewards: dict[str, float] = {}
        self.last_shaping_rewards: dict[str, float] = {}

    def _compute_potential(self) -> float:
        return self.shaping_config.potential_scale * (
            self.get_coverage_percentage() / 100.0
        )

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.int32]], dict[str, dict[str, Any]]]:
        observations, infos = super().reset(seed=seed, options=options)
        self._last_potential = self._compute_potential()
        self.last_base_rewards = {}
        self.last_shaping_rewards = {}
        return observations, infos

    def step(
        self,
        actions: dict[str, int],
    ) -> tuple[
        dict[str, NDArray[np.int32]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        observations, base_rewards, terminations, truncations, infos = super().step(actions)
        if not base_rewards:
            self.last_base_rewards = {}
            self.last_shaping_rewards = {}
            return observations, base_rewards, terminations, truncations, infos

        strategy = self.shaping_config.strategy
        shaping_rewards: dict[str, float]

        if strategy == "none":
            shaping_rewards = {agent: 0.0 for agent in base_rewards}
        elif strategy == "step_penalty":
            penalty = self.shaping_config.step_penalty
            shaping_rewards = {agent: penalty for agent in base_rewards}
        else:
            # potential_coverage: F(s, s') = gamma * Phi(s') - Phi(s)
            # On genuinely terminated transitions, Phi(s_terminal) = 0.0.
            phi_prev = self._last_potential
            any_terminated = any(terminations.values())
            phi_next = 0.0 if any_terminated else self._compute_potential()
            shaping_val = self.shaping_config.gamma * phi_next - phi_prev
            self._last_potential = phi_next
            shaping_rewards = {agent: shaping_val for agent in base_rewards}

        total_rewards = {
            agent: base_rewards[agent] + shaping_rewards[agent]
            for agent in base_rewards
        }
        self.last_base_rewards = dict(base_rewards)
        self.last_shaping_rewards = dict(shaping_rewards)
        return observations, total_rewards, terminations, truncations, infos


@dataclass(frozen=True, slots=True)
class RewardComparisonEntry:
    """Distinguishable evaluation summary for one reward-shaping strategy."""

    strategy: str
    shaping_config: RewardShapingConfig
    evaluation: EvaluationSummary
    reward_scale_note: str


def evaluate_with_reward_shaping(
    actor: Any,
    sim_config: SimulationConfig,
    shaping_config: RewardShapingConfig,
    *,
    num_episodes: int,
    seed: int | None = None,
) -> RewardComparisonEntry:
    """Evaluate ``actor`` deterministically under a configured ``RewardShapingConfig``."""
    env = RewardShapedSwarmEnv(sim_config, shaping_config)
    summary = evaluate_actor(actor, env, num_episodes=num_episodes, seed=seed)
    if shaping_config.strategy == "none":
        note = "baseline unmodified environment reward scale"
    elif shaping_config.strategy == "step_penalty":
        note = (
            f"includes additive step_penalty={shaping_config.step_penalty} "
            "per active agent step; returns are not directly comparable to baseline"
        )
    else:
        note = (
            f"includes potential_coverage shaping (scale={shaping_config.potential_scale}, "
            f"gamma={shaping_config.gamma}); returns are not directly comparable to baseline"
        )
    return RewardComparisonEntry(
        strategy=shaping_config.strategy,
        shaping_config=shaping_config,
        evaluation=summary,
        reward_scale_note=note,
    )

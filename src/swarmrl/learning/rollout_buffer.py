"""Validated rollout storage foundation for SwarmRL MAPPO."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import torch
from numpy.typing import NDArray

from swarmrl import MAX_DRONES
from swarmrl.env import OBSERVATION_WINDOW_SIZE
from swarmrl.learning.actor import NUM_ACTIONS, NUM_CELL_CATEGORIES
from swarmrl.learning.critic import JOINT_STATE_DIM


def _validate_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value}")
    return val


def _validate_agent_keys(
    mapping: object,
    expected_agents: set[str],
    field_name: str,
) -> Mapping[str, object]:
    if not isinstance(mapping, Mapping):
        raise TypeError(
            f"{field_name} must be a Mapping, got {type(mapping).__name__}"
        )
    if set(mapping.keys()) != expected_agents:
        raise ValueError(
            f"{field_name} keys must match agent_order exactly"
        )
    return mapping


@dataclass(frozen=True, slots=True)
class RolloutStep:
    """Immutable, validated single-step rollout record for MAPPO."""

    agent_order: tuple[str, ...]
    observations: Mapping[str, NDArray[np.int32]]
    actions: Mapping[str, int]
    rewards: Mapping[str, float]
    terminations: Mapping[str, bool]
    truncations: Mapping[str, bool]
    joint_state: torch.Tensor
    log_probs: Mapping[str, float] | None = None
    value_estimate: float | None = None
    terminal_next_value: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.agent_order, (str, bytes)) or not isinstance(
            self.agent_order, Sequence
        ):
            raise TypeError(
                f"agent_order must be a Sequence, got {type(self.agent_order).__name__}"
            )
        seen: set[str] = set()
        ordered: list[str] = []
        for agent in self.agent_order:
            if not isinstance(agent, str):
                raise TypeError(
                    f"agent_order entries must be str, got {type(agent).__name__}"
                )
            if not agent.strip():
                raise ValueError("agent_order entries must be non-empty strings")
            if agent in seen:
                raise ValueError(f"duplicate agent_id in agent_order: {agent}")
            seen.add(agent)
            ordered.append(agent)
        if len(ordered) > MAX_DRONES:
            raise ValueError(
                f"agent_order length ({len(ordered)}) exceeds MAX_DRONES ({MAX_DRONES})"
            )
        object.__setattr__(self, "agent_order", tuple(ordered))

        obs_map = _validate_agent_keys(self.observations, seen, "observations")
        clean_obs: dict[str, NDArray[np.int32]] = {}
        for agent in ordered:
            arr = obs_map[agent]
            if not isinstance(arr, np.ndarray):
                raise TypeError(
                    f"observation for {agent} must be np.ndarray, got {type(arr).__name__}"
                )
            if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
                raise TypeError(
                    f"observation for {agent} must have an integer dtype, got {arr.dtype}"
                )
            if arr.shape != (OBSERVATION_WINDOW_SIZE, OBSERVATION_WINDOW_SIZE):
                raise ValueError(
                    f"observation for {agent} must have shape "
                    f"({OBSERVATION_WINDOW_SIZE}, {OBSERVATION_WINDOW_SIZE}), "
                    f"got {arr.shape}"
                )
            min_v = int(arr.min())
            max_v = int(arr.max())
            if min_v < 0 or max_v >= NUM_CELL_CATEGORIES:
                raise ValueError(
                    f"observation for {agent} cell encodings must be in "
                    f"[0, {NUM_CELL_CATEGORIES - 1}], got range [{min_v}, {max_v}]"
                )
            clean_obs[agent] = arr.astype(np.int32, copy=True)
        object.__setattr__(self, "observations", MappingProxyType(clean_obs))

        act_map = _validate_agent_keys(self.actions, seen, "actions")
        clean_acts: dict[str, int] = {}
        for agent in ordered:
            act = act_map[agent]
            if isinstance(act, bool) or not isinstance(act, int):
                raise TypeError(
                    f"action for {agent} must be an int, got {type(act).__name__}"
                )
            if not 0 <= act < NUM_ACTIONS:
                raise ValueError(
                    f"action for {agent} must be in [0, {NUM_ACTIONS - 1}], got {act}"
                )
            clean_acts[agent] = act
        object.__setattr__(self, "actions", MappingProxyType(clean_acts))

        rew_map = _validate_agent_keys(self.rewards, seen, "rewards")
        clean_rews = {
            agent: _validate_finite_float(rew_map[agent], f"reward[{agent}]")
            for agent in ordered
        }
        object.__setattr__(self, "rewards", MappingProxyType(clean_rews))

        term_map = _validate_agent_keys(self.terminations, seen, "terminations")
        clean_terms: dict[str, bool] = {}
        for agent in ordered:
            flag = term_map[agent]
            if not isinstance(flag, bool):
                raise TypeError(
                    f"terminations[{agent}] must be bool, got {type(flag).__name__}"
                )
            clean_terms[agent] = flag
        object.__setattr__(self, "terminations", MappingProxyType(clean_terms))

        trunc_map = _validate_agent_keys(self.truncations, seen, "truncations")
        clean_truncs: dict[str, bool] = {}
        for agent in ordered:
            flag = trunc_map[agent]
            if not isinstance(flag, bool):
                raise TypeError(
                    f"truncations[{agent}] must be bool, got {type(flag).__name__}"
                )
            clean_truncs[agent] = flag
        object.__setattr__(self, "truncations", MappingProxyType(clean_truncs))

        if not isinstance(self.joint_state, torch.Tensor):
            raise TypeError(
                f"joint_state must be a torch.Tensor, got {type(self.joint_state).__name__}"
            )
        if not self.joint_state.is_floating_point():
            raise TypeError(
                f"joint_state must have a floating-point dtype, got {self.joint_state.dtype}"
            )
        if self.joint_state.shape != (JOINT_STATE_DIM,):
            raise ValueError(
                f"joint_state must have shape ({JOINT_STATE_DIM},), "
                f"got {tuple(self.joint_state.shape)}"
            )
        if not bool(torch.isfinite(self.joint_state).all().item()):
            raise ValueError("joint_state must contain only finite values")
        object.__setattr__(
            self,
            "joint_state",
            self.joint_state.detach().to(device="cpu", dtype=torch.float32).clone(),
        )

        if self.log_probs is not None:
            lp_map = _validate_agent_keys(self.log_probs, seen, "log_probs")
            clean_lps = {
                agent: _validate_finite_float(lp_map[agent], f"log_probs[{agent}]")
                for agent in ordered
            }
            object.__setattr__(self, "log_probs", MappingProxyType(clean_lps))

        if self.value_estimate is not None:
            object.__setattr__(
                self,
                "value_estimate",
                _validate_finite_float(self.value_estimate, "value_estimate"),
            )

        if self.terminal_next_value is not None:
            object.__setattr__(
                self,
                "terminal_next_value",
                _validate_finite_float(
                    self.terminal_next_value, "terminal_next_value"
                ),
            )

    def clone(self) -> "RolloutStep":
        """Return a deep defensive copy of this RolloutStep."""
        return RolloutStep(
            agent_order=self.agent_order,
            observations={k: v.copy() for k, v in self.observations.items()},
            actions=dict(self.actions),
            rewards=dict(self.rewards),
            terminations=dict(self.terminations),
            truncations=dict(self.truncations),
            joint_state=self.joint_state.clone(),
            log_probs=dict(self.log_probs) if self.log_probs is not None else None,
            value_estimate=self.value_estimate,
            terminal_next_value=self.terminal_next_value,
        )


class RolloutBuffer:
    """Fixed-capacity chronological storage for validated RolloutStep records."""

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError(
                f"capacity must be an int, got {type(capacity).__name__}"
            )
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self._capacity = capacity
        self._steps: list[RolloutStep] = []

    @property
    def capacity(self) -> int:
        """Maximum number of rollout steps this buffer can store."""
        return self._capacity

    @property
    def remaining_capacity(self) -> int:
        """Number of free slots remaining before the buffer is full."""
        return self._capacity - len(self._steps)

    @property
    def is_full(self) -> bool:
        """Return True when the buffer has reached its capacity."""
        return len(self._steps) >= self._capacity

    def __len__(self) -> int:
        return len(self._steps)

    def append(self, step: RolloutStep) -> None:
        """Append one validated RolloutStep defensively; reject if buffer is full."""
        if self.is_full:
            raise RuntimeError(
                f"RolloutBuffer is full (capacity={self._capacity}); clear before appending"
            )
        if not isinstance(step, RolloutStep):
            raise TypeError(
                f"step must be a RolloutStep, got {type(step).__name__}"
            )
        self._steps.append(step.clone())

    def get_records(self) -> tuple[RolloutStep, ...]:
        """Return defensive copies of all stored records in insertion order."""
        return tuple(step.clone() for step in self._steps)

    def clear(self) -> None:
        """Remove all stored records so the buffer can be reused."""
        self._steps.clear()

"""Generalized Advantage Estimation (GAE) for SwarmRL MAPPO."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from swarmrl.learning.rollout_buffer import RolloutStep


def _validate_unit_interval(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {value}")
    return val


def _validate_optional_finite_float(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric or None, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value}")
    return val


@dataclass(frozen=True, slots=True)
class GAEResult:
    """Immutable per-timestep, per-agent GAE advantages and value-target returns."""

    advantages: tuple[Mapping[str, float], ...]
    returns: tuple[Mapping[str, float], ...]
    gamma: float
    gae_lambda: float


def compute_gae(
    records: Sequence[RolloutStep],
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    next_value: float | None = None,
) -> GAEResult:
    """Compute per-agent GAE advantages and returns (R_t = A_t + V_t).

    Uses a shared centralized value baseline V_t per timestep and keeps
    termination (no bootstrap, no recursion) distinct from truncation
    (bootstraps from next_value, no cross-episode advantage recursion).
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError(
            f"records must be a Sequence, got {type(records).__name__}"
        )
    if len(records) == 0:
        raise ValueError("records must contain at least one RolloutStep")

    gamma_val = _validate_unit_interval(gamma, "gamma")
    lambda_val = _validate_unit_interval(gae_lambda, "gae_lambda")
    bootstrap_value = _validate_optional_finite_float(next_value, "next_value")

    values: list[float] = []
    for idx, step in enumerate(records):
        if not isinstance(step, RolloutStep):
            raise TypeError(
                f"records[{idx}] must be a RolloutStep, got {type(step).__name__}"
            )
        if step.value_estimate is None:
            raise ValueError(
                f"records[{idx}].value_estimate is required for GAE calculation"
            )
        values.append(float(step.value_estimate))

    final_step = records[-1]
    final_needs_next_value = any(
        (not final_step.terminations[agent])
        and not (
            final_step.truncations[agent]
            and final_step.terminal_next_value is not None
        )
        for agent in final_step.agent_order
    )
    if final_needs_next_value and bootstrap_value is None:
        raise ValueError(
            "next_value is required when the final rollout step has non-terminal agents"
        )

    num_steps = len(records)
    adv_per_step: list[Mapping[str, float]] = [MappingProxyType({})] * num_steps
    ret_per_step: list[Mapping[str, float]] = [MappingProxyType({})] * num_steps
    next_advantages: dict[str, float] = {}

    for t in range(num_steps - 1, -1, -1):
        step = records[t]
        v_t = values[t]

        step_advantages: dict[str, float] = {}
        step_returns: dict[str, float] = {}

        for agent in step.agent_order:
            terminated = step.terminations[agent]
            truncated = step.truncations[agent]

            bootstrap_mask = 0.0 if terminated else 1.0
            continue_mask = 0.0 if (terminated or truncated) else 1.0

            if terminated:
                v_next = 0.0
            elif truncated:
                if step.terminal_next_value is not None:
                    v_next = float(step.terminal_next_value)
                elif t == num_steps - 1 and bootstrap_value is not None:
                    v_next = bootstrap_value
                else:
                    raise ValueError(
                        f"records[{t}].terminal_next_value is required for truncated "
                        "transitions to avoid bootstrapping from a reset state"
                    )
            elif t + 1 < num_steps:
                v_next = values[t + 1]
            else:
                if bootstrap_value is None:
                    raise ValueError(
                        "next_value is required when the final rollout step is non-terminal"
                    )
                v_next = bootstrap_value

            delta = step.rewards[agent] + (gamma_val * bootstrap_mask * v_next) - v_t
            prev_adv = next_advantages.get(agent, 0.0)
            advantage = delta + (gamma_val * lambda_val * continue_mask * prev_adv)

            step_advantages[agent] = advantage
            step_returns[agent] = advantage + v_t

        adv_per_step[t] = MappingProxyType(step_advantages)
        ret_per_step[t] = MappingProxyType(step_returns)
        next_advantages = step_advantages

    return GAEResult(
        advantages=tuple(adv_per_step),
        returns=tuple(ret_per_step),
        gamma=gamma_val,
        gae_lambda=lambda_val,
    )

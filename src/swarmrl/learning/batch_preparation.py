"""Rollout-to-PPO batch preparation for SwarmRL MAPPO."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from swarmrl.learning.gae import compute_gae
from swarmrl.learning.rollout_buffer import RolloutStep
from swarmrl.learning.trainer import PPOTrainingBatch


def prepare_ppo_batch(
    records: Sequence[RolloutStep],
    *,
    next_value: float | None = None,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> PPOTrainingBatch:
    """Convert collected rollout steps into an aligned ``PPOTrainingBatch``.

    Computes GAE advantages and returns via :func:`compute_gae`, then flattens
    active agent samples chronologically across ``records`` (outer loop over
    timestep ``t``, inner loop over ``records[t].agent_order``) without
    normalizing advantages.
    """
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of RolloutStep")
    if not records:
        raise ValueError("records must not be empty")

    gae_result = compute_gae(
        records,
        gamma=gamma,
        gae_lambda=gae_lambda,
        next_value=next_value,
    )

    obs_list: list[torch.Tensor] = []
    action_list: list[int] = []
    log_prob_list: list[float] = []
    advantage_list: list[float] = []
    return_list: list[list[float]] = []
    joint_state_list: list[torch.Tensor] = []

    for t, step in enumerate(records):
        if not step.agent_order:
            continue
        if step.log_probs is None:
            raise ValueError(f"record[{t}].log_probs must not be None")

        step_advantages = gae_result.advantages[t]
        step_returns = gae_result.returns[t]
        joint_state_tensor = step.joint_state.detach().to(dtype=torch.float32)

        for agent in step.agent_order:
            if agent not in step.log_probs:
                raise ValueError(f"record[{t}].log_probs is missing agent {agent!r}")
            log_prob = float(step.log_probs[agent])
            if not math.isfinite(log_prob):
                raise ValueError(
                    f"record[{t}].log_probs[{agent!r}] must be finite, got {log_prob!r}"
                )

            obs_tensor = torch.from_numpy(step.observations[agent]).to(dtype=torch.int32)
            obs_list.append(obs_tensor)
            action_list.append(int(step.actions[agent]))
            log_prob_list.append(log_prob)
            advantage_list.append(float(step_advantages[agent]))
            return_list.append([float(step_returns[agent])])
            joint_state_list.append(joint_state_tensor)

    if not obs_list:
        raise ValueError("no active agent samples found in rollout records")

    return PPOTrainingBatch(
        observations=torch.stack(obs_list, dim=0),
        actions=torch.tensor(action_list, dtype=torch.int64),
        old_log_probs=torch.tensor(log_prob_list, dtype=torch.float32),
        advantages=torch.tensor(advantage_list, dtype=torch.float32),
        returns=torch.tensor(return_list, dtype=torch.float32),
        joint_states=torch.stack(joint_state_list, dim=0),
    )

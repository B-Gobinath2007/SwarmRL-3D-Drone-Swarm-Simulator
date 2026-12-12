"""End-to-end single-iteration PPO training pipeline runner for SwarmRL."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from swarmrl.env import SwarmDisasterEnv
from swarmrl.learning.actor import DecentralizedActor
from swarmrl.learning.batch_preparation import prepare_ppo_batch
from swarmrl.learning.checkpointing import (
    _validate_metadata_mapping,
    _validate_path,
    save_checkpoint,
)
from swarmrl.learning.critic import CentralizedCritic
from swarmrl.learning.minibatch import normalize_advantages
from swarmrl.learning.ppo import (
    _validate_clip_epsilon,
    _validate_non_negative_coef,
)
from swarmrl.learning.ppo_update import (
    _validate_optimizer_for_model,
    _validate_positive_float,
)
from swarmrl.learning.rollout_buffer import RolloutBuffer
from swarmrl.learning.rollout_collector import RolloutCollectionSummary, collect_rollout
from swarmrl.learning.trainer import (
    PPOTrainingBatch,
    PPOTrainingResult,
    _validate_positive_int,
    train_ppo_epochs,
)


@dataclass(frozen=True, slots=True)
class PPOTrainingIterationResult:
    """Summary of one collect -> GAE/batch -> PPO train -> checkpoint iteration."""

    rollout_summary: RolloutCollectionSummary
    training_result: PPOTrainingResult
    advantages_normalized: bool
    batch_num_samples: int
    checkpoint_path: Path | None


def _validate_unit_interval_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or not 0.0 <= val <= 1.0:
        raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {value}")
    return val


def run_training_iteration(
    env: SwarmDisasterEnv,
    actor: DecentralizedActor,
    critic: CentralizedCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    *,
    rollout_steps: int,
    epochs: int = 4,
    minibatch_size: int = 64,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    normalize_advantages_enabled: bool = True,
    advantage_norm_eps: float = 1e-8,
    clip_epsilon: float = 0.2,
    value_loss_coef: float = 0.5,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    shuffle: bool = True,
    seed: int | None = None,
    action_generator: torch.Generator | None = None,
    minibatch_generator: torch.Generator | None = None,
    checkpoint_path: str | os.PathLike[str] | None = None,
    checkpoint_metadata: Mapping[str, str] | None = None,
) -> PPOTrainingIterationResult:
    """Run one PPO training iteration over ``env`` without mutating caller buffers.

    Orchestrates :func:`collect_rollout`, :func:`prepare_ppo_batch`, optional
    batch-only :func:`normalize_advantages`, :func:`train_ppo_epochs`, and
    optional :func:`save_checkpoint` after training succeeds.
    """
    if not isinstance(env, SwarmDisasterEnv):
        raise TypeError(f"env must be a SwarmDisasterEnv, got {type(env).__name__}")
    if not isinstance(actor, DecentralizedActor):
        raise TypeError(
            f"actor must be a DecentralizedActor, got {type(actor).__name__}"
        )
    if not isinstance(critic, CentralizedCritic):
        raise TypeError(
            f"critic must be a CentralizedCritic, got {type(critic).__name__}"
        )
    if actor_optimizer is critic_optimizer:
        raise ValueError("actor_optimizer and critic_optimizer must be distinct")
    _validate_optimizer_for_model(actor_optimizer, actor, "actor_optimizer")
    _validate_optimizer_for_model(critic_optimizer, critic, "critic_optimizer")

    num_rollout_steps = _validate_positive_int(rollout_steps, "rollout_steps")
    num_epochs = _validate_positive_int(epochs, "epochs")
    mb_size = _validate_positive_int(minibatch_size, "minibatch_size")
    gamma_val = _validate_unit_interval_float(gamma, "gamma")
    gae_lambda_val = _validate_unit_interval_float(gae_lambda, "gae_lambda")

    if not isinstance(normalize_advantages_enabled, bool):
        raise TypeError(
            "normalize_advantages_enabled must be a bool, "
            f"got {type(normalize_advantages_enabled).__name__}"
        )
    norm_eps = _validate_positive_float(advantage_norm_eps, "advantage_norm_eps")
    eps = _validate_clip_epsilon(clip_epsilon)
    c_v = _validate_non_negative_coef(value_loss_coef, "value_loss_coef")
    c_h = _validate_non_negative_coef(entropy_coef, "entropy_coef")
    grad_clip = _validate_positive_float(max_grad_norm, "max_grad_norm")

    if not isinstance(shuffle, bool):
        raise TypeError(f"shuffle must be a bool, got {type(shuffle).__name__}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")
    if action_generator is not None and not isinstance(action_generator, torch.Generator):
        raise TypeError(
            "action_generator must be a torch.Generator or None, "
            f"got {type(action_generator).__name__}"
        )
    if minibatch_generator is not None and not isinstance(
        minibatch_generator, torch.Generator
    ):
        raise TypeError(
            "minibatch_generator must be a torch.Generator or None, "
            f"got {type(minibatch_generator).__name__}"
        )

    validated_ckpt_path: Path | None = None
    if checkpoint_path is not None:
        validated_ckpt_path = _validate_path(checkpoint_path)
        if validated_ckpt_path.exists() and validated_ckpt_path.is_dir():
            raise IsADirectoryError(
                f"checkpoint path points to a directory: {validated_ckpt_path}"
            )
        if not validated_ckpt_path.parent.is_dir():
            raise FileNotFoundError(
                f"checkpoint destination directory does not exist: {validated_ckpt_path.parent}"
            )
        _validate_metadata_mapping(
            checkpoint_metadata,
            name="checkpoint_metadata",
            allow_reserved=False,
        )

    buffer = RolloutBuffer(capacity=num_rollout_steps)
    rollout_summary = collect_rollout(
        env,
        actor,
        critic,
        buffer,
        num_steps=num_rollout_steps,
        seed=seed,
        action_generator=action_generator,
    )

    batch = prepare_ppo_batch(
        buffer.get_records(),
        next_value=rollout_summary.final_bootstrap_value,
        gamma=gamma_val,
        gae_lambda=gae_lambda_val,
    )

    if normalize_advantages_enabled:
        normalized_adv = normalize_advantages(batch.advantages, eps=norm_eps)
        batch = PPOTrainingBatch(
            observations=batch.observations,
            actions=batch.actions,
            old_log_probs=batch.old_log_probs,
            advantages=normalized_adv,
            returns=batch.returns,
            joint_states=batch.joint_states,
        )

    training_result = train_ppo_epochs(
        actor,
        critic,
        actor_optimizer,
        critic_optimizer,
        batch,
        epochs=num_epochs,
        minibatch_size=mb_size,
        clip_epsilon=eps,
        value_loss_coef=c_v,
        entropy_coef=c_h,
        max_grad_norm=grad_clip,
        shuffle=shuffle,
        generator=minibatch_generator,
    )

    saved_checkpoint: Path | None = None
    if validated_ckpt_path is not None:
        saved_checkpoint = save_checkpoint(
            validated_ckpt_path,
            actor,
            critic,
            metadata=checkpoint_metadata,
        )

    return PPOTrainingIterationResult(
        rollout_summary=rollout_summary,
        training_result=training_result,
        advantages_normalized=normalize_advantages_enabled,
        batch_num_samples=int(batch.observations.shape[0]),
        checkpoint_path=saved_checkpoint,
    )

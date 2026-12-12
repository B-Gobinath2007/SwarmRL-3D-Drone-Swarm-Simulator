"""Single-minibatch PPO optimization step for SwarmRL."""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from swarmrl.learning.actor import DecentralizedActor
from swarmrl.learning.critic import CentralizedCritic
from swarmrl.learning.ppo import compute_ppo_losses


@dataclass(frozen=True, slots=True)
class PPOUpdateMetrics:
    """Detached scalar metrics produced by a single PPO minibatch update."""

    total_loss: float
    policy_loss: float
    value_loss: float
    entropy: float
    actor_grad_norm: float
    critic_grad_norm: float


def _validate_positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value}")
    return val


def _validate_optimizer_for_model(
    optimizer: object,
    model: nn.Module,
    name: str,
) -> list[nn.Parameter]:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError(
            f"{name} must be a torch.optim.Optimizer, got {type(optimizer).__name__}"
        )
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError(f"{name} model has no trainable parameters")
    opt_param_ids = {
        id(p)
        for group in optimizer.param_groups
        for p in group.get("params", [])
    }
    missing = [p for p in trainable if id(p) not in opt_param_ids]
    if missing:
        raise ValueError(
            f"{name} does not manage all trainable parameters of its model"
        )
    return trainable


def _validate_finite_gradients(params: list[nn.Parameter], name: str) -> None:
    for param in params:
        if param.grad is not None and not bool(torch.isfinite(param.grad).all().item()):
            raise ValueError(f"non-finite gradient detected in {name}")


def ppo_update_step(
    actor: DecentralizedActor,
    critic: CentralizedCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    joint_states: torch.Tensor,
    *,
    clip_epsilon: float = 0.2,
    value_loss_coef: float = 0.5,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 0.5,
) -> PPOUpdateMetrics:
    """Perform one validated PPO optimizer step over a single aligned minibatch.

    Preserves caller model modes and tensor devices. Validates both actor and
    critic gradients before stepping either optimizer; note that an arbitrary
    runtime failure inside an optimizer's ``step()`` after the first optimizer
    has stepped cannot be rolled back without a parameter-snapshot mechanism.
    """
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

    grad_clip = _validate_positive_float(max_grad_norm, "max_grad_norm")
    actor_params = _validate_optimizer_for_model(actor_optimizer, actor, "actor_optimizer")
    critic_params = _validate_optimizer_for_model(
        critic_optimizer, critic, "critic_optimizer"
    )

    if not isinstance(observations, torch.Tensor) or observations.ndim != 3:
        raise ValueError("observations must be a 3D tensor of shape (N, 5, 5)")
    if not isinstance(joint_states, torch.Tensor) or joint_states.ndim != 2:
        raise ValueError("joint_states must be a 2D tensor of shape (N, 7550)")
    batch_size = observations.shape[0]
    if batch_size < 1 or joint_states.shape[0] != batch_size:
        raise ValueError(
            f"batch size mismatch: observations={observations.shape[0]} vs "
            f"joint_states={joint_states.shape[0]}"
        )
    if not isinstance(returns, torch.Tensor) or returns.shape != (batch_size, 1):
        actual = (
            tuple(returns.shape)
            if isinstance(returns, torch.Tensor)
            else type(returns).__name__
        )
        raise ValueError(f"returns must have shape ({batch_size}, 1), got {actual}")

    actor_optimizer.zero_grad(set_to_none=True)
    critic_optimizer.zero_grad(set_to_none=True)

    try:
        logits = actor(observations)
        predicted_values = critic(joint_states)
        breakdown = compute_ppo_losses(
            logits=logits,
            actions=actions,
            old_log_probs=old_log_probs,
            advantages=advantages,
            predicted_values=predicted_values,
            returns=returns,
            clip_epsilon=clip_epsilon,
            value_loss_coef=value_loss_coef,
            entropy_coef=entropy_coef,
        )

        for loss_name, loss_val in (
            ("total_loss", breakdown.total_loss),
            ("policy_loss", breakdown.policy_loss),
            ("value_loss", breakdown.value_loss),
            ("entropy", breakdown.entropy),
        ):
            if not bool(torch.isfinite(loss_val).all().item()):
                raise ValueError(f"non-finite {loss_name} computed")

        breakdown.total_loss.backward()  # type: ignore[no-untyped-call]

        _validate_finite_gradients(actor_params, "actor")
        _validate_finite_gradients(critic_params, "critic")

        actor_norm = float(
            torch.nn.utils.clip_grad_norm_(actor_params, grad_clip).item()
        )
        critic_norm = float(
            torch.nn.utils.clip_grad_norm_(critic_params, grad_clip).item()
        )
        if not (math.isfinite(actor_norm) and math.isfinite(critic_norm)):
            raise ValueError("non-finite gradient norm after clipping")
    except Exception:
        actor_optimizer.zero_grad(set_to_none=True)
        critic_optimizer.zero_grad(set_to_none=True)
        raise

    actor_optimizer.step()
    critic_optimizer.step()

    return PPOUpdateMetrics(
        total_loss=float(breakdown.total_loss.detach().item()),
        policy_loss=float(breakdown.policy_loss.detach().item()),
        value_loss=float(breakdown.value_loss.detach().item()),
        entropy=float(breakdown.entropy.detach().item()),
        actor_grad_norm=actor_norm,
        critic_grad_norm=critic_norm,
    )

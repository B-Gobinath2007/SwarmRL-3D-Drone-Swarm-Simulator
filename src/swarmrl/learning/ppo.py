"""PPO clipped policy objective, value loss, and entropy components for SwarmRL."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _validate_clip_epsilon(clip_epsilon: object) -> float:
    if isinstance(clip_epsilon, bool) or not isinstance(clip_epsilon, (int, float)):
        raise TypeError(
            f"clip_epsilon must be numeric, got {type(clip_epsilon).__name__}"
        )
    eps = float(clip_epsilon)
    if not math.isfinite(eps) or not (0.0 < eps < 1.0):
        raise ValueError(
            f"clip_epsilon must be finite and in (0.0, 1.0), got {clip_epsilon}"
        )
    return eps


def _validate_non_negative_coef(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    coef = float(value)
    if not math.isfinite(coef) or coef < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value}")
    return coef


def _validate_finite_float_tensor(tensor: object, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype, got {tensor.dtype}")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} must contain only finite values")
    return tensor


@dataclass(frozen=True, slots=True)
class PPOLossBreakdown:
    """Scalar PPO loss terms for minimization: policy_loss + c_V * value_loss - c_H * entropy."""

    total_loss: torch.Tensor
    policy_loss: torch.Tensor
    value_loss: torch.Tensor
    entropy: torch.Tensor


def compute_ppo_policy_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
) -> torch.Tensor:
    """Compute the negative clipped PPO surrogate objective for gradient minimization.

    Expects 1D tensors of identical shape ``(N,)`` with ``N >= 1``. Caller-provided
    advantages are used directly without implicit normalization.
    """
    eps = _validate_clip_epsilon(clip_epsilon)
    cur_lp = _validate_finite_float_tensor(log_probs, "log_probs")
    old_lp = _validate_finite_float_tensor(old_log_probs, "old_log_probs")
    adv = _validate_finite_float_tensor(advantages, "advantages")

    if cur_lp.ndim != 1 or old_lp.ndim != 1 or adv.ndim != 1:
        raise ValueError(
            "log_probs, old_log_probs, and advantages must be 1D tensors"
        )
    if not (cur_lp.shape == old_lp.shape == adv.shape):
        raise ValueError(
            f"shape mismatch: log_probs={tuple(cur_lp.shape)}, "
            f"old_log_probs={tuple(old_lp.shape)}, advantages={tuple(adv.shape)}"
        )

    ratios = torch.exp(cur_lp - old_lp)
    unclipped = ratios * adv
    clipped = torch.clamp(ratios, 1.0 - eps, 1.0 + eps) * adv
    return -torch.minimum(unclipped, clipped).mean()


def compute_value_loss(
    predicted_values: torch.Tensor,
    returns: torch.Tensor,
) -> torch.Tensor:
    """Compute mean squared error between predicted values and GAE return targets.

    Requires identical shapes ``(N,)`` or ``(N, 1)`` with ``N >= 1`` (no broadcasting).
    """
    preds = _validate_finite_float_tensor(predicted_values, "predicted_values")
    targets = _validate_finite_float_tensor(returns, "returns")

    if preds.ndim not in (1, 2) or (preds.ndim == 2 and preds.shape[1] != 1):
        raise ValueError(
            f"predicted_values must have shape (N,) or (N, 1), got {tuple(preds.shape)}"
        )
    if preds.shape != targets.shape:
        raise ValueError(
            f"shape mismatch: predicted_values={tuple(preds.shape)} vs "
            f"returns={tuple(targets.shape)}"
        )

    return torch.mean((preds - targets) ** 2)


def compute_policy_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Compute mean categorical entropy H(pi) from unnormalized actor logits."""
    validated = _validate_finite_float_tensor(logits, "logits")
    if validated.ndim not in (1, 2):
        raise ValueError(f"logits must be 1D or 2D, got {validated.ndim}D")
    if validated.shape[-1] < 1:
        raise ValueError("logits action dimension must be >= 1")

    log_probs_all = F.log_softmax(validated, dim=-1)
    probs = torch.exp(log_probs_all)
    per_sample_entropy = -(
        torch.where(probs > 0.0, probs * log_probs_all, torch.zeros_like(probs))
    ).sum(dim=-1)
    return per_sample_entropy.mean()


def compute_ppo_losses(
    logits: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    predicted_values: torch.Tensor,
    returns: torch.Tensor,
    clip_epsilon: float = 0.2,
    value_loss_coef: float = 0.5,
    entropy_coef: float = 0.01,
) -> PPOLossBreakdown:
    """Compute combined PPO loss: policy_loss + c_V * value_loss - c_H * entropy."""
    eps = _validate_clip_epsilon(clip_epsilon)
    c_v = _validate_non_negative_coef(value_loss_coef, "value_loss_coef")
    c_h = _validate_non_negative_coef(entropy_coef, "entropy_coef")

    validated_logits = _validate_finite_float_tensor(logits, "logits")
    if validated_logits.ndim != 2:
        raise ValueError(
            f"logits must have shape (N, num_actions), got {tuple(validated_logits.shape)}"
        )
    if not isinstance(actions, torch.Tensor):
        raise TypeError(f"actions must be a torch.Tensor, got {type(actions).__name__}")
    if actions.dtype == torch.bool or actions.is_floating_point():
        raise TypeError(f"actions must have an integer dtype, got {actions.dtype}")
    if actions.ndim != 1 or actions.shape[0] != validated_logits.shape[0]:
        raise ValueError(
            f"actions must have shape ({validated_logits.shape[0]},), "
            f"got {tuple(actions.shape)}"
        )
    min_act = int(actions.min().item())
    max_act = int(actions.max().item())
    if min_act < 0 or max_act >= validated_logits.shape[1]:
        raise ValueError(
            f"actions must be in [0, {validated_logits.shape[1] - 1}], "
            f"got range [{min_act}, {max_act}]"
        )

    log_probs_all = F.log_softmax(validated_logits, dim=-1)
    log_probs = log_probs_all.gather(1, actions.unsqueeze(1)).squeeze(1)
    entropy = compute_policy_entropy(validated_logits)
    policy_loss = compute_ppo_policy_loss(
        log_probs=log_probs,
        old_log_probs=old_log_probs,
        advantages=advantages,
        clip_epsilon=eps,
    )
    value_loss = compute_value_loss(
        predicted_values=predicted_values,
        returns=returns,
    )
    total_loss = policy_loss + (c_v * value_loss) - (c_h * entropy)

    return PPOLossBreakdown(
        total_loss=total_loss,
        policy_loss=policy_loss,
        value_loss=value_loss,
        entropy=entropy,
    )

"""Multi-epoch PPO training over prepared rollout batches for SwarmRL."""

import math
from dataclasses import dataclass

import torch

from swarmrl.env import OBSERVATION_WINDOW_SIZE
from swarmrl.learning.actor import NUM_ACTIONS, NUM_CELL_CATEGORIES, DecentralizedActor
from swarmrl.learning.critic import JOINT_STATE_DIM, CentralizedCritic
from swarmrl.learning.minibatch import iter_minibatch_indices
from swarmrl.learning.ppo import (
    _validate_clip_epsilon,
    _validate_finite_float_tensor,
    _validate_non_negative_coef,
)
from swarmrl.learning.ppo_update import (
    _validate_optimizer_for_model,
    _validate_positive_float,
    ppo_update_step,
)


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def _validate_int_tensor(
    tensor: object,
    name: str,
    expected_tail_shape: tuple[int, ...],
    min_val: int,
    max_val: int,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype == torch.bool or tensor.is_floating_point():
        raise TypeError(f"{name} must have an integer dtype, got {tensor.dtype}")
    if tensor.ndim != 1 + len(expected_tail_shape) or tensor.shape[0] < 1:
        raise ValueError(
            f"{name} must have shape (N >= 1, {', '.join(map(str, expected_tail_shape))}), "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.shape[1:] != expected_tail_shape:
        raise ValueError(
            f"{name} tail shape must be {expected_tail_shape}, got {tuple(tensor.shape[1:])}"
        )
    lo = int(tensor.min().item())
    hi = int(tensor.max().item())
    if lo < min_val or hi > max_val:
        raise ValueError(
            f"{name} values must be in [{min_val}, {max_val}], got range [{lo}, {hi}]"
        )
    return tensor


@dataclass(frozen=True, slots=True)
class PPOTrainingBatch:
    """Validated, aligned collection of prepared PPO training tensors."""

    observations: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    joint_states: torch.Tensor

    def __post_init__(self) -> None:
        obs = _validate_int_tensor(
            self.observations,
            "observations",
            (OBSERVATION_WINDOW_SIZE, OBSERVATION_WINDOW_SIZE),
            0,
            NUM_CELL_CATEGORIES - 1,
        )
        acts = _validate_int_tensor(
            self.actions,
            "actions",
            (),
            0,
            NUM_ACTIONS - 1,
        )
        old_lp = _validate_finite_float_tensor(self.old_log_probs, "old_log_probs")
        adv = _validate_finite_float_tensor(self.advantages, "advantages")
        rets = _validate_finite_float_tensor(self.returns, "returns")
        joints = _validate_finite_float_tensor(self.joint_states, "joint_states")

        n = obs.shape[0]
        if acts.shape != (n,):
            raise ValueError(f"actions must have shape ({n},), got {tuple(acts.shape)}")
        if old_lp.shape != (n,):
            raise ValueError(
                f"old_log_probs must have shape ({n},), got {tuple(old_lp.shape)}"
            )
        if adv.shape != (n,):
            raise ValueError(
                f"advantages must have shape ({n},), got {tuple(adv.shape)}"
            )
        if rets.shape != (n, 1):
            raise ValueError(
                f"returns must have shape ({n}, 1), got {tuple(rets.shape)}"
            )
        if joints.shape != (n, JOINT_STATE_DIM):
            raise ValueError(
                f"joint_states must have shape ({n}, {JOINT_STATE_DIM}), "
                f"got {tuple(joints.shape)}"
            )

    @property
    def num_samples(self) -> int:
        """Number of aligned transition samples in this batch."""
        return int(self.observations.shape[0])


@dataclass(frozen=True, slots=True)
class PPOEpochMetrics:
    """Aggregated metrics for one PPO epoch.

    Loss and entropy values are sample-weighted means across minibatches;
    ``mean_actor_grad_norm`` and ``mean_critic_grad_norm`` are unweighted means
    of per-update gradient norms.
    """

    epoch: int
    updates: int
    samples: int
    total_loss: float
    policy_loss: float
    value_loss: float
    entropy: float
    mean_actor_grad_norm: float
    mean_critic_grad_norm: float


@dataclass(frozen=True, slots=True)
class PPOTrainingResult:
    """Aggregated metrics across all completed PPO epochs.

    Loss and entropy values are sample-weighted means across all updates;
    ``mean_actor_grad_norm`` and ``mean_critic_grad_norm`` are unweighted means
    of per-update gradient norms.
    """

    epochs_completed: int
    updates_completed: int
    samples_processed: int
    epoch_metrics: tuple[PPOEpochMetrics, ...]
    total_loss: float
    policy_loss: float
    value_loss: float
    entropy: float
    mean_actor_grad_norm: float
    mean_critic_grad_norm: float


def train_ppo_epochs(
    actor: DecentralizedActor,
    critic: CentralizedCritic,
    actor_optimizer: torch.optim.Optimizer,
    critic_optimizer: torch.optim.Optimizer,
    batch: PPOTrainingBatch,
    *,
    epochs: int = 4,
    minibatch_size: int = 64,
    clip_epsilon: float = 0.2,
    value_loss_coef: float = 0.5,
    entropy_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    shuffle: bool = True,
    generator: torch.Generator | None = None,
) -> PPOTrainingResult:
    """Run multi-epoch minibatch PPO training over an already-prepared batch.

    Does not interact with environments, normalize advantages implicitly, or roll
    back earlier completed optimizer steps if a later minibatch update fails.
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
    _validate_optimizer_for_model(actor_optimizer, actor, "actor_optimizer")
    _validate_optimizer_for_model(critic_optimizer, critic, "critic_optimizer")

    if not isinstance(batch, PPOTrainingBatch):
        raise TypeError(
            f"batch must be a PPOTrainingBatch, got {type(batch).__name__}"
        )

    num_epochs = _validate_positive_int(epochs, "epochs")
    mb_size = _validate_positive_int(minibatch_size, "minibatch_size")
    eps = _validate_clip_epsilon(clip_epsilon)
    c_v = _validate_non_negative_coef(value_loss_coef, "value_loss_coef")
    c_h = _validate_non_negative_coef(entropy_coef, "entropy_coef")
    grad_clip = _validate_positive_float(max_grad_norm, "max_grad_norm")
    if not isinstance(shuffle, bool):
        raise TypeError(f"shuffle must be a bool, got {type(shuffle).__name__}")
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError(
            f"generator must be a torch.Generator or None, got {type(generator).__name__}"
        )

    epoch_summaries: list[PPOEpochMetrics] = []
    total_updates = 0
    total_samples = 0
    overall_total_loss_w = 0.0
    overall_policy_loss_w = 0.0
    overall_value_loss_w = 0.0
    overall_entropy_w = 0.0
    overall_actor_grad_sum = 0.0
    overall_critic_grad_sum = 0.0

    for epoch_idx in range(num_epochs):
        ep_updates = 0
        ep_samples = 0
        ep_total_loss_w = 0.0
        ep_policy_loss_w = 0.0
        ep_value_loss_w = 0.0
        ep_entropy_w = 0.0
        ep_actor_grad_sum = 0.0
        ep_critic_grad_sum = 0.0

        for mb_idx, indices in enumerate(
            iter_minibatch_indices(
                batch.num_samples,
                mb_size,
                shuffle=shuffle,
                generator=generator,
            )
        ):
            weight = int(indices.numel())
            try:
                step_metrics = ppo_update_step(
                    actor=actor,
                    critic=critic,
                    actor_optimizer=actor_optimizer,
                    critic_optimizer=critic_optimizer,
                    observations=batch.observations[indices],
                    actions=batch.actions[indices],
                    old_log_probs=batch.old_log_probs[indices],
                    advantages=batch.advantages[indices],
                    returns=batch.returns[indices],
                    joint_states=batch.joint_states[indices],
                    clip_epsilon=eps,
                    value_loss_coef=c_v,
                    entropy_coef=c_h,
                    max_grad_norm=grad_clip,
                )
                for m_val in (
                    step_metrics.total_loss,
                    step_metrics.policy_loss,
                    step_metrics.value_loss,
                    step_metrics.entropy,
                    step_metrics.actor_grad_norm,
                    step_metrics.critic_grad_norm,
                ):
                    if not math.isfinite(m_val):
                        raise ValueError(f"non-finite update metric: {m_val}")
            except Exception as exc:
                raise RuntimeError(
                    f"PPO training failed at epoch {epoch_idx}, minibatch {mb_idx}: {exc}"
                ) from exc

            ep_updates += 1
            ep_samples += weight
            ep_total_loss_w += step_metrics.total_loss * weight
            ep_policy_loss_w += step_metrics.policy_loss * weight
            ep_value_loss_w += step_metrics.value_loss * weight
            ep_entropy_w += step_metrics.entropy * weight
            ep_actor_grad_sum += step_metrics.actor_grad_norm
            ep_critic_grad_sum += step_metrics.critic_grad_norm

        epoch_summaries.append(
            PPOEpochMetrics(
                epoch=epoch_idx,
                updates=ep_updates,
                samples=ep_samples,
                total_loss=ep_total_loss_w / ep_samples,
                policy_loss=ep_policy_loss_w / ep_samples,
                value_loss=ep_value_loss_w / ep_samples,
                entropy=ep_entropy_w / ep_samples,
                mean_actor_grad_norm=ep_actor_grad_sum / ep_updates,
                mean_critic_grad_norm=ep_critic_grad_sum / ep_updates,
            )
        )
        total_updates += ep_updates
        total_samples += ep_samples
        overall_total_loss_w += ep_total_loss_w
        overall_policy_loss_w += ep_policy_loss_w
        overall_value_loss_w += ep_value_loss_w
        overall_entropy_w += ep_entropy_w
        overall_actor_grad_sum += ep_actor_grad_sum
        overall_critic_grad_sum += ep_critic_grad_sum

    return PPOTrainingResult(
        epochs_completed=num_epochs,
        updates_completed=total_updates,
        samples_processed=total_samples,
        epoch_metrics=tuple(epoch_summaries),
        total_loss=overall_total_loss_w / total_samples,
        policy_loss=overall_policy_loss_w / total_samples,
        value_loss=overall_value_loss_w / total_samples,
        entropy=overall_entropy_w / total_samples,
        mean_actor_grad_norm=overall_actor_grad_sum / total_updates,
        mean_critic_grad_norm=overall_critic_grad_sum / total_updates,
    )

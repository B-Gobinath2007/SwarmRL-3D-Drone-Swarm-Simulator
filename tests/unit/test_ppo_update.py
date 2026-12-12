"""Unit tests for the single-minibatch PPO optimization step."""

import math

import numpy as np
import pytest
import torch

from swarmrl.env import CellEncoding
from swarmrl.learning import (
    CentralizedCritic,
    DecentralizedActor,
    PPOUpdateMetrics,
    build_joint_state,
    normalize_advantages,
    ppo_update_step,
)


def _make_minibatch(
    batch_size: int = 3,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    obs_np = np.full((5, 5), int(CellEncoding.EMPTY), dtype=np.int32)
    observations = torch.stack(
        [torch.from_numpy(obs_np.copy()) for _ in range(batch_size)],
        dim=0,
    )
    joint = build_joint_state({"drone_0": obs_np}, ["drone_0"])
    joint_states = torch.stack([joint.clone() for _ in range(batch_size)], dim=0)
    actions = torch.tensor([i % 5 for i in range(batch_size)], dtype=torch.int64)
    old_log_probs = torch.full((batch_size,), -1.6, dtype=torch.float32)
    advantages = normalize_advantages(
        torch.tensor([float(i + 1) for i in range(batch_size)], dtype=torch.float32)
    )
    returns = torch.full((batch_size, 1), 1.5, dtype=torch.float32)
    return observations, actions, old_log_probs, advantages, returns, joint_states


def test_ppo_update_step_updates_parameters_and_preserves_inputs_and_modes() -> None:
    """Single-minibatch update modifies actor/critic weights without mutating inputs."""
    torch.manual_seed(42)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-2)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-2)

    actor.eval()
    critic.eval()

    obs, acts, old_lp, adv, rets, joints = _make_minibatch(4)
    obs_before = obs.clone()
    acts_before = acts.clone()
    old_lp_before = old_lp.clone()
    adv_before = adv.clone()
    rets_before = rets.clone()
    joints_before = joints.clone()

    actor_params_before = [p.detach().clone() for p in actor.parameters()]
    critic_params_before = [p.detach().clone() for p in critic.parameters()]

    metrics = ppo_update_step(
        actor=actor,
        critic=critic,
        actor_optimizer=actor_opt,
        critic_optimizer=critic_opt,
        observations=obs,
        actions=acts,
        old_log_probs=old_lp,
        advantages=adv,
        returns=rets,
        joint_states=joints,
        max_grad_norm=0.5,
    )

    assert isinstance(metrics, PPOUpdateMetrics)
    for val in (
        metrics.total_loss,
        metrics.policy_loss,
        metrics.value_loss,
        metrics.entropy,
        metrics.actor_grad_norm,
        metrics.critic_grad_norm,
    ):
        assert isinstance(val, float)
        assert math.isfinite(val)

    assert actor.training is False
    assert critic.training is False
    assert torch.equal(obs, obs_before)
    assert torch.equal(acts, acts_before)
    assert torch.equal(old_lp, old_lp_before)
    assert torch.equal(adv, adv_before)
    assert torch.equal(rets, rets_before)
    assert torch.equal(joints, joints_before)

    assert any(
        not torch.equal(p.detach(), prev)
        for p, prev in zip(actor.parameters(), actor_params_before, strict=True)
    )
    assert any(
        not torch.equal(p.detach(), prev)
        for p, prev in zip(critic.parameters(), critic_params_before, strict=True)
    )


def test_ppo_update_step_uses_old_log_probs_and_clips_gradients() -> None:
    """Changing old_log_probs changes policy_loss, and clipped grad norms respect limit."""
    torch.manual_seed(7)
    actor_a = DecentralizedActor(hidden_dim=16)
    critic_a = CentralizedCritic(hidden_dim=16)
    actor_b = DecentralizedActor(hidden_dim=16)
    critic_b = CentralizedCritic(hidden_dim=16)
    actor_b.load_state_dict(actor_a.state_dict())
    critic_b.load_state_dict(critic_a.state_dict())

    obs, acts, old_lp, adv, rets, joints = _make_minibatch(3)
    m_a = ppo_update_step(
        actor_a,
        critic_a,
        torch.optim.SGD(actor_a.parameters(), lr=0.01),
        torch.optim.SGD(critic_a.parameters(), lr=0.01),
        obs,
        acts,
        old_lp,
        adv,
        rets,
        joints,
        max_grad_norm=0.25,
    )
    m_b = ppo_update_step(
        actor_b,
        critic_b,
        torch.optim.SGD(actor_b.parameters(), lr=0.01),
        torch.optim.SGD(critic_b.parameters(), lr=0.01),
        obs,
        acts,
        old_lp - 0.5,
        adv,
        rets,
        joints,
        max_grad_norm=0.25,
    )
    assert m_a.policy_loss != pytest.approx(m_b.policy_loss)

    # Verify clipped norm of stored .grad tensors is <= max_grad_norm
    actor_post_norm = float(
        torch.linalg.vector_norm(
            torch.cat([p.grad.reshape(-1) for p in actor_a.parameters() if p.grad is not None])
        ).item()
    )
    assert actor_post_norm <= 0.25 + 1e-5


def test_ppo_update_step_rejects_invalid_inputs_without_modifying_weights() -> None:
    """Invalid shapes, actions, optimizers, and NaNs fail cleanly with unchanged weights."""
    torch.manual_seed(11)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-2)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-2)
    obs, acts, old_lp, adv, rets, joints = _make_minibatch(2)

    actor_before = [p.detach().clone() for p in actor.parameters()]
    critic_before = [p.detach().clone() for p in critic.parameters()]

    with pytest.raises(ValueError, match="actions"):
        ppo_update_step(
            actor,
            critic,
            actor_opt,
            critic_opt,
            obs,
            torch.tensor([0, 9], dtype=torch.int64),
            old_lp,
            adv,
            rets,
            joints,
        )

    with pytest.raises(ValueError, match="batch size mismatch"):
        ppo_update_step(
            actor,
            critic,
            actor_opt,
            critic_opt,
            obs,
            acts,
            old_lp,
            adv,
            rets,
            joints[:1],
        )

    with pytest.raises(ValueError, match="finite"):
        bad_adv = adv.clone()
        bad_adv[0] = float("nan")
        ppo_update_step(
            actor, critic, actor_opt, critic_opt, obs, acts, old_lp, bad_adv, rets, joints
        )

    with pytest.raises(ValueError, match="max_grad_norm"):
        ppo_update_step(
            actor,
            critic,
            actor_opt,
            critic_opt,
            obs,
            acts,
            old_lp,
            adv,
            rets,
            joints,
            max_grad_norm=0.0,
        )

    with pytest.raises(ValueError, match="does not manage"):
        wrong_opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(2))], lr=1e-2)
        ppo_update_step(
            actor, critic, wrong_opt, critic_opt, obs, acts, old_lp, adv, rets, joints
        )

    for p, prev in zip(actor.parameters(), actor_before, strict=True):
        assert torch.equal(p.detach(), prev)
        assert p.grad is None
    for p, prev in zip(critic.parameters(), critic_before, strict=True):
        assert torch.equal(p.detach(), prev)
        assert p.grad is None


@pytest.mark.parametrize("bad_target", ["actor", "critic"])
def test_ppo_update_step_atomic_on_non_finite_gradients(bad_target: str) -> None:
    """Non-finite actor or critic gradients prevent BOTH optimizers from stepping."""
    torch.manual_seed(21)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-2)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-2)
    obs, acts, old_lp, adv, rets, joints = _make_minibatch(2)

    actor_before = [p.detach().clone() for p in actor.parameters()]
    critic_before = [p.detach().clone() for p in critic.parameters()]

    target_param = (
        next(actor.parameters()) if bad_target == "actor" else next(critic.parameters())
    )
    hook = target_param.register_hook(
        lambda grad: torch.full_like(grad, float("nan"))
    )
    try:
        with pytest.raises(ValueError, match="non-finite gradient"):
            ppo_update_step(
                actor, critic, actor_opt, critic_opt, obs, acts, old_lp, adv, rets, joints
            )
    finally:
        hook.remove()

    for p, prev in zip(actor.parameters(), actor_before, strict=True):
        assert torch.equal(p.detach(), prev)
        assert p.grad is None
    for p, prev in zip(critic.parameters(), critic_before, strict=True):
        assert torch.equal(p.detach(), prev)
        assert p.grad is None

"""Unit tests for PPO clipped policy objective, value loss, and entropy."""

import math

import numpy as np
import pytest
import torch

from swarmrl.env import CellEncoding
from swarmrl.learning import (
    CentralizedCritic,
    DecentralizedActor,
    PPOLossBreakdown,
    RolloutStep,
    build_joint_state,
    compute_gae,
    compute_policy_entropy,
    compute_ppo_losses,
    compute_ppo_policy_loss,
    compute_value_loss,
)


def test_ppo_policy_loss_ratio_one_and_clipping_bounds() -> None:
    """Verify ratio=1.0, upper/lower clipping for positive & negative advantages, and sign."""
    eps = 0.2

    # 1. Ratio == 1.0 when log_probs == old_log_probs -> loss == -mean(advantages)
    lp = torch.tensor([-1.0, -0.5], dtype=torch.float32)
    adv = torch.tensor([2.0, -4.0], dtype=torch.float32)
    loss_eq = compute_ppo_policy_loss(lp, lp.clone(), adv, clip_epsilon=eps)
    # mean([2.0, -4.0]) = -1.0 -> -(-1.0) = +1.0
    assert float(loss_eq.item()) == pytest.approx(1.0)

    # 2. Positive advantage with ratio > 1 + eps (e.g. ratio = 2.0 > 1.2):
    #    unclipped = 2.0 * 3.0 = 6.0, clipped = 1.2 * 3.0 = 3.6 -> min = 3.6 -> loss = -3.6
    old_lp = torch.tensor([0.0], dtype=torch.float32)
    cur_lp_high = torch.tensor([math.log(2.0)], dtype=torch.float32)
    adv_pos = torch.tensor([3.0], dtype=torch.float32)
    loss_pos_high = compute_ppo_policy_loss(cur_lp_high, old_lp, adv_pos, clip_epsilon=eps)
    assert float(loss_pos_high.item()) == pytest.approx(-3.6, rel=1e-5)

    # 3. Negative advantage with ratio > 1 + eps (ratio = 2.0 > 1.2):
    #    unclipped = 2.0 * -3.0 = -6.0, clipped = 1.2 * -3.0 = -3.6 -> min = -6.0 -> loss = +6.0
    adv_neg = torch.tensor([-3.0], dtype=torch.float32)
    loss_neg_high = compute_ppo_policy_loss(cur_lp_high, old_lp, adv_neg, clip_epsilon=eps)
    assert float(loss_neg_high.item()) == pytest.approx(6.0, rel=1e-5)

    # 4. Ratio below lower bound (ratio = 0.5 < 0.8):
    #    Positive adv (+3.0): min(1.5, 2.4) = 1.5 -> loss = -1.5
    #    Negative adv (-3.0): min(-1.5, -2.4) = -2.4 -> loss = +2.4
    cur_lp_low = torch.tensor([math.log(0.5)], dtype=torch.float32)
    assert float(
        compute_ppo_policy_loss(cur_lp_low, old_lp, adv_pos, clip_epsilon=eps).item()
    ) == pytest.approx(-1.5, rel=1e-5)
    assert float(
        compute_ppo_policy_loss(cur_lp_low, old_lp, adv_neg, clip_epsilon=eps).item()
    ) == pytest.approx(2.4, rel=1e-5)


def test_value_loss_hand_calculated_and_no_broadcasting() -> None:
    """compute_value_loss computes exact MSE and rejects mismatched shapes."""
    preds = torch.tensor([1.0, 3.0], dtype=torch.float32)
    targets = torch.tensor([2.0, 1.0], dtype=torch.float32)
    # ((1-2)^2 + (3-1)^2) / 2 = (1 + 4) / 2 = 2.5
    assert float(compute_value_loss(preds, targets).item()) == pytest.approx(2.5)

    preds_2d = preds.unsqueeze(1)
    targets_2d = targets.unsqueeze(1)
    assert float(compute_value_loss(preds_2d, targets_2d).item()) == pytest.approx(2.5)

    # Must reject silent broadcasting between (2, 1) and (2,)
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_value_loss(preds_2d, targets)


def test_policy_entropy_uniform_and_concentrated() -> None:
    """Entropy equals ln(5) for uniform logits and ~0 for concentrated logits."""
    uniform_logits = torch.zeros((2, 5), dtype=torch.float32)
    ent_uniform = compute_policy_entropy(uniform_logits)
    assert float(ent_uniform.item()) == pytest.approx(math.log(5.0), rel=1e-5)

    concentrated_logits = torch.tensor([[-50.0, 50.0, -50.0, -50.0, -50.0]], dtype=torch.float32)
    ent_conc = compute_policy_entropy(concentrated_logits)
    assert float(ent_conc.item()) == pytest.approx(0.0, abs=1e-6)


def test_ppo_gradients_propagate_and_inputs_not_mutated() -> None:
    """Gradients flow through log_probs/logits/values without mutating input tensors."""
    torch.manual_seed(42)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)

    obs_np = np.full((5, 5), int(CellEncoding.EMPTY), dtype=np.int32)
    obs_t = torch.from_numpy(obs_np).unsqueeze(0)
    joint = build_joint_state({"drone_0": obs_np}, ["drone_0"]).unsqueeze(0)

    logits = actor(obs_t)
    pred_vals = critic(joint)
    actions = torch.tensor([1], dtype=torch.int64)
    old_lp = torch.tensor([-1.5], dtype=torch.float32)
    adv = torch.tensor([1.2], dtype=torch.float32)
    ret = torch.tensor([[2.0]], dtype=torch.float32)

    old_lp_before = old_lp.clone()
    adv_before = adv.clone()
    ret_before = ret.clone()

    breakdown = compute_ppo_losses(
        logits=logits,
        actions=actions,
        old_log_probs=old_lp,
        advantages=adv,
        predicted_values=pred_vals,
        returns=ret,
        clip_epsilon=0.2,
        value_loss_coef=0.5,
        entropy_coef=0.01,
    )
    assert isinstance(breakdown, PPOLossBreakdown)
    expected_total = (
        breakdown.policy_loss
        + 0.5 * breakdown.value_loss
        - 0.01 * breakdown.entropy
    )
    assert float(breakdown.total_loss.item()) == pytest.approx(float(expected_total.item()))

    breakdown.total_loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in actor.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in critic.parameters())
    assert torch.equal(old_lp, old_lp_before)
    assert torch.equal(adv, adv_before)
    assert torch.equal(ret, ret_before)


def test_ppo_rejects_invalid_hyperparams_shapes_and_non_finite() -> None:
    """All PPO loss functions reject bad epsilon, coefficients, shapes, and NaN/Inf."""
    lp = torch.tensor([-1.0, -0.5], dtype=torch.float32)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)

    for bad_eps in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="clip_epsilon"):
            compute_ppo_policy_loss(lp, lp, adv, clip_epsilon=bad_eps)

    with pytest.raises(TypeError):
        compute_ppo_policy_loss(lp, lp, adv, clip_epsilon=True)

    with pytest.raises(ValueError, match="non-empty"):
        compute_ppo_policy_loss(torch.empty(0), torch.empty(0), torch.empty(0))

    bad_nan = torch.tensor([float("nan"), 0.0], dtype=torch.float32)
    with pytest.raises(ValueError, match="finite"):
        compute_ppo_policy_loss(bad_nan, lp, adv)

    with pytest.raises(ValueError, match="shape mismatch"):
        compute_ppo_policy_loss(lp, torch.tensor([-1.0]), adv)

    logits = torch.zeros((2, 5), dtype=torch.float32)
    actions = torch.tensor([0, 1], dtype=torch.int64)
    vals = torch.tensor([[0.5], [0.5]], dtype=torch.float32)
    with pytest.raises(ValueError, match="value_loss_coef"):
        compute_ppo_losses(logits, actions, lp, adv, vals, vals, value_loss_coef=-0.1)
    with pytest.raises(ValueError, match="entropy_coef"):
        compute_ppo_losses(logits, actions, lp, adv, vals, vals, entropy_coef=-0.01)


def test_ppo_integrates_with_rollout_step_and_gae() -> None:
    """PPO losses consume RolloutStep old log_probs and compute_gae() outputs."""
    obs = {
        "drone_0": np.full((5, 5), int(CellEncoding.EMPTY), dtype=np.int32),
        "drone_1": np.full((5, 5), int(CellEncoding.SELF), dtype=np.int32),
    }
    order = ("drone_0", "drone_1")
    joint = build_joint_state(obs, order)
    step = RolloutStep(
        agent_order=order,
        observations=obs,
        actions={"drone_0": 1, "drone_1": 2},
        rewards={"drone_0": 1.0, "drone_1": -100.0},
        terminations={"drone_0": False, "drone_1": True},
        truncations={"drone_0": False, "drone_1": False},
        joint_state=joint,
        log_probs={"drone_0": -1.6, "drone_1": -1.6},
        value_estimate=0.5,
    )
    gae = compute_gae([step], gamma=0.99, gae_lambda=0.95, next_value=0.0)

    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    obs_batch = torch.stack([torch.from_numpy(obs[a]) for a in order], dim=0)
    logits = actor(obs_batch)
    actions_t = torch.tensor([step.actions[a] for a in order], dtype=torch.int64)
    old_lp_t = torch.tensor([step.log_probs[a] for a in order], dtype=torch.float32)  # type: ignore[index]
    adv_t = torch.tensor([gae.advantages[0][a] for a in order], dtype=torch.float32)
    ret_t = torch.tensor([[gae.returns[0][a]] for a in order], dtype=torch.float32)
    pred_vals = critic(joint.unsqueeze(0)).expand(2, 1)

    breakdown = compute_ppo_losses(logits, actions_t, old_lp_t, adv_t, pred_vals, ret_t)
    assert torch.isfinite(breakdown.total_loss)

"""Unit tests for multi-epoch PPO training over prepared rollout batches."""

import math

import numpy as np
import pytest
import torch

import swarmrl.learning.trainer as trainer_mod
from swarmrl.env import CellEncoding
from swarmrl.learning import (
    CentralizedCritic,
    DecentralizedActor,
    PPOTrainingBatch,
    PPOTrainingResult,
    PPOUpdateMetrics,
    build_joint_state,
    normalize_advantages,
    train_ppo_epochs,
)


def _make_batch(num_samples: int = 5) -> PPOTrainingBatch:
    obs_list = []
    joint_list = []
    for i in range(num_samples):
        obs = np.full((5, 5), i % 6, dtype=np.int32)
        obs_list.append(torch.from_numpy(obs))
        joint_list.append(build_joint_state({"drone_0": obs}, ["drone_0"]))
    return PPOTrainingBatch(
        observations=torch.stack(obs_list, dim=0),
        actions=torch.tensor([i % 5 for i in range(num_samples)], dtype=torch.int64),
        old_log_probs=torch.full((num_samples,), -1.6, dtype=torch.float32),
        advantages=normalize_advantages(
            torch.tensor([float(i + 1) for i in range(num_samples)], dtype=torch.float32)
        ),
        returns=torch.full((num_samples, 1), 1.0, dtype=torch.float32),
        joint_states=torch.stack(joint_list, dim=0),
    )


def test_train_ppo_epochs_updates_weights_preserves_modes_and_reproduces() -> None:
    """Multi-epoch training updates weights, preserves modes, and is reproducible."""
    batch = _make_batch(5)
    obs_before = batch.observations.clone()
    adv_before = batch.advantages.clone()

    torch.manual_seed(42)
    actor_a = DecentralizedActor(hidden_dim=16)
    critic_a = CentralizedCritic(hidden_dim=16)
    actor_b = DecentralizedActor(hidden_dim=16)
    critic_b = CentralizedCritic(hidden_dim=16)
    actor_b.load_state_dict(actor_a.state_dict())
    critic_b.load_state_dict(critic_a.state_dict())

    actor_a.eval()
    critic_a.eval()
    actor_b.eval()
    critic_b.eval()

    actor_before = [p.detach().clone() for p in actor_a.parameters()]
    critic_before = [p.detach().clone() for p in critic_a.parameters()]

    res_a = train_ppo_epochs(
        actor=actor_a,
        critic=critic_a,
        actor_optimizer=torch.optim.Adam(actor_a.parameters(), lr=1e-2),
        critic_optimizer=torch.optim.Adam(critic_a.parameters(), lr=1e-2),
        batch=batch,
        epochs=3,
        minibatch_size=2,
        shuffle=True,
        generator=torch.Generator(device="cpu").manual_seed(99),
    )
    res_b = train_ppo_epochs(
        actor=actor_b,
        critic=critic_b,
        actor_optimizer=torch.optim.Adam(actor_b.parameters(), lr=1e-2),
        critic_optimizer=torch.optim.Adam(critic_b.parameters(), lr=1e-2),
        batch=batch,
        epochs=3,
        minibatch_size=2,
        shuffle=True,
        generator=torch.Generator(device="cpu").manual_seed(99),
    )

    assert isinstance(res_a, PPOTrainingResult)
    assert res_a.epochs_completed == 3
    assert res_a.updates_completed == 9  # ceil(5/2) * 3 = 3 * 3
    assert res_a.samples_processed == 15
    assert len(res_a.epoch_metrics) == 3
    assert all(m.samples == 5 and m.updates == 3 for m in res_a.epoch_metrics)
    assert res_a == res_b

    assert actor_a.training is False
    assert critic_a.training is False
    assert torch.equal(batch.observations, obs_before)
    assert torch.equal(batch.advantages, adv_before)

    assert any(
        not torch.equal(p.detach(), prev)
        for p, prev in zip(actor_a.parameters(), actor_before, strict=True)
    )
    assert any(
        not torch.equal(p.detach(), prev)
        for p, prev in zip(critic_a.parameters(), critic_before, strict=True)
    )
    for pa, pb in zip(actor_a.parameters(), actor_b.parameters(), strict=True):
        assert torch.equal(pa.detach(), pb.detach())


def test_train_ppo_epochs_sample_weighted_aggregation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Losses and entropy are sample-weighted across full and incomplete minibatches."""
    batch = _make_batch(5)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    seen_sizes: list[int] = []

    fake_losses = [1.0, 2.0, 10.0]

    def fake_update_step(**kwargs: object) -> PPOUpdateMetrics:
        obs = kwargs["observations"]
        assert isinstance(obs, torch.Tensor)
        idx = len(seen_sizes)
        seen_sizes.append(int(obs.shape[0]))
        val = fake_losses[idx]
        return PPOUpdateMetrics(
            total_loss=val,
            policy_loss=val,
            value_loss=val,
            entropy=val,
            actor_grad_norm=0.2,
            critic_grad_norm=0.4,
        )

    monkeypatch.setattr(trainer_mod, "ppo_update_step", fake_update_step)

    res = train_ppo_epochs(
        actor=actor,
        critic=critic,
        actor_optimizer=torch.optim.SGD(actor.parameters(), lr=0.01),
        critic_optimizer=torch.optim.SGD(critic.parameters(), lr=0.01),
        batch=batch,
        epochs=1,
        minibatch_size=2,
        shuffle=False,
    )
    assert seen_sizes == [2, 2, 1]
    # Sample-weighted mean: (2*1.0 + 2*2.0 + 1*10.0) / 5 = 16.0 / 5 = 3.2
    assert res.total_loss == pytest.approx(3.2)
    assert res.epoch_metrics[0].total_loss == pytest.approx(3.2)
    assert res.mean_actor_grad_norm == pytest.approx(0.2)
    assert res.mean_critic_grad_norm == pytest.approx(0.4)


def test_train_ppo_epochs_rejects_invalid_batch_and_hyperparams() -> None:
    """Invalid batch shapes/values and training hyperparameters fail before any step."""
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    a_opt = torch.optim.SGD(actor.parameters(), lr=0.01)
    c_opt = torch.optim.SGD(critic.parameters(), lr=0.01)
    batch = _make_batch(3)

    for bad_epochs in (0, -1, True):
        with pytest.raises((TypeError, ValueError)):
            train_ppo_epochs(actor, critic, a_opt, c_opt, batch, epochs=bad_epochs)

    for bad_mb in (0, -2, True):
        with pytest.raises((TypeError, ValueError)):
            train_ppo_epochs(actor, critic, a_opt, c_opt, batch, minibatch_size=bad_mb)

    with pytest.raises(ValueError, match="actions values"):
        PPOTrainingBatch(
            observations=batch.observations,
            actions=torch.tensor([0, 1, 9], dtype=torch.int64),
            old_log_probs=batch.old_log_probs,
            advantages=batch.advantages,
            returns=batch.returns,
            joint_states=batch.joint_states,
        )

    with pytest.raises(ValueError, match="N >= 1"):
        PPOTrainingBatch(
            observations=torch.empty((0, 5, 5), dtype=torch.int32),
            actions=torch.empty((0,), dtype=torch.int64),
            old_log_probs=torch.empty((0,), dtype=torch.float32),
            advantages=torch.empty((0,), dtype=torch.float32),
            returns=torch.empty((0, 1), dtype=torch.float32),
            joint_states=torch.empty((0, 7550), dtype=torch.float32),
        )

    bad_adv = batch.advantages.clone()
    bad_adv[1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        PPOTrainingBatch(
            observations=batch.observations,
            actions=batch.actions,
            old_log_probs=batch.old_log_probs,
            advantages=bad_adv,
            returns=batch.returns,
            joint_states=batch.joint_states,
        )


def test_train_ppo_epochs_failure_identifies_epoch_and_minibatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later minibatch failure reports epoch/minibatch and leaves earlier updates applied."""
    torch.manual_seed(5)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    a_opt = torch.optim.SGD(actor.parameters(), lr=0.1)
    c_opt = torch.optim.SGD(critic.parameters(), lr=0.1)
    batch = _make_batch(4)
    actor_initial = [p.detach().clone() for p in actor.parameters()]

    real_update = trainer_mod.ppo_update_step
    call_count = 0

    def fail_on_fourth(**kwargs: object) -> PPOUpdateMetrics:
        nonlocal call_count
        call_count += 1
        if call_count == 4:  # epoch 1, minibatch 1 (2 minibatches per epoch)
            return PPOUpdateMetrics(
                total_loss=float("nan"),
                policy_loss=0.0,
                value_loss=0.0,
                entropy=0.0,
                actor_grad_norm=0.0,
                critic_grad_norm=0.0,
            )
        return real_update(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(trainer_mod, "ppo_update_step", fail_on_fourth)

    with pytest.raises(RuntimeError, match="epoch 1, minibatch 1"):
        train_ppo_epochs(
            actor,
            critic,
            a_opt,
            c_opt,
            batch,
            epochs=2,
            minibatch_size=2,
            shuffle=False,
        )

    # Earlier completed updates (epoch 0 + epoch 1 mb 0) remain applied (not rolled back).
    assert any(
        not torch.equal(p.detach(), prev)
        for p, prev in zip(actor.parameters(), actor_initial, strict=True)
    )
    assert math.isfinite(float(next(actor.parameters()).detach()[0, 0].item()))
    assert CellEncoding.EMPTY == 1

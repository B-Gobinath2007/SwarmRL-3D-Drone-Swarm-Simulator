"""Unit tests for Day 32 rollout-to-PPO batch preparation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.learning import (
    JOINT_STATE_DIM,
    CentralizedCritic,
    DecentralizedActor,
    PPOTrainingBatch,
    RolloutBuffer,
    RolloutStep,
    collect_rollout,
    compute_gae,
    prepare_ppo_batch,
    train_ppo_epochs,
)


def _make_obs(fill: int) -> np.ndarray:
    return np.full((5, 5), fill, dtype=np.int32)


def _make_joint_state(fill: float) -> torch.Tensor:
    return torch.full((JOINT_STATE_DIM,), fill, dtype=torch.float32)


def _make_step(
    *,
    agents: tuple[str, ...],
    obs_values: dict[str, int],
    actions: dict[str, int],
    rewards: dict[str, float],
    terminations: dict[str, bool],
    truncations: dict[str, bool],
    joint_state_fill: float,
    log_probs: dict[str, float] | None,
    value_estimate: float | None,
    terminal_next_value: float | None = None,
) -> RolloutStep:
    return RolloutStep(
        agent_order=agents,
        observations={a: _make_obs(obs_values[a]) for a in agents},
        actions=dict(actions),
        rewards=dict(rewards),
        terminations=dict(terminations),
        truncations=dict(truncations),
        joint_state=_make_joint_state(joint_state_fill),
        log_probs=dict(log_probs) if log_probs is not None else None,
        value_estimate=value_estimate,
        terminal_next_value=terminal_next_value,
    )


def test_prepare_ppo_batch_shapes_dtypes_and_chronological_alignment() -> None:
    buffer = RolloutBuffer(capacity=4)
    step0 = _make_step(
        agents=("drone_b", "drone_a"),
        obs_values={"drone_b": 1, "drone_a": 2},
        actions={"drone_b": 0, "drone_a": 3},
        rewards={"drone_b": 1.0, "drone_a": -0.5},
        terminations={"drone_b": False, "drone_a": False},
        truncations={"drone_b": False, "drone_a": False},
        joint_state_fill=0.25,
        log_probs={"drone_b": -1.2, "drone_a": -0.7},
        value_estimate=0.5,
    )
    step1 = _make_step(
        agents=("drone_a", "drone_b"),
        obs_values={"drone_a": 4, "drone_b": 5},
        actions={"drone_a": 2, "drone_b": 4},
        rewards={"drone_a": 2.0, "drone_b": 0.25},
        terminations={"drone_a": True, "drone_b": True},
        truncations={"drone_a": False, "drone_b": False},
        joint_state_fill=0.75,
        log_probs={"drone_a": -0.3, "drone_b": -1.5},
        value_estimate=1.25,
    )
    buffer.append(step0)
    buffer.append(step1)
    records = buffer.get_records()

    expected_gae = compute_gae(records, gamma=0.9, gae_lambda=0.8)
    batch = prepare_ppo_batch(records, gamma=0.9, gae_lambda=0.8)

    assert isinstance(batch, PPOTrainingBatch)
    assert batch.observations.shape == (4, 5, 5)
    assert batch.observations.dtype == torch.int32
    assert batch.actions.shape == (4,)
    assert batch.actions.dtype == torch.int64
    assert batch.old_log_probs.shape == (4,)
    assert batch.old_log_probs.dtype == torch.float32
    assert batch.advantages.shape == (4,)
    assert batch.advantages.dtype == torch.float32
    assert batch.returns.shape == (4, 1)
    assert batch.returns.dtype == torch.float32
    assert batch.joint_states.shape == (4, JOINT_STATE_DIM)
    assert batch.joint_states.dtype == torch.float32

    # Chronological (t, agent_order): (0, drone_b), (0, drone_a), (1, drone_a), (1, drone_b)
    assert torch.equal(batch.observations[0], torch.full((5, 5), 1, dtype=torch.int32))
    assert torch.equal(batch.observations[1], torch.full((5, 5), 2, dtype=torch.int32))
    assert torch.equal(batch.observations[2], torch.full((5, 5), 4, dtype=torch.int32))
    assert torch.equal(batch.observations[3], torch.full((5, 5), 5, dtype=torch.int32))

    assert batch.actions.tolist() == [0, 3, 2, 4]
    assert torch.allclose(
        batch.old_log_probs,
        torch.tensor([-1.2, -0.7, -0.3, -1.5], dtype=torch.float32),
    )

    expected_adv = torch.tensor(
        [
            expected_gae.advantages[0]["drone_b"],
            expected_gae.advantages[0]["drone_a"],
            expected_gae.advantages[1]["drone_a"],
            expected_gae.advantages[1]["drone_b"],
        ],
        dtype=torch.float32,
    )
    expected_ret = torch.tensor(
        [
            [expected_gae.returns[0]["drone_b"]],
            [expected_gae.returns[0]["drone_a"]],
            [expected_gae.returns[1]["drone_a"]],
            [expected_gae.returns[1]["drone_b"]],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(batch.advantages, expected_adv)
    assert torch.allclose(batch.returns, expected_ret)

    assert torch.allclose(batch.joint_states[0], _make_joint_state(0.25))
    assert torch.allclose(batch.joint_states[1], _make_joint_state(0.25))
    assert torch.allclose(batch.joint_states[2], _make_joint_state(0.75))
    assert torch.allclose(batch.joint_states[3], _make_joint_state(0.75))


def test_prepare_ppo_batch_variable_active_agents_and_no_implicit_normalization() -> None:
    step0 = _make_step(
        agents=("d0", "d1"),
        obs_values={"d0": 0, "d1": 1},
        actions={"d0": 1, "d1": 2},
        rewards={"d0": 5.0, "d1": 10.0},
        terminations={"d0": False, "d1": False},
        truncations={"d0": False, "d1": False},
        joint_state_fill=0.1,
        log_probs={"d0": -0.5, "d1": -0.6},
        value_estimate=1.0,
    )
    step1 = _make_step(
        agents=(),
        obs_values={},
        actions={},
        rewards={},
        terminations={},
        truncations={},
        joint_state_fill=0.2,
        log_probs=None,
        value_estimate=2.0,
    )
    step2 = _make_step(
        agents=("d1",),
        obs_values={"d1": 3},
        actions={"d1": 4},
        rewards={"d1": 8.0},
        terminations={"d1": True},
        truncations={"d1": False},
        joint_state_fill=0.3,
        log_probs={"d1": -0.8},
        value_estimate=3.0,
    )

    batch = prepare_ppo_batch([step0, step1, step2], gamma=0.99, gae_lambda=0.95)
    assert batch.observations.shape[0] == 3
    assert batch.actions.tolist() == [1, 2, 4]
    # Unnormalized: mean != 0, std != 1
    assert abs(float(batch.advantages.mean().item())) > 1.0


def test_prepare_ppo_batch_truncation_mid_rollout_does_not_leak_next_episode() -> None:
    # Step 0 is truncated and must bootstrap from terminal_next_value=4.0,
    # NOT from step 1's reset-state value_estimate=100.0.
    step0 = _make_step(
        agents=("d0",),
        obs_values={"d0": 1},
        actions={"d0": 0},
        rewards={"d0": 2.0},
        terminations={"d0": False},
        truncations={"d0": True},
        joint_state_fill=0.5,
        log_probs={"d0": -0.4},
        value_estimate=1.0,
        terminal_next_value=4.0,
    )
    step1 = _make_step(
        agents=("d0",),
        obs_values={"d0": 2},
        actions={"d0": 1},
        rewards={"d0": 3.0},
        terminations={"d0": False},
        truncations={"d0": False},
        joint_state_fill=0.6,
        log_probs={"d0": -0.9},
        value_estimate=100.0,
    )

    batch = prepare_ppo_batch(
        [step0, step1],
        next_value=10.0,
        gamma=0.5,
        gae_lambda=0.5,
    )
    # step0: delta = 2.0 + 0.5 * 4.0 - 1.0 = 3.0, advantage = 3.0, return = 4.0
    # step1: delta = 3.0 + 0.5 * 10.0 - 100.0 = -92.0, advantage = -92.0, return = 8.0
    assert torch.allclose(batch.advantages, torch.tensor([3.0, -92.0], dtype=torch.float32))
    assert torch.allclose(batch.returns, torch.tensor([[4.0], [8.0]], dtype=torch.float32))


def test_prepare_ppo_batch_validation_errors() -> None:
    valid_step = _make_step(
        agents=("d0",),
        obs_values={"d0": 1},
        actions={"d0": 0},
        rewards={"d0": 1.0},
        terminations={"d0": True},
        truncations={"d0": False},
        joint_state_fill=0.1,
        log_probs={"d0": -0.5},
        value_estimate=0.2,
    )

    with pytest.raises(TypeError, match="sequence"):
        prepare_ppo_batch("not-a-sequence")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="empty"):
        prepare_ppo_batch([])

    missing_lp_step = _make_step(
        agents=("d0",),
        obs_values={"d0": 1},
        actions={"d0": 0},
        rewards={"d0": 1.0},
        terminations={"d0": True},
        truncations={"d0": False},
        joint_state_fill=0.1,
        log_probs=None,
        value_estimate=0.2,
    )
    with pytest.raises(ValueError, match=r"record\[0\]\.log_probs"):
        prepare_ppo_batch([missing_lp_step])

    with pytest.raises(ValueError, match="finite"):
        _make_step(
            agents=("d0",),
            obs_values={"d0": 1},
            actions={"d0": 0},
            rewards={"d0": 1.0},
            terminations={"d0": True},
            truncations={"d0": False},
            joint_state_fill=0.1,
            log_probs={"d0": float("nan")},
            value_estimate=0.2,
        )

    empty_agents_step = _make_step(
        agents=(),
        obs_values={},
        actions={},
        rewards={},
        terminations={},
        truncations={},
        joint_state_fill=0.1,
        log_probs=None,
        value_estimate=0.2,
    )
    with pytest.raises(ValueError, match="no active agent samples"):
        prepare_ppo_batch([empty_agents_step])

    unterminated_step = _make_step(
        agents=("d0",),
        obs_values={"d0": 1},
        actions={"d0": 0},
        rewards={"d0": 1.0},
        terminations={"d0": False},
        truncations={"d0": False},
        joint_state_fill=0.1,
        log_probs={"d0": -0.5},
        value_estimate=0.2,
    )
    with pytest.raises(ValueError, match="next_value"):
        prepare_ppo_batch([unterminated_step])

    # Confirm valid_step works cleanly as sanity baseline
    assert prepare_ppo_batch([valid_step]).observations.shape == (1, 5, 5)


def test_prepare_ppo_batch_does_not_mutate_input_records() -> None:
    step = _make_step(
        agents=("d0",),
        obs_values={"d0": 2},
        actions={"d0": 1},
        rewards={"d0": 1.5},
        terminations={"d0": True},
        truncations={"d0": False},
        joint_state_fill=0.4,
        log_probs={"d0": -0.6},
        value_estimate=0.5,
    )
    obs_before = step.observations["d0"].copy()
    js_before = step.joint_state.clone()

    batch = prepare_ppo_batch([step])
    batch.observations.zero_()
    batch.joint_states.zero_()

    assert np.array_equal(step.observations["d0"], obs_before)
    assert torch.equal(step.joint_state, js_before)


def test_prepare_ppo_batch_integrates_with_collect_rollout_and_train_ppo_epochs() -> None:
    torch.manual_seed(7)
    config = SimulationConfig(grid=GridConfig(width=8, height=8), num_drones=3, max_steps=6)
    env = SwarmDisasterEnv(config)
    actor = DecentralizedActor()
    critic = CentralizedCritic()
    buffer = RolloutBuffer(capacity=8)

    action_gen = torch.Generator().manual_seed(11)
    summary = collect_rollout(
        env,
        actor,
        critic,
        buffer,
        num_steps=8,
        seed=5,
        action_generator=action_gen,
    )

    batch = prepare_ppo_batch(
        buffer.get_records(),
        next_value=summary.final_bootstrap_value,
    )

    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    train_gen = torch.Generator().manual_seed(13)

    result = train_ppo_epochs(
        actor,
        critic,
        actor_opt,
        critic_opt,
        batch,
        epochs=2,
        minibatch_size=4,
        generator=train_gen,
    )
    assert result.updates_completed > 0
    assert result.samples_processed == batch.observations.shape[0] * 2
    assert np.isfinite(result.total_loss)
    assert np.isfinite(result.policy_loss)
    assert np.isfinite(result.value_loss)
    assert np.isfinite(result.entropy)

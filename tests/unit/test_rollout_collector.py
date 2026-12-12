"""Unit tests for simulation rollout collection into RolloutBuffer."""

import math

import pytest
import torch
import torch.nn.functional as F

from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.learning import (
    JOINT_STATE_DIM,
    NUM_ACTIONS,
    CentralizedCritic,
    DecentralizedActor,
    RolloutBuffer,
    RolloutCollectionSummary,
    build_joint_state,
    collect_rollout,
    compute_gae,
)


def test_collect_rollout_records_valid_transitions_log_probs_and_values() -> None:
    """collect_rollout stores aligned observations, actions, log_probs, and critic values."""
    torch.manual_seed(42)
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=10)
    env = SwarmDisasterEnv(cfg)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    buf = RolloutBuffer(capacity=6)

    actor_params_before = [p.detach().clone() for p in actor.parameters()]
    critic_params_before = [p.detach().clone() for p in critic.parameters()]

    summary = collect_rollout(
        env=env,
        actor=actor,
        critic=critic,
        buffer=buf,
        num_steps=4,
        seed=7,
        action_generator=torch.Generator(device="cpu").manual_seed(101),
    )

    assert isinstance(summary, RolloutCollectionSummary)
    assert summary.steps_collected == 4
    assert len(buf) == 4
    assert summary.final_bootstrap_value is not None
    assert math.isfinite(summary.final_bootstrap_value)

    actor.eval()
    critic.eval()
    for rec in buf.get_records():
        assert rec.agent_order == ("drone_0", "drone_1")
        assert rec.joint_state.shape == (JOINT_STATE_DIM,)
        assert rec.joint_state.dtype == torch.float32
        assert rec.log_probs is not None
        assert rec.value_estimate is not None
        with torch.no_grad():
            expected_val = float(critic(rec.joint_state).item())
            assert rec.value_estimate == pytest.approx(expected_val, abs=1e-6)
            for agent in rec.agent_order:
                act = rec.actions[agent]
                assert 0 <= act < NUM_ACTIONS
                logits = actor(torch.from_numpy(rec.observations[agent]))
                expected_lp = float(F.log_softmax(logits, dim=-1)[act].item())
                assert rec.log_probs[agent] == pytest.approx(expected_lp, abs=1e-5)

    for p, prev in zip(actor.parameters(), actor_params_before, strict=True):
        assert torch.equal(p.detach(), prev)
    for p, prev in zip(critic.parameters(), critic_params_before, strict=True):
        assert torch.equal(p.detach(), prev)
    env.close()


def test_collect_rollout_handles_truncation_reset_and_gae_compatibility() -> None:
    """Mid-rollout truncation stores pre-reset terminal_next_value and works with GAE."""
    torch.manual_seed(9)
    cfg = SimulationConfig(grid=GridConfig(width=6, height=6), num_drones=2, max_steps=2)
    env = SwarmDisasterEnv(cfg)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    buf = RolloutBuffer(capacity=5)

    summary = collect_rollout(
        env=env,
        actor=actor,
        critic=critic,
        buffer=buf,
        num_steps=4,
        seed=12,
        action_generator=torch.Generator(device="cpu").manual_seed(55),
    )

    assert summary.steps_collected == 4
    assert summary.episodes_completed >= 2
    records = buf.get_records()
    assert len(records) == 4

    for rec in records:
        if any(rec.truncations.values()) and not any(rec.terminations.values()):
            assert rec.terminal_next_value is not None
            # Pre-reset terminal_next_value is independent of next episode's reset state.
            assert math.isfinite(rec.terminal_next_value)

    gae = compute_gae(
        records,
        gamma=0.99,
        gae_lambda=0.95,
        next_value=summary.final_bootstrap_value,
    )
    assert len(gae.advantages) == 4
    env.close()


def test_collect_rollout_reproducibility_and_global_rng_isolation() -> None:
    """Identical env/model/seed/action_generator reproduce identical RolloutSteps."""
    torch.manual_seed(3)
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=5)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)

    buf_a = RolloutBuffer(capacity=4)
    buf_b = RolloutBuffer(capacity=4)

    torch.manual_seed(777)
    rng_before = torch.get_rng_state()

    sum_a = collect_rollout(
        SwarmDisasterEnv(cfg),
        actor,
        critic,
        buf_a,
        num_steps=3,
        seed=42,
        action_generator=torch.Generator(device="cpu").manual_seed(88),
    )
    sum_b = collect_rollout(
        SwarmDisasterEnv(cfg),
        actor,
        critic,
        buf_b,
        num_steps=3,
        seed=42,
        action_generator=torch.Generator(device="cpu").manual_seed(88),
    )

    assert torch.equal(torch.get_rng_state(), rng_before)
    assert sum_a == sum_b
    for ra, rb in zip(buf_a.get_records(), buf_b.get_records(), strict=True):
        assert ra.actions == rb.actions
        assert ra.rewards == rb.rewards
        assert ra.log_probs == rb.log_probs
        assert ra.value_estimate == rb.value_estimate
        assert torch.equal(ra.joint_state, rb.joint_state)


def test_collect_rollout_preserves_existing_buffer_and_restores_modes_on_error() -> None:
    """Modes are restored on success/failure; capacity checks preserve existing records."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    buf = RolloutBuffer(capacity=3)

    # Pre-populate 1 record
    collect_rollout(
        env,
        actor,
        critic,
        buf,
        num_steps=1,
        seed=1,
        action_generator=torch.Generator().manual_seed(1),
    )
    assert len(buf) == 1

    # Requesting 3 steps when only 2 slots remain fails without modifying buffer
    with pytest.raises(ValueError, match="remaining capacity"):
        collect_rollout(env, actor, critic, buf, num_steps=3, seed=2)
    assert len(buf) == 1

    # Mode restoration on exception (non-finite critic output)
    actor.train()
    critic.eval()
    with torch.no_grad():
        for p in critic.parameters():
            p.fill_(float("nan"))

    with pytest.raises(ValueError, match="non-finite"):
        collect_rollout(env, actor, critic, buf, num_steps=1, seed=3)

    assert actor.training is True
    assert critic.training is False
    assert len(buf) == 1
    env.close()


def test_collect_rollout_rejects_invalid_arguments_and_empty_reset() -> None:
    """Invalid argument types/values and empty-agent resets are rejected."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=1, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    buf = RolloutBuffer(capacity=4)

    for bad_steps in (0, -1, True):
        with pytest.raises((TypeError, ValueError)):
            collect_rollout(env, actor, critic, buf, num_steps=bad_steps)

    with pytest.raises(TypeError):
        collect_rollout("bad_env", actor, critic, buf, num_steps=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        collect_rollout(
            env, actor, critic, buf, num_steps=1, action_generator="bad"  # type: ignore[arg-type]
        )

    class EmptyResetEnv(SwarmDisasterEnv):
        def reset(self, seed=None, options=None):  # type: ignore[override]
            obs, infos = super().reset(seed=seed, options=options)
            self.agents = []
            return obs, infos

    with pytest.raises(RuntimeError, match="no active agents"):
        collect_rollout(EmptyResetEnv(cfg), actor, critic, buf, num_steps=1, seed=0)

    # Verify build_joint_state compatibility
    assert build_joint_state({}, []).shape == (JOINT_STATE_DIM,)
    env.close()


def test_collect_rollout_handles_true_termination_and_gae_without_bootstrap() -> None:
    """True termination sets terminal_next_value=None, final_bootstrap_value=None, and feeds GAE."""
    torch.manual_seed(1)
    cfg = SimulationConfig(grid=GridConfig(width=3, height=1), num_drones=2, max_steps=10)

    class ImmediateCollideEnv(SwarmDisasterEnv):
        def step(self, actions):  # type: ignore[override]
            obs, rewards, _, _, infos = super().step(actions)
            self.agents = []
            return (
                obs,
                rewards,
                {"drone_0": True, "drone_1": True},
                {"drone_0": False, "drone_1": False},
                infos,
            )

    env = ImmediateCollideEnv(cfg)
    actor = DecentralizedActor(hidden_dim=16)
    critic = CentralizedCritic(hidden_dim=16)
    buf = RolloutBuffer(capacity=2)

    summary = collect_rollout(
        env=env,
        actor=actor,
        critic=critic,
        buffer=buf,
        num_steps=1,
        seed=0,
        action_generator=torch.Generator(device="cpu").manual_seed(4),
    )
    assert summary.episodes_completed == 1
    assert summary.terminated_episodes == 1
    assert summary.truncated_episodes == 0
    assert summary.final_bootstrap_value is None

    rec = buf.get_records()[0]
    assert rec.terminations == {"drone_0": True, "drone_1": True}
    assert rec.truncations == {"drone_0": False, "drone_1": False}
    assert rec.terminal_next_value is None

    gae = compute_gae(
        buf.get_records(),
        gamma=0.99,
        gae_lambda=0.95,
        next_value=summary.final_bootstrap_value,
    )
    assert len(gae.advantages) == 1
    env.close()

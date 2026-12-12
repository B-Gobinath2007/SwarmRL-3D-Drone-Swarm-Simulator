"""Unit tests for SwarmRL deterministic episode evaluation utilities."""

import pytest

from swarmrl.domain import DroneAction, GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.evaluation import EpisodeSummary, summarize_episode


def test_summarize_episode_aggregates_rewards_coverage_and_statuses() -> None:
    """summarize_episode accurately reports steps, coverage, rewards, and drone statuses."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=1), num_drones=2, max_steps=10)
    env = SwarmDisasterEnv(cfg)
    env.reset(seed=3)

    history = []
    # Step 1: drone_0 explores (1, 0) (+1.0), drone_1 stays (0.0).
    _, r1, _, _, _ = env.step(
        {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)}
    )
    history.append(r1)

    # Step 2: drone_0 moves RIGHT into drone_1 at (2, 0) -> both COLLIDED (-100.0 each).
    _, r2, _, _, _ = env.step(
        {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)}
    )
    history.append(r2)

    states_before = env.get_drone_states()
    summary = summarize_episode(env, history)

    assert isinstance(summary, EpisodeSummary)
    assert summary.steps == 2
    assert summary.coverage_percentage == pytest.approx(75.0)
    assert summary.per_agent_rewards["drone_0"] == pytest.approx(-99.0)
    assert summary.per_agent_rewards["drone_1"] == pytest.approx(-100.0)
    assert summary.total_reward == pytest.approx(-199.0)
    assert summary.collided_drones == 2
    assert summary.active_drones == 0
    # Environment state must not be mutated.
    assert env.get_drone_states() == states_before
    assert env.get_step_count() == 2


def test_summarize_episode_handles_zero_step_episode() -> None:
    """summarize_episode handles an empty reward history after reset."""
    cfg = SimulationConfig(grid=GridConfig(width=3, height=3), num_drones=2, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    env.reset(seed=0)

    summary = summarize_episode(env, [])
    assert summary.steps == 0
    assert summary.total_reward == 0.0
    assert dict(summary.per_agent_rewards) == {"drone_0": 0.0, "drone_1": 0.0}
    assert summary.collided_drones == 0
    assert summary.active_drones == 2


def test_summarize_episode_rejects_malformed_inputs() -> None:
    """summarize_episode validates env, step_rewards, agent IDs, and numeric rewards."""
    cfg = SimulationConfig(grid=GridConfig(width=3, height=3), num_drones=1, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    env.reset(seed=0)

    with pytest.raises(TypeError):
        summarize_episode("not_an_env", [])  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        summarize_episode(env, "not_a_sequence")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown agent"):
        summarize_episode(env, [{"unknown": 1.0}])

    with pytest.raises(TypeError):
        summarize_episode(env, [{"drone_0": True}])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="finite"):
        summarize_episode(env, [{"drone_0": float("nan")}])

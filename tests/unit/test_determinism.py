"""Unit tests for deterministic seeding and reproducibility in SwarmDisasterEnv."""

import gymnasium as gym
import numpy as np
import pytest

from swarmrl.domain import DroneAction, GridConfig, GridPosition, ObstacleMap
from swarmrl.env import SimulationConfig, SwarmDisasterEnv


def test_identical_seed_and_actions_produce_identical_trajectories() -> None:
    """Two fresh envs with the same seed and action sequence match in every output."""
    grid = GridConfig(width=6, height=6)
    obstacles = ObstacleMap.from_positions(grid, [GridPosition(2, 2), GridPosition(4, 1)])
    cfg = SimulationConfig(grid=grid, num_drones=3, max_steps=10, obstacles=obstacles)

    env_a = SwarmDisasterEnv(cfg)
    env_b = SwarmDisasterEnv(cfg)

    obs_a, infos_a = env_a.reset(seed=123)
    obs_b, infos_b = env_b.reset(seed=123)
    assert env_a.get_drone_states() == env_b.get_drone_states()
    assert infos_a == infos_b
    for agent in env_a.agents:
        assert np.array_equal(obs_a[agent], obs_b[agent])

    action_seq = [
        {
            "drone_0": int(DroneAction.RIGHT),
            "drone_1": int(DroneAction.DOWN),
            "drone_2": int(DroneAction.STAY),
        },
        {
            "drone_0": int(DroneAction.DOWN),
            "drone_1": int(DroneAction.LEFT),
            "drone_2": int(DroneAction.UP),
        },
        {
            "drone_0": int(DroneAction.LEFT),
            "drone_1": int(DroneAction.UP),
            "drone_2": int(DroneAction.RIGHT),
        },
    ]
    for actions in action_seq:
        if not env_a.agents:
            break
        step_a = env_a.step(actions)
        step_b = env_b.step(actions)
        for agent in step_a[0]:
            assert np.array_equal(step_a[0][agent], step_b[0][agent])
        assert step_a[1:] == step_b[1:]

    assert env_a.get_coverage_percentage() == env_b.get_coverage_percentage()
    assert np.array_equal(env_a.get_coverage_mask(), env_b.get_coverage_mask())


def test_repeated_reset_with_same_seed_restores_initial_state() -> None:
    """Calling reset(seed=42) again on the same env restores identical initial state."""
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=3, max_steps=10)
    env = SwarmDisasterEnv(cfg)

    obs_first, _ = env.reset(seed=42)
    states_first = env.get_drone_states()
    env.step({"drone_0": 1, "drone_1": 2, "drone_2": 3})

    obs_second, _ = env.reset(seed=42)
    assert env.get_step_count() == 0
    assert env.get_drone_states() == states_first
    for agent in env.agents:
        assert np.array_equal(obs_first[agent], obs_second[agent])


def test_different_seeds_can_produce_different_placements() -> None:
    """At least two distinct seeds in a small range yield different initial placements."""
    cfg = SimulationConfig(grid=GridConfig(width=10, height=10), num_drones=5, max_steps=10)
    env = SwarmDisasterEnv(cfg)
    placements = {
        tuple(
            (agent, state.position)
            for agent, state in sorted(env.reset(seed=s)[0] and env.get_drone_states().items())
        )
        for s in range(5)
    }
    assert len(placements) > 1


@pytest.mark.parametrize("bad_seed", ["42", 1.5, True])
def test_invalid_seed_types_are_rejected(bad_seed: object) -> None:
    """reset() rejects non-integer and boolean seeds."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=1, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    with pytest.raises(TypeError):
        env.reset(seed=bad_seed)  # type: ignore[arg-type]


def test_negative_seed_is_rejected() -> None:
    """reset() rejects negative integer seeds per Gymnasium seeding contract."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=1, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    with pytest.raises((ValueError, gym.error.Error)):
        env.reset(seed=-1)

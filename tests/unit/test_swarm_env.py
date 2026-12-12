"""Unit and PettingZoo API tests for SimulationConfig and SwarmDisasterEnv."""

import gymnasium as gym
import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from swarmrl import MAX_DRONES
from swarmrl.domain import DroneAction, GridConfig, GridPosition, ObstacleMap
from swarmrl.env import SimulationConfig, SwarmDisasterEnv


def test_simulation_config_validation() -> None:
    """SimulationConfig validates drone count, max_steps, obstacles, and capacity."""
    grid = GridConfig(width=4, height=4)
    obstacles = ObstacleMap.from_positions(grid, [GridPosition(0, 0), GridPosition(1, 1)])
    cfg = SimulationConfig(grid=grid, num_drones=3, max_steps=25, obstacles=obstacles)
    assert cfg.num_drones == 3
    assert cfg.max_steps == 25

    with pytest.raises(ValueError, match="between 1 and"):
        SimulationConfig(grid=grid, num_drones=0)

    with pytest.raises(ValueError, match="between 1 and"):
        SimulationConfig(grid=grid, num_drones=MAX_DRONES + 1)

    with pytest.raises(TypeError):
        SimulationConfig(grid=grid, num_drones=True)

    with pytest.raises(ValueError, match="max_steps"):
        SimulationConfig(grid=grid, num_drones=1, max_steps=0)

    other_grid = GridConfig(width=5, height=5)
    with pytest.raises(ValueError, match="must match"):
        SimulationConfig(grid=other_grid, num_drones=1, obstacles=obstacles)

    tiny_grid = GridConfig(width=2, height=2)
    tiny_obs = ObstacleMap.from_positions(
        tiny_grid, [GridPosition(0, 0), GridPosition(0, 1), GridPosition(1, 0)]
    )
    with pytest.raises(ValueError, match="free cells"):
        SimulationConfig(grid=tiny_grid, num_drones=2, obstacles=tiny_obs)


def test_env_agent_registration_and_spaces() -> None:
    """SwarmDisasterEnv registers deterministic agent IDs and Gymnasium spaces."""
    cfg = SimulationConfig(grid=GridConfig(width=6, height=5), num_drones=4)
    env = SwarmDisasterEnv(cfg)

    assert env.possible_agents == ["drone_0", "drone_1", "drone_2", "drone_3"]
    assert env.agents == []

    for agent in env.possible_agents:
        act_space = env.action_space(agent)
        assert isinstance(act_space, gym.spaces.Discrete)
        assert act_space.n == len(DroneAction)
        for action in DroneAction:
            assert act_space.contains(int(action))

        obs_space = env.observation_space(agent)
        assert isinstance(obs_space, gym.spaces.Box)
        assert obs_space.shape == (5, 5)
        assert obs_space.dtype == np.int32

    with pytest.raises(KeyError):
        env.action_space("unknown_drone")


def test_env_reset_determinism_and_obstacle_avoidance() -> None:
    """reset() is deterministic per seed and never places drones on obstacles."""
    grid = GridConfig(width=5, height=5)
    obstacles = ObstacleMap.from_positions(grid, [GridPosition(0, 0), GridPosition(2, 2)])
    cfg = SimulationConfig(grid=grid, num_drones=5, obstacles=obstacles)

    env_a = SwarmDisasterEnv(cfg)
    env_b = SwarmDisasterEnv(cfg)

    obs_a, infos_a = env_a.reset(seed=42)
    obs_b, infos_b = env_b.reset(seed=42)

    assert env_a.agents == env_a.possible_agents
    assert set(obs_a.keys()) == set(env_a.agents)
    assert set(infos_a.keys()) == set(env_a.agents)

    for agent in env_a.agents:
        assert env_a.observation_space(agent).contains(obs_a[agent])
        assert np.array_equal(obs_a[agent], obs_b[agent])
        pos = env_a.get_drone_states()[agent].position
        assert not obstacles.has_obstacle(pos)

    assert infos_a == infos_b


def test_env_step_contract_validation_and_truncation() -> None:
    """step() validates actions, returns consistent mappings, and truncates at max_steps."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=2)
    env = SwarmDisasterEnv(cfg)
    env.reset(seed=7)

    with pytest.raises(ValueError, match="actions keys"):
        env.step({"drone_0": int(DroneAction.STAY)})

    with pytest.raises(ValueError, match="invalid action"):
        env.step({"drone_0": 99, "drone_1": int(DroneAction.STAY)})

    obs, rewards, terms, truncs, infos = env.step(
        {"drone_0": int(DroneAction.STAY), "drone_1": int(DroneAction.STAY)}
    )
    assert set(obs.keys()) == {"drone_0", "drone_1"}
    assert rewards == {"drone_0": 0.0, "drone_1": 0.0}
    assert terms == {"drone_0": False, "drone_1": False}
    assert truncs == {"drone_0": False, "drone_1": False}
    assert infos == {"drone_0": {}, "drone_1": {}}

    _, _, terms2, truncs2, _ = env.step(
        {"drone_0": int(DroneAction.STAY), "drone_1": int(DroneAction.STAY)}
    )
    assert terms2 == {"drone_0": False, "drone_1": False}
    assert truncs2 == {"drone_0": True, "drone_1": True}
    assert env.agents == []
    env.close()


def test_pettingzoo_parallel_api_compliance() -> None:
    """Run PettingZoo's official parallel_api_test against SwarmDisasterEnv."""
    cfg = SimulationConfig(grid=GridConfig(width=8, height=8), num_drones=4, max_steps=10)
    env = SwarmDisasterEnv(cfg)
    parallel_api_test(env, num_cycles=20)

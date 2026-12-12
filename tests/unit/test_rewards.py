"""Deterministic unit and integration tests for SwarmRL baseline rewards."""

import math
from dataclasses import FrozenInstanceError

import pytest

from swarmrl.domain import (
    DroneAction,
    GridConfig,
    GridPosition,
    ObstacleMap,
    RewardConfig,
    compute_step_rewards,
)
from swarmrl.env import SimulationConfig, SwarmDisasterEnv


def test_reward_config_defaults_and_validation() -> None:
    """RewardConfig enforces finite numeric values and immutability."""
    cfg = RewardConfig()
    assert cfg.exploration_reward == 1.0
    assert cfg.collision_penalty == -100.0
    assert cfg.step_reward == 0.0

    with pytest.raises(FrozenInstanceError):
        cfg.exploration_reward = 2.0  # type: ignore[misc]

    with pytest.raises(TypeError):
        RewardConfig(exploration_reward=True)

    with pytest.raises(ValueError, match="finite"):
        RewardConfig(collision_penalty=float("nan"))

    with pytest.raises(ValueError, match="finite"):
        RewardConfig(step_reward=float("inf"))


def test_compute_step_rewards_independent_and_collision_precedence() -> None:
    """compute_step_rewards assigns independent finite rewards with collision precedence."""
    rewards = compute_step_rewards(
        agent_ids=["drone_0", "drone_1", "drone_2"],
        newly_explored_agents={"drone_0", "drone_1"},
        newly_collided_agents={"drone_1"},
    )
    assert rewards == {
        "drone_0": 1.0,
        "drone_1": -100.0,
        "drone_2": 0.0,
    }
    assert all(math.isfinite(r) for r in rewards.values())

    with pytest.raises(TypeError):
        compute_step_rewards(["drone_0"], ["drone_0"], set())  # type: ignore[arg-type]


def test_env_rewards_for_exploration_revisit_stay_and_boundary() -> None:
    """Environment awards +1.0 for new cells and 0.0 for revisit, STAY, and boundary blocks."""
    cfg = SimulationConfig(grid=GridConfig(width=2, height=1), num_drones=1, max_steps=10)
    env = SwarmDisasterEnv(cfg)
    env.reset(seed=0)
    start_x = env.get_drone_states()["drone_0"].position.x

    move_new = int(DroneAction.RIGHT) if start_x == 0 else int(DroneAction.LEFT)
    move_back = int(DroneAction.LEFT) if start_x == 0 else int(DroneAction.RIGHT)
    move_wall = int(DroneAction.LEFT) if start_x == 0 else int(DroneAction.RIGHT)

    # Boundary block -> 0.0
    _, r_wall, _, _, _ = env.step({"drone_0": move_wall})
    assert r_wall == {"drone_0": 0.0}

    # STAY -> 0.0
    _, r_stay, _, _, _ = env.step({"drone_0": int(DroneAction.STAY)})
    assert r_stay == {"drone_0": 0.0}

    # New traversable cell -> +1.0
    _, r_new, _, _, _ = env.step({"drone_0": move_new})
    assert r_new == {"drone_0": 1.0}

    # Revisit starting cell -> 0.0
    _, r_revisit, _, _, _ = env.step({"drone_0": move_back})
    assert r_revisit == {"drone_0": 0.0}


def test_env_rewards_for_obstacle_block_and_collision() -> None:
    """Obstacle blocks grant 0.0; drone-to-drone collisions grant -100.0 without +1.0."""
    grid = GridConfig(width=3, height=1)
    obstacles = ObstacleMap.from_positions(grid, [GridPosition(1, 0)])
    obs_cfg = SimulationConfig(grid=grid, num_drones=1, max_steps=5, obstacles=obstacles)
    obs_env = SwarmDisasterEnv(obs_cfg)
    obs_env.reset(seed=0)

    move_into_obs = (
        int(DroneAction.RIGHT)
        if obs_env.get_drone_states()["drone_0"].position.x == 0
        else int(DroneAction.LEFT)
    )
    _, r_obs, _, _, _ = obs_env.step({"drone_0": move_into_obs})
    assert r_obs == {"drone_0": 0.0}

    # Two drones on 4x1 grid (seed=3 starts at (0, 0) and (2, 0)); both target (1, 0).
    col_cfg = SimulationConfig(grid=GridConfig(width=4, height=1), num_drones=2, max_steps=5)
    col_env = SwarmDisasterEnv(col_cfg)
    col_env.reset(seed=3)
    _, r_col, _, _, _ = col_env.step(
        {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.LEFT)}
    )
    assert r_col == {"drone_0": -100.0, "drone_1": -100.0}


def test_env_rewards_multi_agent_independent_and_deterministic() -> None:
    """One drone exploring (+1.0) and another staying (0.0) are rewarded independently."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=1), num_drones=2, max_steps=5)
    env_a = SwarmDisasterEnv(cfg)
    env_b = SwarmDisasterEnv(cfg)
    env_a.reset(seed=3)
    env_b.reset(seed=3)

    actions = {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)}
    _, r_a, _, _, _ = env_a.step(actions)
    _, r_b, _, _, _ = env_b.step(actions)
    assert r_a == {"drone_0": 1.0, "drone_1": 0.0}
    assert r_a == r_b

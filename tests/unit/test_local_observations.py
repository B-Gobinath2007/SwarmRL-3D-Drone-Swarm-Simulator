"""Deterministic unit and integration tests for 5x5 local observations."""

import numpy as np

from swarmrl.domain import (
    DroneAction,
    DroneState,
    DroneStatus,
    GridConfig,
    GridPosition,
    ObstacleMap,
)
from swarmrl.env import (
    CellEncoding,
    SimulationConfig,
    SwarmDisasterEnv,
    build_local_observation,
)


def test_local_observation_center_grid_obstacles_and_other_drones() -> None:
    """5x5 window in grid interior encodes SELF, EMPTY, OBSTACLE, DRONE, and COLLIDED_DRONE."""
    grid = GridConfig(width=7, height=7)
    obstacles = ObstacleMap.from_positions(
        grid,
        [GridPosition(2, 1), GridPosition(5, 5)],
    )
    self_state = DroneState("drone_0", GridPosition(3, 3), DroneStatus.ACTIVE)
    occupied = {
        GridPosition(3, 3): DroneStatus.ACTIVE,
        GridPosition(4, 3): DroneStatus.ACTIVE,
        GridPosition(1, 3): DroneStatus.COLLIDED,
    }

    obs = build_local_observation(self_state, grid, obstacles, occupied)

    assert obs.shape == (5, 5)
    assert obs.dtype == np.int32
    assert obs[2, 2] == int(CellEncoding.SELF)
    # (2, 1) -> dy=-2, dx=-1 -> row=0, col=1
    assert obs[0, 1] == int(CellEncoding.OBSTACLE)
    # (5, 5) -> dy=+2, dx=+2 -> row=4, col=4
    assert obs[4, 4] == int(CellEncoding.OBSTACLE)
    # (4, 3) -> dy=0, dx=+1 -> row=2, col=3
    assert obs[2, 3] == int(CellEncoding.DRONE)
    # (1, 3) -> dy=0, dx=-2 -> row=2, col=0
    assert obs[2, 0] == int(CellEncoding.COLLIDED_DRONE)
    # (3, 2) -> dy=-1, dx=0 -> row=1, col=2
    assert obs[1, 2] == int(CellEncoding.EMPTY)


def test_local_observation_corners_edges_and_small_grid() -> None:
    """Out-of-bounds cells around corners, edges, and <5x5 grids encode OUT_OF_BOUNDS."""
    # Top-left corner (0, 0) on a 5x5 grid.
    grid_5 = GridConfig(width=5, height=5)
    obs_tl = build_local_observation(
        DroneState("drone_0", GridPosition(0, 0)),
        grid_5,
        None,
        {GridPosition(0, 0): DroneStatus.ACTIVE},
    )
    assert obs_tl[2, 2] == int(CellEncoding.SELF)
    assert np.all(obs_tl[:2, :] == int(CellEncoding.OUT_OF_BOUNDS))
    assert np.all(obs_tl[:, :2] == int(CellEncoding.OUT_OF_BOUNDS))
    assert np.all(obs_tl[2:, 2:] != int(CellEncoding.OUT_OF_BOUNDS))

    # Bottom-right corner (4, 4) on a 5x5 grid.
    obs_br = build_local_observation(
        DroneState("drone_0", GridPosition(4, 4)),
        grid_5,
        None,
        {GridPosition(4, 4): DroneStatus.ACTIVE},
    )
    assert obs_br[2, 2] == int(CellEncoding.SELF)
    assert np.all(obs_br[3:, :] == int(CellEncoding.OUT_OF_BOUNDS))
    assert np.all(obs_br[:, 3:] == int(CellEncoding.OUT_OF_BOUNDS))

    # Grid smaller than 5x5 (2x2).
    grid_2 = GridConfig(width=2, height=2)
    obs_small = build_local_observation(
        DroneState("drone_0", GridPosition(1, 0)),
        grid_2,
        None,
        {GridPosition(1, 0): DroneStatus.ACTIVE},
    )
    assert obs_small.shape == (5, 5)
    assert obs_small[2, 2] == int(CellEncoding.SELF)
    assert obs_small[2, 1] == int(CellEncoding.EMPTY)
    assert obs_small[3, 2] == int(CellEncoding.EMPTY)
    assert obs_small[2, 3] == int(CellEncoding.OUT_OF_BOUNDS)
    assert obs_small[1, 2] == int(CellEncoding.OUT_OF_BOUNDS)


def test_env_observations_reset_step_determinism_and_immutability() -> None:
    """SwarmDisasterEnv returns valid, deterministic, non-aliasing 5x5 observations."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=1), num_drones=2, max_steps=5)
    env_a = SwarmDisasterEnv(cfg)
    env_b = SwarmDisasterEnv(cfg)

    obs_a, _ = env_a.reset(seed=3)
    obs_b, _ = env_b.reset(seed=3)
    for agent in env_a.agents:
        assert env_a.observation_space(agent).contains(obs_a[agent])
        assert np.array_equal(obs_a[agent], obs_b[agent])
        assert obs_a[agent][2, 2] == int(CellEncoding.SELF)

    # drone_0 at (0, 0), drone_1 at (2, 0): drone_0 sees drone_1 at dx=+2 (col=4).
    assert obs_a["drone_0"][2, 4] == int(CellEncoding.DRONE)
    assert obs_a["drone_1"][2, 0] == int(CellEncoding.DRONE)

    # Mutating caller's observation copy does not affect environment state.
    obs_a["drone_0"][2, 4] = 999
    obs_step, rewards, _, _, _ = env_a.step(
        {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)}
    )
    assert rewards == {"drone_0": 1.0, "drone_1": 0.0}
    # After drone_0 moves to (1, 0), drone_1 is at dx=+1 (col=3).
    assert obs_step["drone_0"][2, 3] == int(CellEncoding.DRONE)
    assert obs_step["drone_0"][2, 4] == int(CellEncoding.EMPTY)
    assert env_a.observation_space("drone_0").contains(obs_step["drone_0"])

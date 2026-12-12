"""Deterministic unit and integration tests for exploration coverage tracking."""

import numpy as np
import pytest

from swarmrl.domain import (
    CoverageTracker,
    DroneAction,
    GridConfig,
    GridPosition,
    ObstacleMap,
)
from swarmrl.env import SimulationConfig, SwarmDisasterEnv


def test_coverage_tracker_initial_state_dimensions_and_defensive_copy() -> None:
    """CoverageTracker initializes an empty (height, width) mask and returns copies."""
    grid = GridConfig(width=4, height=3)
    tracker = CoverageTracker(grid_config=grid)

    assert tracker.total_traversable_cells == 12
    assert tracker.explored_count == 0
    assert tracker.coverage_ratio == 0.0
    assert tracker.coverage_percentage == 0.0

    mask = tracker.get_mask_copy()
    assert mask.shape == (3, 4)
    assert mask.dtype == np.bool_
    mask[0, 0] = True
    assert tracker.explored_count == 0


def test_coverage_tracker_visit_revisit_and_reset() -> None:
    """mark_visited counts unique cells once and reset() clears the mask."""
    grid = GridConfig(width=2, height=2)
    tracker = CoverageTracker(grid_config=grid)

    assert tracker.mark_visited(GridPosition(0, 0)) is True
    assert tracker.mark_visited(GridPosition(0, 0)) is False
    assert tracker.mark_positions([GridPosition(0, 0), GridPosition(1, 0)]) == 1
    assert tracker.explored_count == 2
    assert tracker.coverage_ratio == pytest.approx(0.5)
    assert tracker.coverage_percentage == pytest.approx(50.0)
    assert tracker.is_explored(GridPosition(1, 0)) is True
    assert tracker.is_explored(GridPosition(1, 1)) is False

    tracker.reset()
    assert tracker.explored_count == 0
    assert tracker.coverage_percentage == 0.0


def test_coverage_tracker_excludes_obstacles_and_handles_zero_traversable() -> None:
    """Obstacles are excluded from denominator and zero traversable cells never divide by zero."""
    grid = GridConfig(width=2, height=2)
    obstacles = ObstacleMap.from_positions(grid, [GridPosition(0, 0), GridPosition(1, 1)])
    tracker = CoverageTracker(grid_config=grid, obstacles=obstacles)

    assert tracker.total_traversable_cells == 2
    assert tracker.mark_visited(GridPosition(0, 0)) is False
    assert tracker.explored_count == 0
    assert tracker.mark_visited(GridPosition(1, 0)) is True
    assert tracker.coverage_ratio == pytest.approx(0.5)
    assert tracker.coverage_percentage == pytest.approx(50.0)

    all_blocked = ObstacleMap.from_positions(
        grid,
        [
            GridPosition(0, 0),
            GridPosition(1, 0),
            GridPosition(0, 1),
            GridPosition(1, 1),
        ],
    )
    zero_tracker = CoverageTracker(grid_config=grid, obstacles=all_blocked)
    assert zero_tracker.total_traversable_cells == 0
    assert zero_tracker.coverage_ratio == 0.0
    assert zero_tracker.coverage_percentage == 0.0


def test_coverage_tracker_rejects_invalid_inputs() -> None:
    """CoverageTracker validates grid_config, obstacles, and position bounds."""
    grid = GridConfig(width=3, height=3)
    tracker = CoverageTracker(grid_config=grid)

    with pytest.raises(ValueError, match="outside grid"):
        tracker.mark_visited(GridPosition(3, 0))

    with pytest.raises(TypeError):
        tracker.mark_visited((0, 0))  # type: ignore[arg-type]

    other_grid = GridConfig(width=2, height=2)
    other_obs = ObstacleMap.from_positions(other_grid, [])
    with pytest.raises(ValueError, match="must match"):
        CoverageTracker(grid_config=grid, obstacles=other_obs)


def test_env_coverage_tracks_initial_moves_revisits_and_reset() -> None:
    """Environment marks starting cells, tracks unique moves, and resets coverage."""
    cfg = SimulationConfig(grid=GridConfig(width=2, height=2), num_drones=1, max_steps=10)
    env = SwarmDisasterEnv(cfg)
    env.reset(seed=0)

    start_pos = env.get_drone_states()["drone_0"].position
    assert env.get_explored_count() == 1
    assert env.get_coverage_percentage() == pytest.approx(25.0)
    mask = env.get_coverage_mask()
    assert mask.shape == (2, 2)
    assert mask[start_pos.y, start_pos.x]

    # Move to (0, 0) via LEFT/UP or RIGHT/DOWN depending on start; test boundary + revisit.
    start_x, start_y = start_pos.x, start_pos.y
    move_x = int(DroneAction.RIGHT) if start_x == 0 else int(DroneAction.LEFT)
    move_back_x = int(DroneAction.LEFT) if start_x == 0 else int(DroneAction.RIGHT)
    boundary_x = int(DroneAction.LEFT) if start_x == 0 else int(DroneAction.RIGHT)

    # Boundary-blocked move does not change coverage.
    env.step({"drone_0": boundary_x})
    assert env.get_explored_count() == 1

    # Valid move to adjacent cell increases coverage.
    env.step({"drone_0": move_x})
    assert env.get_explored_count() == 2
    assert env.get_coverage_percentage() == pytest.approx(50.0)

    # Revisiting start cell does not double-count.
    env.step({"drone_0": move_back_x})
    assert env.get_explored_count() == 2

    # Reset clears previous episode coverage and marks only the new start cell.
    env.reset(seed=0)
    assert env.get_explored_count() == 1
    assert env.get_coverage_percentage() == pytest.approx(25.0)
    assert start_y in (0, 1)


def test_env_coverage_excludes_obstacle_and_collision_rejected_cells() -> None:
    """Obstacle-blocked and collision-rejected destinations are never marked explored."""
    grid = GridConfig(width=3, height=1)
    obstacles = ObstacleMap.from_positions(grid, [GridPosition(1, 0)])
    cfg = SimulationConfig(grid=grid, num_drones=1, max_steps=5, obstacles=obstacles)
    env = SwarmDisasterEnv(cfg)
    env.reset(seed=0)

    move_into_obs = (
        int(DroneAction.RIGHT)
        if env.get_drone_states()["drone_0"].position.x == 0
        else int(DroneAction.LEFT)
    )
    env.step({"drone_0": move_into_obs})
    assert env.get_explored_count() == 1
    assert env.get_coverage_percentage() == pytest.approx(50.0)
    assert env.get_coverage_mask()[0, 1] is np.bool_(False)

    # Collision case: two drones on a 4x1 grid (seed=3 starts at (0, 0) and (2, 0)).
    col_cfg = SimulationConfig(grid=GridConfig(width=4, height=1), num_drones=2, max_steps=10)
    col_env = SwarmDisasterEnv(col_cfg)
    col_env.reset(seed=3)
    assert col_env.get_drone_states()["drone_0"].position.x == 0
    assert col_env.get_drone_states()["drone_1"].position.x == 2
    assert col_env.get_explored_count() == 2
    assert col_env.get_coverage_mask()[0, 1] is np.bool_(False)

    col_env.step({"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.LEFT)})
    assert col_env.get_explored_count() == 2
    assert col_env.get_coverage_mask()[0, 1] is np.bool_(False)

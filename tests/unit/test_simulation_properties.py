"""Property-based and invariant tests for the SwarmRL simulation."""

import math

import numpy as np
import pytest

from swarmrl import MAX_DRONES
from swarmrl.domain import (
    ACTION_DELTAS,
    CoverageTracker,
    DroneAction,
    DroneStatus,
    GridConfig,
    GridPosition,
    ObstacleMap,
)
from swarmrl.env import (
    OBSERVATION_RADIUS,
    OBSERVATION_WINDOW_SIZE,
    CellEncoding,
    SimulationConfig,
    SwarmDisasterEnv,
)


@pytest.mark.parametrize(
    ("width", "height"),
    [(1, 1), (1, 5), (5, 1), (4, 6), (10, 10)],
)
def test_grid_and_coordinate_invariants(width: int, height: int) -> None:
    """GridConfig.contains() accepts all interior cells and rejects boundaries/bools."""
    grid = GridConfig(width=width, height=height)

    for y in range(height):
        for x in range(width):
            assert grid.contains(GridPosition(x=x, y=y)) is True

    assert grid.contains(GridPosition(x=width, y=0)) is False
    assert grid.contains(GridPosition(x=0, y=height)) is False
    assert grid.contains(GridPosition(x=width, y=height)) is False

    assert ACTION_DELTAS[DroneAction.STAY] == (0, 0)
    assert ACTION_DELTAS[DroneAction.UP] == (0, -1)
    assert ACTION_DELTAS[DroneAction.DOWN] == (0, 1)
    assert ACTION_DELTAS[DroneAction.LEFT] == (-1, 0)
    assert ACTION_DELTAS[DroneAction.RIGHT] == (1, 0)

    with pytest.raises(TypeError):
        GridPosition(x=True, y=0)
    with pytest.raises(TypeError):
        GridConfig(width=True, height=height)


@pytest.mark.parametrize("seed", range(10))
def test_obstacle_and_simulation_config_invariants(seed: int) -> None:
    """Generated obstacle maps deduplicate in-bounds cells and enforce capacity."""
    rng = np.random.default_rng(seed)
    width = int(rng.integers(1, 9))
    height = int(rng.integers(1, 9))
    grid = GridConfig(width=width, height=height)

    all_cells = [GridPosition(x=x, y=y) for y in range(height) for x in range(width)]
    num_raw = int(rng.integers(0, len(all_cells) + 1))
    chosen = [all_cells[int(i)] for i in rng.integers(0, len(all_cells), size=num_raw)]
    obstacles = ObstacleMap.from_positions(grid, chosen)

    assert len(obstacles) == len(set(chosen))
    for pos in obstacles.positions:
        assert grid.contains(pos) is True

    free_cells = (width * height) - len(obstacles)
    if free_cells >= 1:
        valid_drones = min(free_cells, MAX_DRONES)
        cfg = SimulationConfig(
            grid=grid,
            num_drones=valid_drones,
            max_steps=5,
            obstacles=obstacles,
        )
        assert cfg.num_drones == valid_drones

    if free_cells < MAX_DRONES:
        with pytest.raises(ValueError, match="free cells"):
            SimulationConfig(
                grid=grid,
                num_drones=free_cells + 1,
                max_steps=5,
                obstacles=obstacles,
            )

    other_grid = GridConfig(width=width + 1, height=height)
    with pytest.raises(ValueError, match="must match"):
        SimulationConfig(grid=other_grid, num_drones=1, obstacles=obstacles)


@pytest.mark.parametrize(
    ("width", "height", "num_drones", "num_obstacles", "seed"),
    [
        (1, 1, 1, 0, 0),
        (1, 5, 2, 1, 1),
        (5, 1, 2, 1, 2),
        (2, 2, 3, 1, 3),
        (3, 3, 4, 3, 4),
        (4, 4, 5, 4, 5),
        (5, 5, 6, 5, 6),
        (6, 4, 7, 4, 7),
        (6, 6, 8, 6, 8),
        (7, 7, 10, 8, 9),
        (8, 5, 9, 7, 10),
        (5, 8, 10, 6, 11),
    ],
)
def test_simulation_step_invariants_across_scenarios(
    width: int,
    height: int,
    num_drones: int,
    num_obstacles: int,
    seed: int,
) -> None:
    """Verify movement, collision, coverage, observation, reward, and lifecycle invariants."""
    rng = np.random.default_rng(seed)
    grid = GridConfig(width=width, height=height)
    all_cells = [GridPosition(x=x, y=y) for y in range(height) for x in range(width)]
    obs_indices = rng.choice(len(all_cells), size=num_obstacles, replace=False)
    obstacles = ObstacleMap.from_positions(grid, [all_cells[int(i)] for i in obs_indices])
    cfg = SimulationConfig(
        grid=grid,
        num_drones=num_drones,
        max_steps=12,
        obstacles=obstacles,
    )

    env = SwarmDisasterEnv(cfg)
    replay_env = SwarmDisasterEnv(cfg)
    obs, _ = env.reset(seed=seed)
    replay_obs, _ = replay_env.reset(seed=seed)

    ctx = f"scenario=({width}x{height}, drones={num_drones}, obs={num_obstacles}, seed={seed})"
    total_traversable = (width * height) - len(obstacles)
    prev_explored = env.get_explored_count()
    prev_step = env.get_step_count()
    assert prev_step == 0, ctx
    assert 1 <= prev_explored <= total_traversable, ctx
    assert env.agents == env.possible_agents, ctx

    for agent in env.agents:
        assert np.array_equal(obs[agent], replay_obs[agent]), ctx

    prev_collided: set[str] = set()
    recorded_actions: list[dict[str, int]] = []

    for step_idx in range(cfg.max_steps):
        if not env.agents:
            break

        actions = {
            agent: int(rng.integers(0, len(DroneAction))) for agent in env.agents
        }
        recorded_actions.append(actions)

        # Mutating caller's observation copy must not affect env.
        first_agent = env.agents[0]
        obs[first_agent][0, 0] = -999

        obs, rewards, terms, truncs, infos = env.step(actions)
        replay_step = replay_env.step(actions)

        # Lifecycle & step counter invariants.
        cur_step = env.get_step_count()
        assert cur_step == prev_step + 1, f"{ctx} step={step_idx}"
        prev_step = cur_step
        assert set(rewards.keys()) == set(terms.keys()) == set(truncs.keys()) == set(infos.keys())

        # Movement, obstacle, and non-overlap invariants.
        states = env.get_drone_states()
        positions = [s.position for s in states.values()]
        assert len(positions) == len(set(positions)), f"overlapping drones in {ctx}"
        for agent, state in states.items():
            assert grid.contains(state.position), f"{ctx} {agent} out of bounds"
            assert not obstacles.has_obstacle(state.position), f"{ctx} {agent} on obstacle"
            if agent in prev_collided:
                assert state.status is DroneStatus.COLLIDED, f"{ctx} {agent} revived"
            if state.status is DroneStatus.COLLIDED:
                prev_collided.add(agent)
                assert rewards[agent] != 1.0, f"{ctx} collided {agent} got +1.0"

        # Reward invariants.
        for agent, reward in rewards.items():
            assert math.isfinite(reward), f"{ctx} non-finite reward for {agent}"
            assert reward in {1.0, -100.0, 0.0}, f"{ctx} unexpected reward {reward}"

        # Coverage invariants.
        explored = env.get_explored_count()
        pct = env.get_coverage_percentage()
        assert prev_explored <= explored <= total_traversable, f"{ctx} step={step_idx}"
        prev_explored = explored
        assert 0.0 <= pct <= 100.0, f"{ctx} pct={pct}"

        mask_copy = env.get_coverage_mask()
        for obs_pos in obstacles.positions:
            assert mask_copy[obs_pos.y, obs_pos.x] is np.bool_(False), ctx
        mask_copy.fill(False)
        assert env.get_explored_count() == explored, ctx

        # Observation invariants.
        for agent, agent_obs in obs.items():
            assert agent_obs.shape == (OBSERVATION_WINDOW_SIZE, OBSERVATION_WINDOW_SIZE)
            assert agent_obs.dtype == np.int32
            assert env.observation_space(agent).contains(agent_obs)
            assert agent_obs[OBSERVATION_RADIUS, OBSERVATION_RADIUS] == int(CellEncoding.SELF)

            pos = states[agent].position
            for row, dy in enumerate(range(-OBSERVATION_RADIUS, OBSERVATION_RADIUS + 1)):
                for col, dx in enumerate(range(-OBSERVATION_RADIUS, OBSERVATION_RADIUS + 1)):
                    nx, ny = pos.x + dx, pos.y + dy
                    if not (0 <= nx < width and 0 <= ny < height):
                        assert agent_obs[row, col] == int(CellEncoding.OUT_OF_BOUNDS), ctx

        # Reproducibility check against replay_env.
        for agent in obs:
            assert np.array_equal(obs[agent], replay_step[0][agent]), ctx
        assert (rewards, terms, truncs, infos) == replay_step[1:]

    # Reset reuse invariant.
    env.reset(seed=seed)
    assert env.get_step_count() == 0
    assert env.agents == env.possible_agents
    env.close()
    replay_env.close()


@pytest.mark.parametrize(("width", "height"), [(1, 1), (2, 2), (3, 2)])
def test_coverage_zero_traversable_invariant(width: int, height: int) -> None:
    """Grids with zero traversable cells always report 0.0 coverage safely."""
    grid = GridConfig(width=width, height=height)
    all_cells = [GridPosition(x=x, y=y) for y in range(height) for x in range(width)]
    obstacles = ObstacleMap.from_positions(grid, all_cells)
    tracker = CoverageTracker(grid_config=grid, obstacles=obstacles)

    assert tracker.total_traversable_cells == 0
    assert tracker.explored_count == 0
    assert tracker.coverage_ratio == 0.0
    assert tracker.coverage_percentage == 0.0
    for cell in all_cells:
        assert tracker.mark_visited(cell) is False

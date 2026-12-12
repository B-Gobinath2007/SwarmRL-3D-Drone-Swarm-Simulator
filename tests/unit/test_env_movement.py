"""Unit tests for grid movement and boundary enforcement in SwarmDisasterEnv."""

import pytest

from swarmrl.domain import DroneAction, GridConfig, GridPosition
from swarmrl.env import SimulationConfig, SwarmDisasterEnv


def test_step_movement_all_directions_and_stay() -> None:
    """Valid movement actions update coordinates per the top-left origin convention."""
    cfg = SimulationConfig(grid=GridConfig(width=3, height=3), num_drones=1, max_steps=20)
    env = SwarmDisasterEnv(cfg)
    obs, _ = env.reset(seed=0)

    # Move to top-left corner (0, 0) deterministically via boundary-clamped steps.
    for _ in range(3):
        env.step({"drone_0": int(DroneAction.LEFT)})
        env.step({"drone_0": int(DroneAction.UP)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(0, 0)

    # RIGHT: (0, 0) -> (1, 0)
    env.step({"drone_0": int(DroneAction.RIGHT)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(1, 0)

    # DOWN: (1, 0) -> (1, 1)
    env.step({"drone_0": int(DroneAction.DOWN)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(1, 1)

    # STAY: (1, 1) -> (1, 1)
    env.step({"drone_0": int(DroneAction.STAY)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(1, 1)

    # LEFT: (1, 1) -> (0, 1)
    env.step({"drone_0": int(DroneAction.LEFT)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(0, 1)

    # UP: (0, 1) -> (0, 0)
    obs, _, _, _, _ = env.step({"drone_0": int(DroneAction.UP)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(0, 0)
    assert env.observation_space("drone_0").contains(obs["drone_0"])


@pytest.mark.parametrize(
    "action",
    [
        DroneAction.STAY,
        DroneAction.UP,
        DroneAction.DOWN,
        DroneAction.LEFT,
        DroneAction.RIGHT,
    ],
)
def test_boundary_enforcement_on_one_by_one_grid(action: DroneAction) -> None:
    """On a 1x1 grid, all boundary-crossing moves leave the drone at (0, 0)."""
    cfg = SimulationConfig(grid=GridConfig(width=1, height=1), num_drones=1, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    obs, _ = env.reset(seed=1)
    assert env.get_drone_states()["drone_0"].position == GridPosition(0, 0)

    obs, _, _, _, _ = env.step({"drone_0": int(action)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(0, 0)
    assert env.observation_space("drone_0").contains(obs["drone_0"])


def test_boundary_enforcement_on_all_four_edges() -> None:
    """Moving beyond top, bottom, left, or right edges keeps the drone in place."""
    cfg = SimulationConfig(grid=GridConfig(width=2, height=2), num_drones=1, max_steps=20)
    env = SwarmDisasterEnv(cfg)
    env.reset(seed=0)

    # Reach (0, 0) and test UP / LEFT clamping.
    for _ in range(2):
        env.step({"drone_0": int(DroneAction.LEFT)})
        env.step({"drone_0": int(DroneAction.UP)})
    env.step({"drone_0": int(DroneAction.UP)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(0, 0)
    env.step({"drone_0": int(DroneAction.LEFT)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(0, 0)

    # Reach (1, 1) and test DOWN / RIGHT clamping.
    env.step({"drone_0": int(DroneAction.RIGHT)})
    env.step({"drone_0": int(DroneAction.DOWN)})
    env.step({"drone_0": int(DroneAction.RIGHT)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(1, 1)
    env.step({"drone_0": int(DroneAction.DOWN)})
    assert env.get_drone_states()["drone_0"].position == GridPosition(1, 1)


def test_step_rejects_invalid_actions_and_malformed_mappings() -> None:
    """step() rejects non-dict actions, missing/extra keys, bools, and out-of-range ints."""
    cfg = SimulationConfig(grid=GridConfig(width=3, height=3), num_drones=2, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    env.reset(seed=42)

    with pytest.raises(TypeError):
        env.step(["stay", "stay"])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="actions keys"):
        env.step({"drone_0": 0, "drone_1": 0, "drone_2": 0})

    with pytest.raises(TypeError):
        env.step({"drone_0": True, "drone_1": 0})  # type: ignore[dict-item]

    with pytest.raises(ValueError, match="invalid action"):
        env.step({"drone_0": -1, "drone_1": 0})

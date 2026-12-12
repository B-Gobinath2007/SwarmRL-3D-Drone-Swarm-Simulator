"""5x5 local observation construction for SwarmRL drone agents."""

from collections.abc import Mapping
from enum import IntEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from swarmrl.domain import DroneState, DroneStatus, GridConfig, GridPosition, ObstacleMap

OBSERVATION_RADIUS: Final[int] = 2
OBSERVATION_WINDOW_SIZE: Final[int] = (2 * OBSERVATION_RADIUS) + 1


class CellEncoding(IntEnum):
    """Numeric cell encodings for the 5x5 local observation window."""

    OUT_OF_BOUNDS = 0
    EMPTY = 1
    OBSTACLE = 2
    DRONE = 3
    COLLIDED_DRONE = 4
    SELF = 5


def build_local_observation(
    drone_state: DroneState,
    grid_config: GridConfig,
    obstacles: ObstacleMap | None,
    occupied_positions: Mapping[GridPosition, DroneStatus],
) -> NDArray[np.int32]:
    """Construct a deterministic 5x5 local observation centered on drone_state.

    Row index corresponds to y + dy (top-to-bottom) and column index corresponds
    to x + dx (left-to-right), for offsets -2..+2.
    """
    obs: NDArray[np.int32] = np.full(
        (OBSERVATION_WINDOW_SIZE, OBSERVATION_WINDOW_SIZE),
        int(CellEncoding.OUT_OF_BOUNDS),
        dtype=np.int32,
    )
    center_x = drone_state.position.x
    center_y = drone_state.position.y

    for row, dy in enumerate(range(-OBSERVATION_RADIUS, OBSERVATION_RADIUS + 1)):
        ny = center_y + dy
        if not 0 <= ny < grid_config.height:
            continue
        for col, dx in enumerate(range(-OBSERVATION_RADIUS, OBSERVATION_RADIUS + 1)):
            nx = center_x + dx
            if dy == 0 and dx == 0:
                obs[row, col] = int(CellEncoding.SELF)
                continue
            if not 0 <= nx < grid_config.width:
                continue

            pos = GridPosition(x=nx, y=ny)
            other_status = occupied_positions.get(pos)
            if other_status is not None:
                obs[row, col] = (
                    int(CellEncoding.DRONE)
                    if other_status is DroneStatus.ACTIVE
                    else int(CellEncoding.COLLIDED_DRONE)
                )
            elif obstacles is not None and obstacles.has_obstacle(pos):
                obs[row, col] = int(CellEncoding.OBSTACLE)
            else:
                obs[row, col] = int(CellEncoding.EMPTY)

    return obs


def build_all_observations(
    active_agents: list[str],
    drone_states: Mapping[str, DroneState],
    grid_config: GridConfig,
    obstacles: ObstacleMap | None,
) -> dict[str, NDArray[np.int32]]:
    """Build 5x5 local observations for all active agents from resolved state."""
    occupied_positions: dict[GridPosition, DroneStatus] = {
        state.position: state.status for state in drone_states.values()
    }
    return {
        agent: build_local_observation(
            drone_state=drone_states[agent],
            grid_config=grid_config,
            obstacles=obstacles,
            occupied_positions=occupied_positions,
        )
        for agent in active_agents
    }

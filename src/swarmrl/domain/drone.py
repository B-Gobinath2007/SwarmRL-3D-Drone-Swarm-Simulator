"""Drone state and discrete action domain models for SwarmRL."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from types import MappingProxyType

from swarmrl.domain.grid import GridPosition


class DroneStatus(StrEnum):
    """Operational lifecycle status of a drone in the simulation."""

    ACTIVE = "active"
    COLLIDED = "collided"


class DroneAction(IntEnum):
    """Discrete movement actions defined by the SwarmRL architecture."""

    STAY = 0
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4


# Top-left (0, 0) coordinate convention: +x is right, +y is down.
ACTION_DELTAS: Mapping[DroneAction, tuple[int, int]] = MappingProxyType(
    {
        DroneAction.STAY: (0, 0),
        DroneAction.UP: (0, -1),
        DroneAction.DOWN: (0, 1),
        DroneAction.LEFT: (-1, 0),
        DroneAction.RIGHT: (1, 0),
    }
)


def get_action_delta(action: DroneAction) -> tuple[int, int]:
    """Return the (dx, dy) grid coordinate delta for a discrete DroneAction."""
    if not isinstance(action, DroneAction):
        raise TypeError(f"action must be a DroneAction, got {type(action).__name__}")
    return ACTION_DELTAS[action]


@dataclass(frozen=True, slots=True)
class DroneState:
    """Immutable state snapshot for a single simulated drone."""

    drone_id: str
    position: GridPosition
    status: DroneStatus = DroneStatus.ACTIVE

    def __post_init__(self) -> None:
        if not isinstance(self.drone_id, str):
            raise TypeError(
                f"drone_id must be a str, got {type(self.drone_id).__name__}"
            )
        if not self.drone_id.strip():
            raise ValueError("drone_id must be a non-empty string")
        if not isinstance(self.position, GridPosition):
            raise TypeError(
                f"position must be a GridPosition, got {type(self.position).__name__}"
            )
        if not isinstance(self.status, DroneStatus):
            raise TypeError(
                f"status must be a DroneStatus, got {type(self.status).__name__}"
            )

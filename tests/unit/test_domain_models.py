"""Unit tests for SwarmRL core domain models."""

from dataclasses import FrozenInstanceError

import pytest

from swarmrl.domain import DroneAction, DroneState, DroneStatus, GridPosition


def test_grid_position_valid_and_hashable() -> None:
    """Valid non-negative integer coordinates construct an immutable, hashable position."""
    pos_a = GridPosition(x=0, y=0)
    pos_b = GridPosition(x=0, y=0)
    pos_c = GridPosition(x=3, y=7)

    assert pos_a == pos_b
    assert pos_a != pos_c
    assert len({pos_a, pos_b, pos_c}) == 2


def test_grid_position_is_immutable() -> None:
    """GridPosition cannot be mutated after creation."""
    pos = GridPosition(x=1, y=2)
    with pytest.raises(FrozenInstanceError):
        pos.x = 5  # type: ignore[misc]


@pytest.mark.parametrize(
    ("x", "y"),
    [
        (True, 0),
        (0, False),
        (1.5, 0),
        (0, 2.0),
        ("1", 0),
        (0, None),
    ],
)
def test_grid_position_rejects_invalid_types(x: object, y: object) -> None:
    """GridPosition rejects non-integer and boolean coordinates."""
    with pytest.raises(TypeError):
        GridPosition(x=x, y=y)  # type: ignore[arg-type]


@pytest.mark.parametrize(("x", "y"), [(-1, 0), (0, -1), (-5, -5)])
def test_grid_position_rejects_negative_values(x: int, y: int) -> None:
    """GridPosition rejects negative discrete coordinates."""
    with pytest.raises(ValueError, match=">= 0"):
        GridPosition(x=x, y=y)


def test_drone_action_and_status_members() -> None:
    """Verify documented discrete actions and operational statuses."""
    assert list(DroneAction) == [
        DroneAction.STAY,
        DroneAction.UP,
        DroneAction.DOWN,
        DroneAction.LEFT,
        DroneAction.RIGHT,
    ]
    assert [int(a) for a in DroneAction] == [0, 1, 2, 3, 4]
    assert set(DroneStatus) == {DroneStatus.ACTIVE, DroneStatus.COLLIDED}


def test_drone_state_valid_and_immutable() -> None:
    """DroneState stores validated drone_id, position, and lifecycle status."""
    pos = GridPosition(x=4, y=9)
    state = DroneState(drone_id="drone_0", position=pos)

    assert state.drone_id == "drone_0"
    assert state.position == pos
    assert state.status is DroneStatus.ACTIVE

    collided = DroneState(drone_id="drone_1", position=pos, status=DroneStatus.COLLIDED)
    assert collided.status is DroneStatus.COLLIDED

    with pytest.raises(FrozenInstanceError):
        state.status = DroneStatus.COLLIDED  # type: ignore[misc]


@pytest.mark.parametrize("bad_id", [123, None])
def test_drone_state_rejects_non_string_id(bad_id: object) -> None:
    """DroneState rejects non-string drone identifiers."""
    with pytest.raises(TypeError):
        DroneState(drone_id=bad_id, position=GridPosition(0, 0))  # type: ignore[arg-type]


@pytest.mark.parametrize("empty_id", ["", "   ", "\t\n"])
def test_drone_state_rejects_empty_id(empty_id: str) -> None:
    """DroneState rejects empty or whitespace-only drone identifiers."""
    with pytest.raises(ValueError, match="non-empty"):
        DroneState(drone_id=empty_id, position=GridPosition(0, 0))


def test_drone_state_rejects_invalid_position_and_status_types() -> None:
    """DroneState rejects non-GridPosition and non-DroneStatus arguments."""
    with pytest.raises(TypeError):
        DroneState(drone_id="drone_0", position=(0, 0))  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        DroneState(
            drone_id="drone_0",
            position=GridPosition(0, 0),
            status="active",  # type: ignore[arg-type]
        )

"""Unit tests for GridConfig, boundary validation, and action deltas."""

from dataclasses import FrozenInstanceError

import pytest

from swarmrl.domain import (
    ACTION_DELTAS,
    DroneAction,
    GridConfig,
    GridPosition,
    get_action_delta,
)


def test_grid_config_valid_and_immutable() -> None:
    """GridConfig accepts positive integer dimensions and is immutable."""
    config = GridConfig(width=10, height=20)
    assert config.width == 10
    assert config.height == 20

    with pytest.raises(FrozenInstanceError):
        config.width = 15  # type: ignore[misc]


@pytest.mark.parametrize(("width", "height"), [(0, 10), (10, 0), (-1, 5), (5, -2)])
def test_grid_config_rejects_non_positive_dimensions(width: int, height: int) -> None:
    """GridConfig rejects zero and negative dimensions."""
    with pytest.raises(ValueError, match=">= 1"):
        GridConfig(width=width, height=height)


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (True, 10),
        (10, False),
        (10.5, 10),
        (10, 5.0),
        ("10", 10),
        (10, None),
    ],
)
def test_grid_config_rejects_invalid_types(width: object, height: object) -> None:
    """GridConfig rejects boolean and non-integer dimensions."""
    with pytest.raises(TypeError):
        GridConfig(width=width, height=height)  # type: ignore[arg-type]


def test_grid_config_contains_boundaries() -> None:
    """Boundary check accepts [0, width) x [0, height) and rejects out-of-bounds."""
    config = GridConfig(width=5, height=4)

    assert config.contains(GridPosition(0, 0)) is True
    assert config.contains(GridPosition(4, 3)) is True
    assert config.contains(GridPosition(5, 3)) is False
    assert config.contains(GridPosition(4, 4)) is False
    assert config.contains(GridPosition(5, 4)) is False


def test_grid_config_contains_varies_by_grid_size() -> None:
    """A position valid in a larger grid is invalid in a smaller grid."""
    small = GridConfig(width=3, height=3)
    large = GridConfig(width=6, height=6)
    pos = GridPosition(4, 4)

    assert large.contains(pos) is True
    assert small.contains(pos) is False


def test_grid_config_contains_rejects_invalid_position_type() -> None:
    """contains() rejects non-GridPosition arguments."""
    config = GridConfig(width=5, height=5)
    with pytest.raises(TypeError):
        config.contains((0, 0))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("action", "expected_delta"),
    [
        (DroneAction.STAY, (0, 0)),
        (DroneAction.UP, (0, -1)),
        (DroneAction.DOWN, (0, 1)),
        (DroneAction.LEFT, (-1, 0)),
        (DroneAction.RIGHT, (1, 0)),
    ],
)
def test_action_deltas_follow_top_left_origin_convention(
    action: DroneAction, expected_delta: tuple[int, int]
) -> None:
    """Every DroneAction maps deterministically to its top-left-origin (dx, dy) delta."""
    assert ACTION_DELTAS[action] == expected_delta
    assert get_action_delta(action) == expected_delta


def test_action_deltas_cover_all_actions_and_reject_invalid_type() -> None:
    """ACTION_DELTAS covers all DroneAction members and get_action_delta validates type."""
    assert set(ACTION_DELTAS.keys()) == set(DroneAction)
    with pytest.raises(TypeError):
        get_action_delta(1)  # type: ignore[arg-type]

"""Unit tests for the ObstacleMap domain model."""

from dataclasses import FrozenInstanceError

import pytest

from swarmrl.domain import GridConfig, GridPosition, ObstacleMap


def test_obstacle_map_valid_deduplicates_and_queries() -> None:
    """ObstacleMap deduplicates coordinates and answers membership queries."""
    grid = GridConfig(width=5, height=5)
    p1 = GridPosition(1, 2)
    p2 = GridPosition(3, 4)
    obstacles = ObstacleMap.from_positions(grid, [p1, p2, GridPosition(1, 2)])

    assert len(obstacles) == 2
    assert obstacles.has_obstacle(p1) is True
    assert obstacles.has_obstacle(p2) is True
    assert obstacles.has_obstacle(GridPosition(0, 0)) is False


def test_obstacle_map_empty_is_valid() -> None:
    """ObstacleMap allows an empty obstacle set."""
    grid = GridConfig(width=4, height=4)
    obstacles = ObstacleMap.from_positions(grid, [])
    assert len(obstacles) == 0


def test_obstacle_map_is_immutable() -> None:
    """ObstacleMap cannot be mutated after creation."""
    grid = GridConfig(width=4, height=4)
    obstacles = ObstacleMap.from_positions(grid, [GridPosition(0, 0)])
    with pytest.raises(FrozenInstanceError):
        obstacles.positions = frozenset()  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad_pos",
    [GridPosition(5, 0), GridPosition(0, 5), GridPosition(5, 5)],
)
def test_obstacle_map_rejects_out_of_bounds_positions(bad_pos: GridPosition) -> None:
    """ObstacleMap rejects coordinates outside the configured GridConfig."""
    grid = GridConfig(width=5, height=5)
    with pytest.raises(ValueError, match="outside grid"):
        ObstacleMap.from_positions(grid, [bad_pos])


def test_obstacle_map_rejects_invalid_types() -> None:
    """ObstacleMap rejects non-GridConfig, non-frozenset, and non-GridPosition inputs."""
    grid = GridConfig(width=5, height=5)

    with pytest.raises(TypeError):
        ObstacleMap(grid_config=(5, 5), positions=frozenset())  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        ObstacleMap(grid_config=grid, positions=[GridPosition(0, 0)])  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        ObstacleMap.from_positions(grid, [(0, 0)])  # type: ignore[list-item]

    obstacles = ObstacleMap.from_positions(grid, [])
    with pytest.raises(TypeError):
        obstacles.has_obstacle((0, 0))  # type: ignore[arg-type]

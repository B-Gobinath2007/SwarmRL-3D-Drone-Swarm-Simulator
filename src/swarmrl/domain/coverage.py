"""Exploration coverage tracking domain model for SwarmRL."""

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from swarmrl.domain.grid import GridConfig, GridPosition
from swarmrl.domain.obstacles import ObstacleMap


class CoverageTracker:
    """Tracks explored traversable cells on a 2D discrete grid."""

    def __init__(
        self,
        grid_config: GridConfig,
        obstacles: ObstacleMap | None = None,
    ) -> None:
        if not isinstance(grid_config, GridConfig):
            raise TypeError(
                f"grid_config must be a GridConfig, got {type(grid_config).__name__}"
            )
        if obstacles is not None:
            if not isinstance(obstacles, ObstacleMap):
                raise TypeError(
                    f"obstacles must be an ObstacleMap or None, "
                    f"got {type(obstacles).__name__}"
                )
            if obstacles.grid_config != grid_config:
                raise ValueError("obstacles.grid_config must match grid_config")

        self.grid_config = grid_config
        self.obstacles = obstacles
        obstacle_count = len(obstacles) if obstacles is not None else 0
        self._total_traversable_cells: int = (
            grid_config.width * grid_config.height
        ) - obstacle_count
        self._mask: NDArray[np.bool_] = np.zeros(
            (grid_config.height, grid_config.width),
            dtype=np.bool_,
        )

    @property
    def total_traversable_cells(self) -> int:
        """Total number of non-obstacle cells on the grid."""
        return self._total_traversable_cells

    @property
    def explored_count(self) -> int:
        """Number of unique traversable cells explored so far."""
        return int(np.count_nonzero(self._mask))

    @property
    def coverage_ratio(self) -> float:
        """Fraction of traversable cells explored in [0.0, 1.0]."""
        if self._total_traversable_cells <= 0:
            return 0.0
        return self.explored_count / self._total_traversable_cells

    @property
    def coverage_percentage(self) -> float:
        """Percentage of traversable cells explored in [0.0, 100.0]."""
        return self.coverage_ratio * 100.0

    def reset(self) -> None:
        """Clear all explored cells for a new episode."""
        self._mask.fill(False)

    def mark_visited(self, position: GridPosition) -> bool:
        """Mark position explored if in bounds, non-obstacle, and not yet visited.

        Returns True only when a previously unexplored traversable cell is marked.
        """
        self._validate_position(position)
        if self.obstacles is not None and self.obstacles.has_obstacle(position):
            return False
        if bool(self._mask[position.y, position.x]):
            return False
        self._mask[position.y, position.x] = True
        return True

    def mark_positions(self, positions: Iterable[GridPosition]) -> int:
        """Mark multiple positions explored and return count of newly explored cells."""
        newly_explored = 0
        for pos in positions:
            if self.mark_visited(pos):
                newly_explored += 1
        return newly_explored

    def is_explored(self, position: GridPosition) -> bool:
        """Return True if the given in-bounds position has been explored."""
        self._validate_position(position)
        return bool(self._mask[position.y, position.x])

    def get_mask_copy(self) -> NDArray[np.bool_]:
        """Return a defensive copy of the (height, width) boolean coverage mask."""
        return self._mask.copy()

    def _validate_position(self, position: GridPosition) -> None:
        if not isinstance(position, GridPosition):
            raise TypeError(
                f"position must be a GridPosition, got {type(position).__name__}"
            )
        if not self.grid_config.contains(position):
            raise ValueError(
                f"position {position} is outside grid "
                f"({self.grid_config.width}x{self.grid_config.height})"
            )

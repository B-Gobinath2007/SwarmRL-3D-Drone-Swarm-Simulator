"""Static obstacle domain model for SwarmRL."""

from collections.abc import Iterable
from dataclasses import dataclass

from swarmrl.domain.grid import GridConfig, GridPosition


@dataclass(frozen=True, slots=True)
class ObstacleMap:
    """Immutable set of validated, in-bounds static obstacle coordinates."""

    grid_config: GridConfig
    positions: frozenset[GridPosition]

    def __post_init__(self) -> None:
        if not isinstance(self.grid_config, GridConfig):
            raise TypeError(
                f"grid_config must be a GridConfig, got {type(self.grid_config).__name__}"
            )
        if not isinstance(self.positions, frozenset):
            raise TypeError(
                f"positions must be a frozenset, got {type(self.positions).__name__}"
            )
        for pos in self.positions:
            if not isinstance(pos, GridPosition):
                raise TypeError(
                    f"all obstacle positions must be GridPosition, got {type(pos).__name__}"
                )
            if not self.grid_config.contains(pos):
                raise ValueError(
                    f"obstacle position {pos} is outside grid "
                    f"({self.grid_config.width}x{self.grid_config.height})"
                )

    @classmethod
    def from_positions(
        cls,
        grid_config: GridConfig,
        positions: Iterable[GridPosition],
    ) -> "ObstacleMap":
        """Create an ObstacleMap from any iterable, deduplicating coordinates."""
        return cls(grid_config=grid_config, positions=frozenset(positions))

    def has_obstacle(self, position: GridPosition) -> bool:
        """Return True if the given position contains a static obstacle."""
        if not isinstance(position, GridPosition):
            raise TypeError(
                f"position must be a GridPosition, got {type(position).__name__}"
            )
        return position in self.positions

    def __len__(self) -> int:
        return len(self.positions)

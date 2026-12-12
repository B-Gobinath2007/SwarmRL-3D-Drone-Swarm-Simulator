"""Environment configuration schema for SwarmRL."""

from dataclasses import dataclass

from swarmrl import MAX_DRONES
from swarmrl.domain import GridConfig, ObstacleMap


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Validated configuration for the 2D discrete-grid swarm environment."""

    grid: GridConfig
    num_drones: int
    max_steps: int = 100
    obstacles: ObstacleMap | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.grid, GridConfig):
            raise TypeError(f"grid must be a GridConfig, got {type(self.grid).__name__}")
        if isinstance(self.num_drones, bool) or not isinstance(self.num_drones, int):
            raise TypeError(
                f"num_drones must be an int, got {type(self.num_drones).__name__}"
            )
        if not 1 <= self.num_drones <= MAX_DRONES:
            raise ValueError(
                f"num_drones must be between 1 and {MAX_DRONES}, got {self.num_drones}"
            )
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int):
            raise TypeError(
                f"max_steps must be an int, got {type(self.max_steps).__name__}"
            )
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")

        obstacle_count = 0
        if self.obstacles is not None:
            if not isinstance(self.obstacles, ObstacleMap):
                raise TypeError(
                    f"obstacles must be an ObstacleMap or None, "
                    f"got {type(self.obstacles).__name__}"
                )
            if self.obstacles.grid_config != self.grid:
                raise ValueError("obstacles.grid_config must match config.grid")
            obstacle_count = len(self.obstacles)

        free_cells = (self.grid.width * self.grid.height) - obstacle_count
        if self.num_drones > free_cells:
            raise ValueError(
                f"num_drones ({self.num_drones}) exceeds available free cells ({free_cells})"
            )

"""Grid coordinate and configuration domain models for SwarmRL."""

from dataclasses import dataclass


def _validate_int_min(value: object, field_name: str, min_value: int) -> int:
    """Validate that a value is an integer (not bool) and >= min_value."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class GridPosition:
    """Immutable 2D discrete-grid coordinate."""

    x: int
    y: int

    def __post_init__(self) -> None:
        _validate_int_min(self.x, "x", 0)
        _validate_int_min(self.y, "y", 0)


@dataclass(frozen=True, slots=True)
class GridConfig:
    """Immutable 2D discrete-grid dimensions and boundary rules."""

    width: int
    height: int

    def __post_init__(self) -> None:
        _validate_int_min(self.width, "width", 1)
        _validate_int_min(self.height, "height", 1)

    def contains(self, position: GridPosition) -> bool:
        """Return True when position lies within [0, width) x [0, height)."""
        if not isinstance(position, GridPosition):
            raise TypeError(
                f"position must be a GridPosition, got {type(position).__name__}"
            )
        return 0 <= position.x < self.width and 0 <= position.y < self.height

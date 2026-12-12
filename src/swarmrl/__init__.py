"""SwarmRL: Multi-agent deep reinforcement learning for disaster-zone drone coordination."""

from typing import Final

__all__ = ["MAX_DRONES", "__version__", "get_package_metadata"]

__version__: Final[str] = "0.1.0"
MAX_DRONES: Final[int] = 50


def get_package_metadata() -> dict[str, str | int]:
    """Return baseline package metadata for diagnostics and smoke tests."""
    return {
        "name": "swarmrl",
        "version": __version__,
        "max_drones": MAX_DRONES,
    }




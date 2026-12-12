"""Unit tests for the initial SwarmRL package scaffold."""

from swarmrl import MAX_DRONES, __version__, get_package_metadata


def test_package_metadata_matches_foundation_constraints() -> None:
    """Verify baseline package version and 50-drone upper bound."""
    metadata = get_package_metadata()
    assert metadata["name"] == "swarmrl"
    assert metadata["version"] == __version__ == "0.1.0"
    assert metadata["max_drones"] == MAX_DRONES == 50

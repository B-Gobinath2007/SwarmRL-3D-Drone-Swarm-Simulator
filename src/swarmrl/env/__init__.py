"""Simulation environment package for SwarmRL."""

from swarmrl.env.config import SimulationConfig
from swarmrl.env.observations import (
    OBSERVATION_RADIUS,
    OBSERVATION_WINDOW_SIZE,
    CellEncoding,
    build_all_observations,
    build_local_observation,
)
from swarmrl.env.swarm_env import SwarmDisasterEnv

__all__ = [
    "CellEncoding",
    "OBSERVATION_RADIUS",
    "OBSERVATION_WINDOW_SIZE",
    "SimulationConfig",
    "SwarmDisasterEnv",
    "build_all_observations",
    "build_local_observation",
]

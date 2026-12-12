"""Simulation lifecycle controller managing a single SwarmDisasterEnv instance."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from swarmrl.backend.schemas import (
    CellPositionSchema,
    DroneStateSchema,
    ObstaclePositionSchema,
    SimulationStateResponse,
)
from swarmrl.domain import DroneAction
from swarmrl.env import SimulationConfig, SwarmDisasterEnv


class SimulationLifecycleState(StrEnum):
    """Explicit lifecycle states for a managed simulation instance."""

    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    ENDED = "ended"


class LifecycleStateError(RuntimeError):
    """Raised when an operation is requested in an incompatible lifecycle state."""


class SimulationController:
    """Manages one ``SwarmDisasterEnv`` instance with explicit lifecycle transitions.

    ``pause()`` prevents further ``step()`` calls while preserving environment state;
    there is no background stepping loop.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: SimulationLifecycleState = SimulationLifecycleState.IDLE
        self._env: SwarmDisasterEnv | None = None
        self._last_observations: dict[str, NDArray[np.int32]] = {}
        self._last_rewards: dict[str, float] = {}
        self._terminated: bool = False
        self._truncated: bool = False

    @property
    def lifecycle_state(self) -> SimulationLifecycleState:
        """Current lifecycle state."""
        with self._lock:
            return self._state

    def get_state(self) -> SimulationStateResponse:
        """Return an immutable snapshot of the current lifecycle and simulation state."""
        with self._lock:
            return self._build_state_unlocked()

    def _build_state_unlocked(self) -> SimulationStateResponse:
        if self._env is None:
            return SimulationStateResponse(
                lifecycle_state=self._state.value,
                step_count=0,
                max_steps=None,
                grid_width=None,
                grid_height=None,
                obstacle_count=0,
                obstacles=[],
                explored_cells=[],
                coverage_percentage=0.0,
                active_agents=[],
                drones=[],
                last_rewards={},
                terminated=False,
                truncated=False,
            )

        drone_states = self._env.get_drone_states()
        ordered_drones = [
            DroneStateSchema(
                drone_id=agent_id,
                x=drone_states[agent_id].position.x,
                y=drone_states[agent_id].position.y,
                status=drone_states[agent_id].status.value,
            )
            for agent_id in self._env.possible_agents
            if agent_id in drone_states
        ]
        obstacles = (
            [
                ObstaclePositionSchema(x=pos.x, y=pos.y)
                for pos in sorted(
                    self._env.config.obstacles.positions,
                    key=lambda p: (p.y, p.x),
                )
            ]
            if self._env.config.obstacles is not None
            else []
        )
        grid_width = self._env.config.grid.width
        grid_height = self._env.config.grid.height
        coverage_mask = self._env.get_coverage_mask()
        if coverage_mask.shape != (grid_height, grid_width):
            raise RuntimeError(
                f"coverage mask shape {coverage_mask.shape} does not match "
                f"grid ({grid_height}, {grid_width})"
            )
        explored_cells = [
            CellPositionSchema(x=x, y=y)
            for y in range(grid_height)
            for x in range(grid_width)
            if bool(coverage_mask[y, x])
        ]
        return SimulationStateResponse(
            lifecycle_state=self._state.value,
            step_count=self._env.get_step_count(),
            max_steps=self._env.config.max_steps,
            grid_width=grid_width,
            grid_height=grid_height,
            obstacle_count=len(obstacles),
            obstacles=obstacles,
            explored_cells=explored_cells,
            coverage_percentage=float(self._env.get_coverage_percentage()),
            active_agents=list(self._env.agents),
            drones=ordered_drones,
            last_rewards=dict(self._last_rewards),
            terminated=self._terminated,
            truncated=self._truncated,
        )

    def get_observations(self) -> dict[str, NDArray[np.int32]]:
        """Return defensive copies of the current observations for active agents."""
        with self._lock:
            if self._state is not SimulationLifecycleState.RUNNING or self._env is None:
                raise LifecycleStateError(
                    f"cannot read observations from state {self._state.value!r}"
                )
            return {
                agent: self._last_observations[agent].copy()
                for agent in self._env.agents
                if agent in self._last_observations
            }

    def start(
        self,
        config: SimulationConfig,
        *,
        seed: int | None = None,
    ) -> SimulationStateResponse:
        """Initialize a fresh ``SwarmDisasterEnv`` and reset it into ``RUNNING``."""
        if not isinstance(config, SimulationConfig):
            raise TypeError(
                f"config must be a SimulationConfig, got {type(config).__name__}"
            )
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")
            if seed < 0:
                raise ValueError(f"seed must be >= 0, got {seed}")

        with self._lock:
            env = SwarmDisasterEnv(config)
            obs, _ = env.reset(seed=seed)
            self._env = env
            self._last_observations = {k: v.copy() for k, v in obs.items()}
            self._last_rewards = {}
            self._terminated = False
            self._truncated = False
            self._state = SimulationLifecycleState.RUNNING
            return self._build_state_unlocked()

    def pause(self) -> SimulationStateResponse:
        """Transition ``RUNNING -> PAUSED`` without altering environment state."""
        with self._lock:
            if self._state is not SimulationLifecycleState.RUNNING:
                raise LifecycleStateError(
                    f"cannot pause simulation from state {self._state.value!r}"
                )
            self._state = SimulationLifecycleState.PAUSED
            return self._build_state_unlocked()

    def resume(self) -> SimulationStateResponse:
        """Transition ``PAUSED -> RUNNING`` without resetting environment state."""
        with self._lock:
            if self._state is not SimulationLifecycleState.PAUSED:
                raise LifecycleStateError(
                    f"cannot resume simulation from state {self._state.value!r}"
                )
            self._state = SimulationLifecycleState.RUNNING
            return self._build_state_unlocked()

    def reset(self, *, seed: int | None = None) -> SimulationStateResponse:
        """Reset the existing environment to its initial state and enter ``RUNNING``."""
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")
            if seed < 0:
                raise ValueError(f"seed must be >= 0, got {seed}")

        with self._lock:
            if self._env is None or self._state is SimulationLifecycleState.IDLE:
                raise LifecycleStateError(
                    "cannot reset simulation before it has been started"
                )
            obs, _ = self._env.reset(seed=seed)
            self._last_observations = {k: v.copy() for k, v in obs.items()}
            self._last_rewards = {}
            self._terminated = False
            self._truncated = False
            self._state = SimulationLifecycleState.RUNNING
            return self._build_state_unlocked()

    def step(self, actions: Mapping[str, int]) -> SimulationStateResponse:
        """Advance a ``RUNNING`` simulation by one explicit action dictionary."""
        if not isinstance(actions, Mapping):
            raise TypeError(f"actions must be a mapping, got {type(actions).__name__}")

        with self._lock:
            if self._state is not SimulationLifecycleState.RUNNING or self._env is None:
                raise LifecycleStateError(
                    f"cannot step simulation from state {self._state.value!r}"
                )

            expected_agents = set(self._env.agents)
            provided_agents = set(actions.keys())
            if provided_agents != expected_agents:
                missing = sorted(expected_agents - provided_agents)
                unexpected = sorted(provided_agents - expected_agents)
                raise ValueError(
                    f"actions keys must match active agents "
                    f"(missing={missing}, unexpected={unexpected})"
                )

            max_action = len(DroneAction) - 1
            validated_actions: dict[str, int] = {}
            for agent_id, act in actions.items():
                if isinstance(act, bool) or not isinstance(act, int):
                    raise TypeError(
                        f"action for {agent_id!r} must be an int, got {type(act).__name__}"
                    )
                if not 0 <= act <= max_action:
                    raise ValueError(
                        f"action for {agent_id!r} must be in [0, {max_action}], got {act}"
                    )
                validated_actions[agent_id] = act

            obs, rewards, terminations, truncations, _ = self._env.step(validated_actions)
            self._last_observations = {k: v.copy() for k, v in obs.items()}
            self._last_rewards = {k: float(v) for k, v in rewards.items()}
            self._terminated = any(terminations.values())
            self._truncated = any(truncations.values())
            if self._terminated or self._truncated or not self._env.agents:
                self._state = SimulationLifecycleState.ENDED

            return self._build_state_unlocked()

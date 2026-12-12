"""Minimal PettingZoo ParallelEnv skeleton for SwarmRL (Day 6 foundation)."""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.utils import seeding
from numpy.typing import NDArray
from pettingzoo.utils.env import ParallelEnv

from swarmrl.domain import (
    CoverageTracker,
    DroneAction,
    DroneState,
    DroneStatus,
    GridPosition,
    RewardConfig,
    compute_step_rewards,
    get_action_delta,
)
from swarmrl.env.config import SimulationConfig
from swarmrl.env.observations import (
    OBSERVATION_WINDOW_SIZE,
    CellEncoding,
    build_all_observations,
)


class SwarmDisasterEnv(ParallelEnv[str, NDArray[np.int32], int]):  # type: ignore[misc]
    """PettingZoo ParallelEnv for the 2D discrete-grid disaster zone.

    Note:
        Implements configuration validation, deterministic agent registration,
        Gymnasium action/observation spaces (5x5 local observations), seeded
        ``reset()``, and ``step()`` with discrete movement, boundary enforcement,
        obstacle blocking, simultaneous collision resolution, exploration
        coverage tracking, and baseline step rewards.
    """

    metadata: dict[str, Any] = {"name": "swarm_disaster_v0", "render_modes": []}

    def __init__(self, config: SimulationConfig) -> None:
        if not isinstance(config, SimulationConfig):
            raise TypeError(
                f"config must be a SimulationConfig, got {type(config).__name__}"
            )
        self.config = config
        self.render_mode: str | None = None
        self.possible_agents: list[str] = [
            f"drone_{i}" for i in range(config.num_drones)
        ]
        self.agents: list[str] = []
        self._step_count: int = 0
        self._drone_states: dict[str, DroneState] = {}
        self._coverage = CoverageTracker(
            grid_config=config.grid,
            obstacles=config.obstacles,
        )
        self._reward_config = RewardConfig()
        self._rng, _ = seeding.np_random(None)

        self._obs_space = gym.spaces.Box(
            low=int(CellEncoding.OUT_OF_BOUNDS),
            high=int(CellEncoding.SELF),
            shape=(OBSERVATION_WINDOW_SIZE, OBSERVATION_WINDOW_SIZE),
            dtype=np.int32,
        )
        self._act_space = gym.spaces.Discrete(len(DroneAction))

    def observation_space(self, agent: str) -> gym.spaces.Box:
        """Return the observation space for a registered agent."""
        self._validate_possible_agent(agent)
        return self._obs_space

    def action_space(self, agent: str) -> gym.spaces.Discrete:
        """Return the discrete action space aligned with DroneAction."""
        self._validate_possible_agent(agent)
        return self._act_space

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, NDArray[np.int32]], dict[str, dict[str, Any]]]:
        """Reset simulation state and deterministically place drones on free cells."""
        del options
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError(f"seed must be an int or None, got {type(seed).__name__}")
            self._rng, _ = seeding.np_random(seed)
        self._step_count = 0
        self.agents = list(self.possible_agents)

        free_positions = [
            GridPosition(x=x, y=y)
            for y in range(self.config.grid.height)
            for x in range(self.config.grid.width)
            if self.config.obstacles is None
            or not self.config.obstacles.has_obstacle(GridPosition(x=x, y=y))
        ]
        chosen_indices = self._rng.choice(
            len(free_positions),
            size=self.config.num_drones,
            replace=False,
        )
        self._drone_states = {
            agent: DroneState(
                drone_id=agent,
                position=free_positions[int(idx)],
                status=DroneStatus.ACTIVE,
            )
            for agent, idx in zip(self.agents, chosen_indices, strict=True)
        }
        self._coverage.reset()
        self._coverage.mark_positions(
            state.position for state in self._drone_states.values()
        )
        return self._build_observations(), {agent: {} for agent in self.agents}

    def step(
        self,
        actions: dict[str, int],
    ) -> tuple[
        dict[str, NDArray[np.int32]],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Validate actions, resolve movement/obstacles/collisions, and step."""
        if not self.agents:
            return {}, {}, {}, {}, {}

        validated_actions = self._validate_actions(actions)
        newly_collided = self._resolve_simultaneous_step(validated_actions)
        newly_explored = {
            agent
            for agent in self.agents
            if agent not in newly_collided
            and self._coverage.mark_visited(self._drone_states[agent].position)
        }

        self._step_count += 1
        all_collided = all(
            self._drone_states[agent].status is DroneStatus.COLLIDED
            for agent in self.agents
        )
        truncated = (not all_collided) and (self._step_count >= self.config.max_steps)

        observations = self._build_observations()
        rewards = compute_step_rewards(
            agent_ids=self.agents,
            newly_explored_agents=newly_explored,
            newly_collided_agents=newly_collided,
            config=self._reward_config,
        )
        terminations = {agent: all_collided for agent in self.agents}
        truncations = {agent: truncated for agent in self.agents}
        infos: dict[str, dict[str, Any]] = {agent: {} for agent in self.agents}

        if all_collided or truncated:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def close(self) -> None:
        """Release environment resources."""

    def get_drone_states(self) -> dict[str, DroneState]:
        """Return a shallow copy of current drone states without exposing internal dict."""
        return dict(self._drone_states)

    def get_coverage_mask(self) -> NDArray[np.bool_]:
        """Return a defensive copy of the boolean exploration coverage mask."""
        return self._coverage.get_mask_copy()

    def get_explored_count(self) -> int:
        """Return the number of unique traversable cells explored in this episode."""
        return self._coverage.explored_count

    def get_coverage_percentage(self) -> float:
        """Return the explored percentage of traversable cells in [0.0, 100.0]."""
        return self._coverage.coverage_percentage

    def get_step_count(self) -> int:
        """Return the number of steps elapsed in the current episode."""
        return self._step_count

    def _validate_possible_agent(self, agent: str) -> None:
        if agent not in self.possible_agents:
            raise KeyError(f"Unknown agent: {agent}")

    def _validate_actions(self, actions: dict[str, int]) -> dict[str, DroneAction]:
        if not isinstance(actions, dict):
            raise TypeError(f"actions must be a dict, got {type(actions).__name__}")
        if set(actions.keys()) != set(self.agents):
            raise ValueError("actions keys must match active agents exactly")

        validated: dict[str, DroneAction] = {}
        for agent, action in actions.items():
            if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
                raise TypeError(
                    f"action for {agent} must be an int, got {type(action).__name__}"
                )
            action_int = int(action)
            if not 0 <= action_int < len(DroneAction):
                raise ValueError(
                    f"invalid action {action} for {agent}; expected 0..{len(DroneAction) - 1}"
                )
            validated[agent] = DroneAction(action_int)
        return validated

    def _propose_position(
        self, state: DroneState, action: DroneAction
    ) -> GridPosition:
        if state.status is DroneStatus.COLLIDED:
            return state.position
        dx, dy = get_action_delta(action)
        next_x = state.position.x + dx
        next_y = state.position.y + dy
        if not (
            0 <= next_x < self.config.grid.width
            and 0 <= next_y < self.config.grid.height
        ):
            return state.position
        candidate = GridPosition(x=next_x, y=next_y)
        if not self.config.grid.contains(candidate):
            return state.position
        if (
            self.config.obstacles is not None
            and self.config.obstacles.has_obstacle(candidate)
        ):
            return state.position
        return candidate

    def _resolve_simultaneous_step(
        self, validated_actions: dict[str, DroneAction]
    ) -> set[str]:
        current_pos = {
            agent: self._drone_states[agent].position for agent in self.agents
        }
        proposed = {
            agent: self._propose_position(self._drone_states[agent], action)
            for agent, action in validated_actions.items()
        }
        already_collided: set[str] = {
            agent
            for agent in self.agents
            if self._drone_states[agent].status is DroneStatus.COLLIDED
        }
        collided_agents: set[str] = set(already_collided)

        # Detect head-on swaps (A -> pos(B) and B -> pos(A) with distinct origins).
        agent_list = list(self.agents)
        for i, agent_a in enumerate(agent_list):
            for agent_b in agent_list[i + 1 :]:
                if (
                    current_pos[agent_a] != current_pos[agent_b]
                    and proposed[agent_a] == current_pos[agent_b]
                    and proposed[agent_b] == current_pos[agent_a]
                ):
                    collided_agents.add(agent_a)
                    collided_agents.add(agent_b)

        for agent in collided_agents:
            proposed[agent] = current_pos[agent]

        # Fixed-point resolution for shared targets and blocked-chain conflicts.
        changed = True
        while changed:
            changed = False
            by_target: dict[GridPosition, list[str]] = {}
            for agent in self.agents:
                by_target.setdefault(proposed[agent], []).append(agent)

            for occupants in by_target.values():
                if len(occupants) > 1:
                    for agent in occupants:
                        collided_agents.add(agent)
                        if proposed[agent] != current_pos[agent]:
                            proposed[agent] = current_pos[agent]
                            changed = True

        for agent in self.agents:
            new_status = (
                DroneStatus.COLLIDED
                if agent in collided_agents
                else DroneStatus.ACTIVE
            )
            self._drone_states[agent] = DroneState(
                drone_id=agent,
                position=proposed[agent],
                status=new_status,
            )
        return collided_agents - already_collided

    def _build_observations(self) -> dict[str, NDArray[np.int32]]:
        return build_all_observations(
            active_agents=self.agents,
            drone_states=self._drone_states,
            grid_config=self.config.grid,
            obstacles=self.config.obstacles,
        )

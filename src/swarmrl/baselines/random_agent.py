"""Seeded random-action baseline policy for SwarmRL."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.utils import seeding


class RandomAgentPolicy:
    """Selects valid discrete actions using an isolated, seeded NumPy Generator."""

    def __init__(
        self,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        if seed is not None and rng is not None:
            raise ValueError("Provide either seed or rng, not both")
        if rng is not None:
            if not isinstance(rng, np.random.Generator):
                raise TypeError(
                    f"rng must be a numpy.random.Generator, got {type(rng).__name__}"
                )
            self._rng = rng
        elif seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError(
                    f"seed must be an int or None, got {type(seed).__name__}"
                )
            self._rng, _ = seeding.np_random(seed)
        else:
            self._rng, _ = seeding.np_random(None)

    def select_actions(
        self,
        active_agents: Sequence[str],
        action_spaces: (
            Mapping[str, gym.spaces.Discrete]
            | Callable[[str], gym.spaces.Discrete]
        ),
    ) -> dict[str, int]:
        """Sample one valid discrete action for each active agent."""
        actions: dict[str, int] = {}
        for agent in active_agents:
            space: Any = (
                action_spaces[agent]
                if isinstance(action_spaces, Mapping)
                else action_spaces(agent)
            )
            if not isinstance(space, gym.spaces.Discrete):
                raise TypeError(
                    f"action space for {agent} must be Discrete, "
                    f"got {type(space).__name__}"
                )
            if space.n < 1:
                raise ValueError(f"action space for {agent} must have n >= 1")
            offset = int(self._rng.integers(0, int(space.n)))
            actions[agent] = int(space.start) + offset
        return actions

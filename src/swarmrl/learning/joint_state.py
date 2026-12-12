"""Centralized joint-state construction helper for SwarmRL MAPPO critic."""

from collections.abc import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from swarmrl import MAX_DRONES
from swarmrl.env import OBSERVATION_WINDOW_SIZE
from swarmrl.learning.actor import ACTOR_FLATTENED_DIM, NUM_CELL_CATEGORIES
from swarmrl.learning.critic import SLOT_FEATURE_DIM


def _encode_single_observation(
    observation: NDArray[np.int32] | torch.Tensor,
    agent_id: str,
) -> torch.Tensor:
    """Validate a (5, 5) integer observation and return its 150-dim float32 one-hot vector."""
    if isinstance(observation, np.ndarray):
        if observation.dtype == np.bool_ or not np.issubdtype(
            observation.dtype, np.integer
        ):
            raise TypeError(
                f"observation for {agent_id} must have an integer dtype, "
                f"got {observation.dtype}"
            )
        obs_tensor = torch.from_numpy(observation.astype(np.int64, copy=False))
    elif isinstance(observation, torch.Tensor):
        if observation.dtype == torch.bool or observation.is_floating_point():
            raise TypeError(
                f"observation for {agent_id} must have an integer dtype, "
                f"got {observation.dtype}"
            )
        obs_tensor = observation.to(device="cpu", dtype=torch.int64)
    else:
        raise TypeError(
            f"observation for {agent_id} must be np.ndarray or torch.Tensor, "
            f"got {type(observation).__name__}"
        )

    if obs_tensor.shape != (OBSERVATION_WINDOW_SIZE, OBSERVATION_WINDOW_SIZE):
        raise ValueError(
            f"observation for {agent_id} must have shape "
            f"({OBSERVATION_WINDOW_SIZE}, {OBSERVATION_WINDOW_SIZE}), "
            f"got {tuple(obs_tensor.shape)}"
        )

    min_val = int(obs_tensor.min().item())
    max_val = int(obs_tensor.max().item())
    if min_val < 0 or max_val >= NUM_CELL_CATEGORIES:
        raise ValueError(
            f"observation for {agent_id} cell encodings must be in "
            f"[0, {NUM_CELL_CATEGORIES - 1}], got range [{min_val}, {max_val}]"
        )

    one_hot = F.one_hot(obs_tensor, num_classes=NUM_CELL_CATEGORIES).to(
        dtype=torch.float32
    )
    return one_hot.reshape(ACTOR_FLATTENED_DIM)


def build_joint_state(
    observations: Mapping[str, NDArray[np.int32] | torch.Tensor],
    agent_order: Sequence[str],
    max_drones: int = MAX_DRONES,
) -> torch.Tensor:
    """Build a fixed-size CPU float32 joint-state tensor for CentralizedCritic.

    Each slot in ``range(max_drones)`` has ``151`` features: ``150`` one-hot
    observation features followed by ``1`` active flag (``1.0`` if present in
    ``observations``, ``0.0`` if absent/inactive). Slots beyond ``agent_order``
    are zero-padded with active flag ``0.0``.
    """
    if isinstance(max_drones, bool) or not isinstance(max_drones, int):
        raise TypeError(
            f"max_drones must be an int, got {type(max_drones).__name__}"
        )
    if max_drones < 1:
        raise ValueError(f"max_drones must be >= 1, got {max_drones}")
    if not isinstance(observations, Mapping):
        raise TypeError(
            f"observations must be a Mapping, got {type(observations).__name__}"
        )
    if isinstance(agent_order, (str, bytes)) or not isinstance(agent_order, Sequence):
        raise TypeError(
            f"agent_order must be a Sequence, got {type(agent_order).__name__}"
        )

    seen_agents: set[str] = set()
    ordered_agents: list[str] = []
    for agent_id in agent_order:
        if not isinstance(agent_id, str):
            raise TypeError(
                f"agent_order entries must be str, got {type(agent_id).__name__}"
            )
        if not agent_id.strip():
            raise ValueError("agent_order entries must be non-empty strings")
        if agent_id in seen_agents:
            raise ValueError(f"duplicate agent_id in agent_order: {agent_id}")
        seen_agents.add(agent_id)
        ordered_agents.append(agent_id)

    if len(ordered_agents) > max_drones:
        raise ValueError(
            f"agent_order length ({len(ordered_agents)}) exceeds max_drones ({max_drones})"
        )

    extra_agents = set(observations.keys()) - seen_agents
    if extra_agents:
        raise ValueError(
            f"observations contains agent(s) not in agent_order: {sorted(extra_agents)}"
        )

    joint_state = torch.zeros(
        max_drones * SLOT_FEATURE_DIM,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    for slot_idx, agent_id in enumerate(ordered_agents):
        if agent_id not in observations:
            continue
        encoded_obs = _encode_single_observation(observations[agent_id], agent_id)
        offset = slot_idx * SLOT_FEATURE_DIM
        joint_state[offset : offset + ACTOR_FLATTENED_DIM] = encoded_obs
        joint_state[offset + ACTOR_FLATTENED_DIM] = 1.0

    return joint_state

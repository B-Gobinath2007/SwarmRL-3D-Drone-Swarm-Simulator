"""Decentralized actor network foundation for SwarmRL MAPPO."""

from typing import Final

import torch
import torch.nn as nn
import torch.nn.functional as F

from swarmrl.domain import DroneAction
from swarmrl.env import OBSERVATION_WINDOW_SIZE, CellEncoding

NUM_CELL_CATEGORIES: Final[int] = len(CellEncoding)
ACTOR_FLATTENED_DIM: Final[int] = (
    OBSERVATION_WINDOW_SIZE * OBSERVATION_WINDOW_SIZE * NUM_CELL_CATEGORIES
)
NUM_ACTIONS: Final[int] = len(DroneAction)


class DecentralizedActor(nn.Module):
    """Maps a drone's 5x5 discrete local observation to unnormalized action logits."""

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError(f"hidden_dim must be a positive int, got {hidden_dim}")

        self.hidden_dim = hidden_dim
        self.network = nn.Sequential(
            nn.Linear(ACTOR_FLATTENED_DIM, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, NUM_ACTIONS),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized action logits for (5, 5) or (batch, 5, 5) observations."""
        if not isinstance(observations, torch.Tensor):
            raise TypeError(
                f"observations must be a torch.Tensor, got {type(observations).__name__}"
            )
        if observations.dtype == torch.bool or observations.is_floating_point():
            raise TypeError(
                f"observations must have an integer dtype, got {observations.dtype}"
            )

        single_input = observations.ndim == 2
        if single_input:
            if observations.shape != (OBSERVATION_WINDOW_SIZE, OBSERVATION_WINDOW_SIZE):
                raise ValueError(
                    f"single observation must have shape "
                    f"({OBSERVATION_WINDOW_SIZE}, {OBSERVATION_WINDOW_SIZE}), "
                    f"got {tuple(observations.shape)}"
                )
            batched = observations.unsqueeze(0)
        elif observations.ndim == 3:
            if (
                observations.shape[0] < 1
                or observations.shape[1:]
                != (OBSERVATION_WINDOW_SIZE, OBSERVATION_WINDOW_SIZE)
            ):
                raise ValueError(
                    f"batched observations must have shape "
                    f"(batch >= 1, {OBSERVATION_WINDOW_SIZE}, {OBSERVATION_WINDOW_SIZE}), "
                    f"got {tuple(observations.shape)}"
                )
            batched = observations
        else:
            raise ValueError(
                f"observations must be 2D or 3D, got {observations.ndim}D"
            )

        min_val = int(batched.min().item())
        max_val = int(batched.max().item())
        if min_val < 0 or max_val >= NUM_CELL_CATEGORIES:
            raise ValueError(
                f"observation cell encodings must be in [0, {NUM_CELL_CATEGORIES - 1}], "
                f"got range [{min_val}, {max_val}]"
            )

        one_hot = F.one_hot(batched.long(), num_classes=NUM_CELL_CATEGORIES).float()
        flattened = one_hot.reshape(batched.shape[0], ACTOR_FLATTENED_DIM)
        logits: torch.Tensor = self.network(flattened)
        return logits.squeeze(0) if single_input else logits

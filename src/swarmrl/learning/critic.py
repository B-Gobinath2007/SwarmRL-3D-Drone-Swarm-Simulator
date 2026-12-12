"""Centralized critic network foundation for SwarmRL MAPPO."""

from typing import Final

import torch
import torch.nn as nn

from swarmrl import MAX_DRONES
from swarmrl.learning.actor import ACTOR_FLATTENED_DIM

# Each of the MAX_DRONES (50) slots has 150 one-hot cell features + 1 active-slot flag.
SLOT_FEATURE_DIM: Final[int] = ACTOR_FLATTENED_DIM + 1
JOINT_STATE_DIM: Final[int] = MAX_DRONES * SLOT_FEATURE_DIM


class CentralizedCritic(nn.Module):
    """Maps a fixed-size joint-state vector to a scalar state-value estimate."""

    def __init__(
        self,
        input_dim: int = JOINT_STATE_DIM,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim < 1:
            raise ValueError(f"input_dim must be a positive int, got {input_dim}")
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
            raise ValueError(f"hidden_dim must be a positive int, got {hidden_dim}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim // 2 if hidden_dim >= 2 else 1),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2 if hidden_dim >= 2 else 1, 1),
        )

    def forward(self, joint_state: torch.Tensor) -> torch.Tensor:
        """Compute scalar value estimates for (input_dim,) or (batch, input_dim) state."""
        if not isinstance(joint_state, torch.Tensor):
            raise TypeError(
                f"joint_state must be a torch.Tensor, got {type(joint_state).__name__}"
            )
        if not joint_state.is_floating_point():
            raise TypeError(
                f"joint_state must have a floating-point dtype, got {joint_state.dtype}"
            )

        single_input = joint_state.ndim == 1
        if single_input:
            if joint_state.shape != (self.input_dim,):
                raise ValueError(
                    f"single joint_state must have shape ({self.input_dim},), "
                    f"got {tuple(joint_state.shape)}"
                )
            batched = joint_state.unsqueeze(0)
        elif joint_state.ndim == 2:
            if joint_state.shape[0] < 1 or joint_state.shape[1] != self.input_dim:
                raise ValueError(
                    f"batched joint_state must have shape "
                    f"(batch >= 1, {self.input_dim}), got {tuple(joint_state.shape)}"
                )
            batched = joint_state
        else:
            raise ValueError(
                f"joint_state must be 1D or 2D, got {joint_state.ndim}D"
            )

        if not bool(torch.isfinite(batched).all().item()):
            raise ValueError("joint_state must contain only finite values")

        values: torch.Tensor = self.network(batched)
        return values.squeeze(0) if single_input else values

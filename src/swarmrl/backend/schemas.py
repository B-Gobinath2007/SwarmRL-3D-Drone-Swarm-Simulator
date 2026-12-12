"""Typed Pydantic schemas for the SwarmRL FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from swarmrl import MAX_DRONES
from swarmrl.domain import DroneAction

MAX_ACTION_ID: int = len(DroneAction) - 1
MAX_SEED: int = (2**63) - 1


class HealthResponse(BaseModel):
    """Service availability response returned by ``GET /health``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok"] = "ok"
    service: str = Field(min_length=1, max_length=64)
    version: str = Field(min_length=1, max_length=32)
    max_drones: int = Field(ge=1, le=MAX_DRONES)


class CellPositionSchema(BaseModel):
    """Validated 2D grid coordinate ``(x, y)`` where ``x`` is column and ``y`` is row."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    x: int = Field(ge=0)
    y: int = Field(ge=0)


ObstaclePositionSchema = CellPositionSchema


class SimulationStartRequest(BaseModel):
    """Validated request body for ``POST /simulation/start``."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    grid_width: int = Field(default=10, ge=1, le=200)
    grid_height: int = Field(default=10, ge=1, le=200)
    num_drones: int = Field(default=4, ge=1, le=MAX_DRONES)
    max_steps: int = Field(default=100, ge=1, le=10000)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)
    obstacles: list[ObstaclePositionSchema] = Field(default_factory=list, max_length=10000)

    @model_validator(mode="after")
    def _check_grid_capacity(self) -> SimulationStartRequest:
        seen: set[tuple[int, int]] = set()
        for pos in self.obstacles:
            if pos.x >= self.grid_width or pos.y >= self.grid_height:
                raise ValueError(
                    f"obstacle ({pos.x}, {pos.y}) is outside grid "
                    f"{self.grid_width}x{self.grid_height}"
                )
            coord = (pos.x, pos.y)
            if coord in seen:
                raise ValueError(f"duplicate obstacle coordinate: {coord}")
            seen.add(coord)

        free_cells = (self.grid_width * self.grid_height) - len(seen)
        if self.num_drones > free_cells:
            raise ValueError(
                f"num_drones ({self.num_drones}) exceeds free grid capacity "
                f"({free_cells})"
            )
        return self


class SimulationResetRequest(BaseModel):
    """Validated request body for ``POST /simulation/reset``."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)


class SimulationStepRequest(BaseModel):
    """Validated request body for ``POST /simulation/step``."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    actions: dict[str, int] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_action_bounds(self) -> SimulationStepRequest:
        for agent_id, action in self.actions.items():
            if not agent_id:
                raise ValueError("agent identifier must not be empty")
            if not 0 <= action <= MAX_ACTION_ID:
                raise ValueError(
                    f"action for {agent_id!r} must be in [0, {MAX_ACTION_ID}], got {action}"
                )
        return self


class DroneStateSchema(BaseModel):
    """Serialized snapshot of one drone's position and status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    drone_id: str
    x: int
    y: int
    status: str


class SimulationStateResponse(BaseModel):
    """Serialized lifecycle and environment state snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lifecycle_state: Literal["idle", "running", "paused", "ended"]
    step_count: int = Field(ge=0)
    max_steps: int | None = None
    grid_width: int | None = None
    grid_height: int | None = None
    obstacle_count: int = Field(default=0, ge=0)
    obstacles: list[ObstaclePositionSchema] = Field(default_factory=list)
    explored_cells: list[CellPositionSchema] = Field(default_factory=list)
    coverage_percentage: float = Field(ge=0.0, le=100.0)
    active_agents: list[str]
    drones: list[DroneStateSchema]
    last_rewards: dict[str, float]
    terminated: bool
    truncated: bool


class WebSocketCommandRequest(BaseModel):
    """Validated client command received over ``WS /ws/simulation``."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    action: Literal["get_state", "ping"]


class SimulationStreamMessage(BaseModel):
    """Typed envelope sent by ``WS /ws/simulation``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["state", "pong", "error"]
    state: SimulationStateResponse | None = None
    detail: str | None = None


class InferenceLoadRequest(BaseModel):
    """Validated request body for ``POST /simulation/inference/load``."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    checkpoint_path: str = Field(min_length=1, max_length=1024)
    expected_metadata: dict[str, str] | None = None


class InferenceStepRequest(BaseModel):
    """Validated request body for ``POST /simulation/inference/step``."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    deterministic: bool = True


class InferenceStatusResponse(BaseModel):
    """Safe inference runner status without exposing host filesystem paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    loaded: bool
    is_trained: bool
    actor_hidden_dim: int | None = None
    checkpoint_loaded: bool

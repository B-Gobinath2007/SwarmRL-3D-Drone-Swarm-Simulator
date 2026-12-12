"""FastAPI backend package for SwarmRL."""

from swarmrl.backend.app import create_app
from swarmrl.backend.controller import (
    LifecycleStateError,
    SimulationController,
    SimulationLifecycleState,
)
from swarmrl.backend.inference import PolicyInferenceRunner
from swarmrl.backend.routes import router
from swarmrl.backend.schemas import (
    CellPositionSchema,
    DroneStateSchema,
    HealthResponse,
    InferenceLoadRequest,
    InferenceStatusResponse,
    InferenceStepRequest,
    ObstaclePositionSchema,
    SimulationResetRequest,
    SimulationStartRequest,
    SimulationStateResponse,
    SimulationStepRequest,
    SimulationStreamMessage,
    WebSocketCommandRequest,
)
from swarmrl.backend.websocket import (
    DEFAULT_ALLOWED_WS_ORIGINS,
    DEFAULT_MAX_WS_CONNECTIONS,
    DEFAULT_MAX_WS_MESSAGE_BYTES,
    WebSocketConnectionManager,
    is_websocket_origin_allowed,
    normalize_origin,
    validate_allowed_origins,
)

__all__ = [
    "CellPositionSchema",
    "DEFAULT_ALLOWED_WS_ORIGINS",
    "DEFAULT_MAX_WS_CONNECTIONS",
    "DEFAULT_MAX_WS_MESSAGE_BYTES",
    "DroneStateSchema",
    "HealthResponse",
    "InferenceLoadRequest",
    "InferenceStatusResponse",
    "InferenceStepRequest",
    "LifecycleStateError",
    "ObstaclePositionSchema",
    "PolicyInferenceRunner",
    "SimulationController",
    "SimulationLifecycleState",
    "SimulationResetRequest",
    "SimulationStartRequest",
    "SimulationStateResponse",
    "SimulationStepRequest",
    "SimulationStreamMessage",
    "WebSocketCommandRequest",
    "WebSocketConnectionManager",
    "create_app",
    "is_websocket_origin_allowed",
    "normalize_origin",
    "router",
    "validate_allowed_origins",
]

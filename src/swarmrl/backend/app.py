"""FastAPI application factory for the SwarmRL backend."""

from __future__ import annotations

import os
from collections.abc import Sequence

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from swarmrl import __version__
from swarmrl.backend.controller import SimulationController
from swarmrl.backend.inference import PolicyInferenceRunner
from swarmrl.backend.routes import router
from swarmrl.backend.websocket import (
    DEFAULT_MAX_WS_CONNECTIONS,
    DEFAULT_MAX_WS_MESSAGE_BYTES,
    WebSocketConnectionManager,
    validate_allowed_origins,
)


def create_app(
    *,
    allowed_origins: Sequence[str] | None = None,
    allow_missing_origin: bool = False,
    max_ws_connections: int = DEFAULT_MAX_WS_CONNECTIONS,
    max_ws_message_bytes: int = DEFAULT_MAX_WS_MESSAGE_BYTES,
    allowed_checkpoint_dir: str | os.PathLike[str] | None = None,
) -> FastAPI:
    """Create and configure the SwarmRL FastAPI application without global sim state."""
    if isinstance(allow_missing_origin, bool) is False:
        raise TypeError(
            "allow_missing_origin must be a bool, "
            f"got {type(allow_missing_origin).__name__}"
        )
    if isinstance(max_ws_message_bytes, bool) or not isinstance(
        max_ws_message_bytes, int
    ):
        raise TypeError(
            "max_ws_message_bytes must be an int, "
            f"got {type(max_ws_message_bytes).__name__}"
        )
    if max_ws_message_bytes < 1:
        raise ValueError(
            f"max_ws_message_bytes must be >= 1, got {max_ws_message_bytes}"
        )
    normalized_origins = validate_allowed_origins(allowed_origins)
    ws_manager = WebSocketConnectionManager(max_connections=max_ws_connections)

    app = FastAPI(
        title="SwarmRL Backend API",
        version=__version__,
        description="Simulation and MAPPO backend service for SwarmRL.",
    )
    app.state.controller = SimulationController()
    app.state.ws_manager = ws_manager
    app.state.inference_runner = PolicyInferenceRunner(
        allowed_checkpoint_dir=allowed_checkpoint_dir
    )
    app.state.allowed_ws_origins = normalized_origins
    app.state.allow_missing_ws_origin = allow_missing_origin
    app.state.max_ws_message_bytes = max_ws_message_bytes
    app.add_middleware(
        CORSMiddleware,
        allow_origins=sorted(normalized_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Accept", "Content-Type"],
    )
    app.include_router(router)
    return app

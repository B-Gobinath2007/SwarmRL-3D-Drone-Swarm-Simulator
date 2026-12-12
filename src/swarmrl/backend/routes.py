"""API route definitions for the SwarmRL FastAPI backend."""

from __future__ import annotations

import json

from fastapi import (
    APIRouter,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from pydantic import ValidationError

from swarmrl import MAX_DRONES, __version__
from swarmrl.backend.controller import LifecycleStateError, SimulationController
from swarmrl.backend.inference import PolicyInferenceRunner
from swarmrl.backend.schemas import (
    HealthResponse,
    InferenceLoadRequest,
    InferenceStatusResponse,
    InferenceStepRequest,
    SimulationResetRequest,
    SimulationStartRequest,
    SimulationStateResponse,
    SimulationStepRequest,
    SimulationStreamMessage,
    WebSocketCommandRequest,
)
from swarmrl.backend.websocket import (
    DEFAULT_ALLOWED_WS_ORIGINS,
    DEFAULT_MAX_WS_MESSAGE_BYTES,
    WebSocketConnectionManager,
    is_websocket_origin_allowed,
)
from swarmrl.domain import GridConfig, GridPosition, ObstacleMap
from swarmrl.env import SimulationConfig

router = APIRouter()


def _get_controller(request: Request) -> SimulationController:
    controller = getattr(request.app.state, "controller", None)
    if not isinstance(controller, SimulationController):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="simulation controller is not initialized",
        )
    return controller


def _get_ws_manager(app: object) -> WebSocketConnectionManager | None:
    state = getattr(app, "state", None)
    manager = getattr(state, "ws_manager", None)
    return manager if isinstance(manager, WebSocketConnectionManager) else None


def _get_inference_runner(request: Request) -> PolicyInferenceRunner:
    runner = getattr(request.app.state, "inference_runner", None)
    if not isinstance(runner, PolicyInferenceRunner):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="inference runner is not initialized",
        )
    return runner


def _build_inference_status(runner: PolicyInferenceRunner) -> InferenceStatusResponse:
    return InferenceStatusResponse(
        loaded=runner.is_loaded,
        is_trained=runner.is_trained,
        actor_hidden_dim=runner.actor_hidden_dim,
        checkpoint_loaded=runner.checkpoint_path is not None,
    )


async def _broadcast_if_configured(
    request: Request,
    state: SimulationStateResponse,
) -> None:
    manager = _get_ws_manager(request.app)
    if manager is not None:
        await manager.broadcast_state(state)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Backend health check",
    tags=["health"],
)
def get_health() -> HealthResponse:
    """Report backend service availability and baseline package metadata."""
    return HealthResponse(
        status="ok",
        service="swarmrl-backend",
        version=__version__,
        max_drones=MAX_DRONES,
    )


@router.get(
    "/simulation/state",
    response_model=SimulationStateResponse,
    summary="Get simulation state",
    tags=["simulation"],
)
def get_simulation_state(request: Request) -> SimulationStateResponse:
    """Return the current lifecycle and environment state snapshot."""
    return _get_controller(request).get_state()


@router.post(
    "/simulation/start",
    response_model=SimulationStateResponse,
    summary="Start simulation",
    tags=["simulation"],
)
async def start_simulation(
    payload: SimulationStartRequest,
    request: Request,
) -> SimulationStateResponse:
    """Initialize and reset a new simulation with validated configuration."""
    controller = _get_controller(request)
    try:
        obstacle_map = (
            ObstacleMap(
                grid_config=GridConfig(width=payload.grid_width, height=payload.grid_height),
                positions=frozenset(
                    GridPosition(x=pos.x, y=pos.y) for pos in payload.obstacles
                ),
            )
            if payload.obstacles
            else None
        )
        sim_cfg = SimulationConfig(
            grid=GridConfig(width=payload.grid_width, height=payload.grid_height),
            num_drones=payload.num_drones,
            max_steps=payload.max_steps,
            obstacles=obstacle_map,
        )
        state = controller.start(sim_cfg, seed=payload.seed)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    await _broadcast_if_configured(request, state)
    return state


@router.post(
    "/simulation/pause",
    response_model=SimulationStateResponse,
    summary="Pause simulation",
    tags=["simulation"],
)
async def pause_simulation(request: Request) -> SimulationStateResponse:
    """Pause the active simulation without altering environment state."""
    controller = _get_controller(request)
    try:
        state = controller.pause()
    except LifecycleStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    await _broadcast_if_configured(request, state)
    return state


@router.post(
    "/simulation/resume",
    response_model=SimulationStateResponse,
    summary="Resume simulation",
    tags=["simulation"],
)
async def resume_simulation(request: Request) -> SimulationStateResponse:
    """Resume a paused simulation."""
    controller = _get_controller(request)
    try:
        state = controller.resume()
    except LifecycleStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    await _broadcast_if_configured(request, state)
    return state


@router.post(
    "/simulation/reset",
    response_model=SimulationStateResponse,
    summary="Reset simulation",
    tags=["simulation"],
)
async def reset_simulation(
    request: Request,
    payload: SimulationResetRequest | None = None,
) -> SimulationStateResponse:
    """Reset the existing simulation to its initial state."""
    controller = _get_controller(request)
    reset_req = payload if payload is not None else SimulationResetRequest()
    try:
        state = controller.reset(seed=reset_req.seed)
    except LifecycleStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    await _broadcast_if_configured(request, state)
    return state


@router.post(
    "/simulation/step",
    response_model=SimulationStateResponse,
    summary="Step simulation",
    tags=["simulation"],
)
async def step_simulation(
    payload: SimulationStepRequest,
    request: Request,
) -> SimulationStateResponse:
    """Advance the running simulation by one explicit action dictionary."""
    controller = _get_controller(request)
    try:
        state = controller.step(payload.actions)
    except LifecycleStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    await _broadcast_if_configured(request, state)
    return state


@router.get(
    "/simulation/inference/status",
    response_model=InferenceStatusResponse,
    summary="Get inference model status",
    tags=["inference"],
)
async def get_inference_status(request: Request) -> InferenceStatusResponse:
    """Report whether an actor model is loaded for inference."""
    return _build_inference_status(_get_inference_runner(request))


@router.post(
    "/simulation/inference/load",
    response_model=InferenceStatusResponse,
    summary="Load actor checkpoint for inference",
    tags=["inference"],
)
async def load_inference_checkpoint(
    payload: InferenceLoadRequest,
    request: Request,
) -> InferenceStatusResponse:
    """Validate and load a safetensors checkpoint into the app inference runner."""
    runner = _get_inference_runner(request)
    try:
        runner.load_from_checkpoint(
            payload.checkpoint_path,
            expected_metadata=payload.expected_metadata,
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="checkpoint file not found",
        ) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="invalid or incompatible checkpoint",
        ) from exc
    return _build_inference_status(runner)


@router.post(
    "/simulation/inference/step",
    response_model=SimulationStateResponse,
    summary="Step simulation using loaded inference actor",
    tags=["inference"],
)
async def step_simulation_with_inference(
    request: Request,
    payload: InferenceStepRequest | None = None,
) -> SimulationStateResponse:
    """Select actions with the loaded actor and advance the running simulation."""
    controller = _get_controller(request)
    runner = _get_inference_runner(request)
    step_req = payload if payload is not None else InferenceStepRequest()

    try:
        observations = controller.get_observations()
    except LifecycleStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    active_agents = controller.get_state().active_agents
    try:
        actions = runner.select_actions(
            observations,
            active_agents,
            deterministic=step_req.deterministic,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    try:
        state = controller.step(actions)
    except LifecycleStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    await _broadcast_if_configured(request, state)
    return state


@router.websocket("/ws/simulation")
async def simulation_websocket(websocket: WebSocket) -> None:
    """Stream simulation state snapshots and handle validated client commands."""
    controller = getattr(websocket.app.state, "controller", None)
    manager = _get_ws_manager(websocket.app)
    if not isinstance(controller, SimulationController) or manager is None:
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
        return

    allowed_origins = getattr(
        websocket.app.state,
        "allowed_ws_origins",
        frozenset(DEFAULT_ALLOWED_WS_ORIGINS),
    )
    allow_missing = bool(
        getattr(websocket.app.state, "allow_missing_ws_origin", False)
    )
    if not is_websocket_origin_allowed(
        websocket.headers.get("origin"),
        allowed_origins=allowed_origins,
        allow_missing_origin=allow_missing,
    ):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    if not await manager.try_connect(websocket):
        await websocket.close(code=status.WS_1013_TRY_AGAIN_LATER)
        return

    max_msg_bytes = int(
        getattr(websocket.app.state, "max_ws_message_bytes", DEFAULT_MAX_WS_MESSAGE_BYTES)
    )
    try:
        await manager.send_state(websocket, controller.get_state())
        while True:
            raw_text = await websocket.receive_text()
            if len(raw_text.encode("utf-8")) > max_msg_bytes:
                size_err = SimulationStreamMessage(
                    type="error",
                    detail="message exceeds maximum allowed size",
                ).model_dump(mode="json")
                await websocket.send_json(size_err)
                continue
            try:
                parsed = json.loads(raw_text)
                command = WebSocketCommandRequest.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError):
                err = SimulationStreamMessage(
                    type="error",
                    detail="invalid websocket command",
                ).model_dump(mode="json")
                await websocket.send_json(err)
                continue

            if command.action == "ping":
                pong = SimulationStreamMessage(type="pong").model_dump(mode="json")
                await websocket.send_json(pong)
            else:
                await manager.send_state(websocket, controller.get_state())
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(websocket)

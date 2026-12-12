"""Unit and integration tests for Day 45 WebSocket connection limits."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from swarmrl.backend import WebSocketConnectionManager, create_app
from swarmrl.backend.schemas import SimulationStateResponse


def test_websocket_connection_limit_rejects_excess_and_frees_on_disconnect() -> None:
    app = create_app(max_ws_connections=2)
    headers = {"Origin": "http://localhost:5173"}

    with TestClient(app) as client:
        with (
            client.websocket_connect("/ws/simulation", headers=headers) as ws1,
            client.websocket_connect("/ws/simulation", headers=headers) as ws2,
        ):
            assert ws1.receive_json()["type"] == "state"
            assert ws2.receive_json()["type"] == "state"
            assert app.state.ws_manager.active_count == 2

            with (
                pytest.raises(WebSocketDisconnect) as exc_info,
                client.websocket_connect("/ws/simulation", headers=headers) as ws3,
            ):
                ws3.receive_json()
            assert exc_info.value.code == 1013
            assert app.state.ws_manager.active_count == 2

        # Both clients disconnected -> capacity is free again
        assert app.state.ws_manager.active_count == 0
        with client.websocket_connect("/ws/simulation", headers=headers) as ws4:
            assert app.state.ws_manager.active_count == 1
            assert ws4.receive_json()["type"] == "state"
        assert app.state.ws_manager.active_count == 0


def test_concurrent_try_connect_cannot_exceed_max_connections() -> None:
    class _FakeSocket:
        async def accept(self) -> None:
            await asyncio.sleep(0)

    async def _run_race() -> tuple[list[bool], int]:
        manager = WebSocketConnectionManager(max_connections=3)
        sockets: list[Any] = [_FakeSocket() for _ in range(10)]
        results = await asyncio.gather(*(manager.try_connect(ws) for ws in sockets))
        return list(results), manager.active_count

    outcomes, active = asyncio.run(_run_race())
    assert sum(1 for ok in outcomes if ok) == 3
    assert active == 3


def test_separate_apps_enforce_independent_limits_and_message_size() -> None:
    app_small = create_app(max_ws_connections=1, max_ws_message_bytes=64)
    app_large = create_app(max_ws_connections=2, max_ws_message_bytes=512)
    headers = {"Origin": "http://localhost:5173"}

    with (
        TestClient(app_small) as c_small,
        TestClient(app_large) as c_large,
        c_small.websocket_connect("/ws/simulation", headers=headers) as ws_s1,
        c_large.websocket_connect("/ws/simulation", headers=headers) as ws_l1,
        c_large.websocket_connect("/ws/simulation", headers=headers) as ws_l2,
    ):
        assert ws_s1.receive_json()["type"] == "state"
        assert ws_l1.receive_json()["type"] == "state"
        assert ws_l2.receive_json()["type"] == "state"
        assert app_small.state.ws_manager.active_count == 1
        assert app_large.state.ws_manager.active_count == 2

        # Oversized message on app_small returns error frame without disconnecting
        ws_s1.send_text('{"action": "ping", "padding": "' + ("x" * 100) + '"}')
        err = ws_s1.receive_json()
        assert err["type"] == "error"
        assert "maximum allowed size" in err["detail"]

        ws_s1.send_text('{"action": "ping"}')
        assert ws_s1.receive_json()["type"] == "pong"


def test_dead_socket_pruned_on_broadcast_and_invalid_limits_rejected() -> None:
    class _DeadSocket:
        async def accept(self) -> None:
            return None

        async def send_json(self, payload: object) -> None:
            raise RuntimeError("broken pipe")

    async def _run_prune() -> int:
        manager = WebSocketConnectionManager(max_connections=2)
        dead_ws: Any = _DeadSocket()
        assert await manager.try_connect(dead_ws) is True
        assert manager.active_count == 1
        dummy_state = SimulationStateResponse(
            lifecycle_state="idle",
            step_count=0,
            coverage_percentage=0.0,
            active_agents=[],
            drones=[],
            last_rewards={},
            terminated=False,
            truncated=False,
        )
        await manager.broadcast_state(dummy_state)
        return manager.active_count

    assert asyncio.run(_run_prune()) == 0

    with pytest.raises(ValueError, match="max_connections"):
        WebSocketConnectionManager(max_connections=0)
    with pytest.raises(TypeError, match="max_connections"):
        WebSocketConnectionManager(max_connections=True)
    with pytest.raises(ValueError, match="max_ws_message_bytes"):
        create_app(max_ws_message_bytes=0)
    with pytest.raises(TypeError, match="max_ws_message_bytes"):
        create_app(max_ws_message_bytes=True)

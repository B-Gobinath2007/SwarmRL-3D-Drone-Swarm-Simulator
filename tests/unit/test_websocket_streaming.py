"""Unit and integration tests for Day 43 WebSocket state streaming protocol."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from swarmrl.backend import create_app


def test_websocket_initial_state_commands_and_cleanup() -> None:
    app = create_app()
    with TestClient(app) as client:
        assert app.state.ws_manager.active_count == 0
        with client.websocket_connect(
            "/ws/simulation",
            headers={"Origin": "http://localhost:5173"},
        ) as ws:
            assert app.state.ws_manager.active_count == 1
            initial = ws.receive_json()
            assert initial["type"] == "state"
            assert initial["state"]["lifecycle_state"] == "idle"

            ws.send_text('{"action": "ping"}')
            pong = ws.receive_json()
            assert pong == {"type": "pong", "state": None, "detail": None}

            ws.send_text('{"action": "get_state"}')
            state_msg = ws.receive_json()
            assert state_msg["type"] == "state"
            assert state_msg["state"]["lifecycle_state"] == "idle"

            ws.send_text("not-json")
            err1 = ws.receive_json()
            assert err1["type"] == "error"
            assert err1["detail"] == "invalid websocket command"

            ws.send_text('{"action": "unknown", "extra": 1}')
            err2 = ws.receive_json()
            assert err2["type"] == "error"
            assert err2["detail"] == "invalid websocket command"

        assert app.state.ws_manager.active_count == 0


def test_websocket_receives_live_broadcasts_on_http_lifecycle_changes() -> None:
    app = create_app()
    with (
        TestClient(app) as client,
        client.websocket_connect(
            "/ws/simulation",
            headers={"Origin": "http://localhost:5173"},
        ) as ws,
    ):
        initial = ws.receive_json()
        assert initial["state"]["lifecycle_state"] == "idle"

        start_resp = client.post(
            "/simulation/start",
            json={
                "grid_width": 5,
                "grid_height": 5,
                "num_drones": 2,
                "max_steps": 5,
                "seed": 4,
            },
        )
        assert start_resp.status_code == 200
        pushed_start = ws.receive_json()
        assert pushed_start["type"] == "state"
        assert pushed_start["state"]["lifecycle_state"] == "running"
        assert pushed_start["state"]["step_count"] == 0

        step_resp = client.post(
            "/simulation/step",
            json={"actions": {"drone_0": 0, "drone_1": 1}},
        )
        assert step_resp.status_code == 200
        pushed_step = ws.receive_json()
        assert pushed_step["type"] == "state"
        assert pushed_step["state"]["step_count"] == 1

        pause_resp = client.post("/simulation/pause")
        assert pause_resp.status_code == 200
        pushed_pause = ws.receive_json()
        assert pushed_pause["state"]["lifecycle_state"] == "paused"


def test_websocket_app_isolation_and_missing_controller_close() -> None:
    app_a = create_app()
    app_b = create_app()
    with (
        TestClient(app_a) as client_a,
        TestClient(app_b) as client_b,
        client_b.websocket_connect(
            "/ws/simulation",
            headers={"Origin": "http://localhost:5173"},
        ) as ws_b,
    ):
        assert ws_b.receive_json()["state"]["lifecycle_state"] == "idle"
        assert (
            client_a.post(
                "/simulation/start",
                json={"grid_width": 5, "grid_height": 5, "num_drones": 2},
            ).status_code
            == 200
        )
        # app_b stays idle; ping confirms no cross-app broadcast was queued
        ws_b.send_text('{"action": "ping"}')
        assert ws_b.receive_json()["type"] == "pong"

    app_broken = create_app()
    del app_broken.state.controller
    with TestClient(app_broken) as client_broken, pytest.raises(WebSocketDisconnect) as exc_info:
        with client_broken.websocket_connect(
            "/ws/simulation",
            headers={"Origin": "http://localhost:5173"},
        ) as ws_broken:
            ws_broken.receive_json()
    assert exc_info.value.code == 1011

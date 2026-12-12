"""Unit and integration tests for Day 44 WebSocket origin validation."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from swarmrl.backend import create_app, normalize_origin


def test_allowed_origin_succeeds_case_insensitively() -> None:
    app = create_app(allowed_origins=["https://Dashboard.Example.com:8443"])
    with (
        TestClient(app) as client,
        client.websocket_connect(
            "/ws/simulation",
            headers={"Origin": "HTTPS://dashboard.example.com:8443"},
        ) as ws,
    ):
        assert app.state.ws_manager.active_count == 1
        msg = ws.receive_json()
        assert msg["type"] == "state"
    assert app.state.ws_manager.active_count == 0


def test_disallowed_missing_and_malformed_origins_rejected_with_1008() -> None:
    app = create_app()
    with TestClient(app) as client:
        for bad_headers in [
            {},  # Missing Origin rejected under default allow_missing_origin=False
            {"Origin": ""},
            {"Origin": "https://evil.example.com"},
            {"Origin": "http://localhost:5173/extra-path"},
            {"Origin": "ftp://localhost:5173"},
            {"Origin": "http://user:pass@localhost:5173"},
            {"Origin": "*"},
        ]:
            with (
                pytest.raises(WebSocketDisconnect) as exc_info,
                client.websocket_connect("/ws/simulation", headers=bad_headers) as ws,
            ):
                ws.receive_json()
            assert exc_info.value.code == 1008
            assert app.state.ws_manager.active_count == 0


def test_allow_missing_origin_policy_and_app_isolation() -> None:
    app_strict = create_app(allowed_origins=["http://localhost:5173"], allow_missing_origin=False)
    app_permissive_missing = create_app(
        allowed_origins=["http://localhost:3000"],
        allow_missing_origin=True,
    )

    with TestClient(app_strict) as client_strict:
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client_strict.websocket_connect("/ws/simulation") as ws,
        ):
            ws.receive_json()
        assert exc_info.value.code == 1008

    with (
        TestClient(app_permissive_missing) as client_open,
        client_open.websocket_connect("/ws/simulation") as ws_open,
    ):
        assert ws_open.receive_json()["type"] == "state"


def test_create_app_rejects_wildcards_and_invalid_origin_config() -> None:
    with pytest.raises(ValueError, match="wildcard"):
        create_app(allowed_origins=["*"])

    with pytest.raises(ValueError, match="wildcard"):
        create_app(allowed_origins=["https://*.example.com"])

    with pytest.raises(ValueError, match="path, query, or fragment"):
        normalize_origin("http://localhost:5173/path")

    with pytest.raises(ValueError, match="scheme"):
        normalize_origin("ws://localhost:5173")

    with pytest.raises(TypeError, match="allow_missing_origin"):
        create_app(allow_missing_origin="yes")  # type: ignore[arg-type]

"""Unit tests for Day 39 FastAPI backend foundation."""

from __future__ import annotations

import importlib
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from swarmrl import MAX_DRONES, __version__
from swarmrl.backend import HealthResponse, create_app


def test_create_app_and_health_endpoint() -> None:
    app = create_app()
    assert isinstance(app, FastAPI)

    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload == {
            "status": "ok",
            "service": "swarmrl-backend",
            "version": __version__,
            "max_drones": MAX_DRONES,
        }

        openapi_resp = client.get("/openapi.json")
        assert openapi_resp.status_code == 200
        openapi = openapi_resp.json()
        assert "/health" in openapi["paths"]
        assert "HealthResponse" in openapi["components"]["schemas"]


def test_health_response_schema_validation() -> None:
    valid = HealthResponse(
        status="ok",
        service="swarmrl-backend",
        version="0.1.0",
        max_drones=50,
    )
    assert valid.status == "ok"

    with pytest.raises(ValidationError):
        HealthResponse(
            status="error",  # type: ignore[arg-type]
            service="swarmrl-backend",
            version="0.1.0",
            max_drones=50,
        )

    with pytest.raises(ValidationError):
        HealthResponse(
            status="ok",
            service="",
            version="0.1.0",
            max_drones=50,
        )

    with pytest.raises(ValidationError):
        HealthResponse(
            status="ok",
            service="swarmrl-backend",
            version="0.1.0",
            max_drones=MAX_DRONES + 1,
        )

    with pytest.raises(ValidationError):
        HealthResponse(
            status="ok",
            service="swarmrl-backend",
            version="0.1.0",
            max_drones=50,
            unexpected="field",  # type: ignore[call-arg]
        )


def test_backend_import_has_no_simulation_or_training_side_effects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from swarmrl.env import swarm_env

    def _forbid_env(*args: object, **kwargs: object) -> None:
        raise AssertionError("SwarmDisasterEnv should not be instantiated on import")

    monkeypatch.setattr(swarm_env, "SwarmDisasterEnv", _forbid_env)

    for mod_name in [
        "swarmrl.backend",
        "swarmrl.backend.app",
        "swarmrl.backend.routes",
        "swarmrl.backend.schemas",
    ]:
        sys.modules.pop(mod_name, None)

    backend_mod = importlib.import_module("swarmrl.backend")
    assert hasattr(backend_mod, "create_app")


def test_cors_allows_configured_origin_and_blocks_disallowed() -> None:
    app = create_app()
    client = TestClient(app)

    allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert allowed.status_code == 200
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert allowed.headers.get("access-control-allow-credentials") is None

    preflight = client.options(
        "/simulation/start",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

    blocked = client.get("/health", headers={"Origin": "http://evil.example"})
    assert blocked.status_code == 200
    assert blocked.headers.get("access-control-allow-origin") is None

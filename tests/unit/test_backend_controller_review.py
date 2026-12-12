"""Regression tests for Day 42 Phase 3 controller review and finalization."""

from __future__ import annotations

from fastapi.testclient import TestClient

from swarmrl.backend import create_app
from swarmrl.backend.schemas import MAX_SEED
from swarmrl.domain import DroneAction


def test_http_ended_episode_recovery_and_deterministic_obstacle_order() -> None:
    app = create_app()
    with TestClient(app) as client:
        start_resp = client.post(
            "/simulation/start",
            json={
                "grid_width": 4,
                "grid_height": 4,
                "num_drones": 2,
                "max_steps": 1,
                "seed": 3,
                "obstacles": [{"x": 2, "y": 1}, {"x": 0, "y": 0}],
            },
        )
        assert start_resp.status_code == 200
        start_data = start_resp.json()
        assert start_data["obstacle_count"] == 2
        assert start_data["obstacles"] == [{"x": 0, "y": 0}, {"x": 2, "y": 1}]

        step_resp = client.post(
            "/simulation/step",
            json={
                "actions": {
                    "drone_0": int(DroneAction.STAY),
                    "drone_1": int(DroneAction.STAY),
                }
            },
        )
        assert step_resp.status_code == 200
        step_data = step_resp.json()
        assert step_data["lifecycle_state"] == "ended"
        assert step_data["truncated"] is True
        assert step_data["active_agents"] == []

        # Further steps or pause in ENDED return 409
        assert (
            client.post(
                "/simulation/step",
                json={"actions": {"drone_0": 0, "drone_1": 0}},
            ).status_code
            == 409
        )
        assert client.post("/simulation/pause").status_code == 409
        assert client.post("/simulation/resume").status_code == 409

        # Reset recovers ENDED -> RUNNING and preserves obstacle config
        reset_resp = client.post("/simulation/reset", json={"seed": 3})
        assert reset_resp.status_code == 200
        reset_data = reset_resp.json()
        assert reset_data["lifecycle_state"] == "running"
        assert reset_data["truncated"] is False
        assert reset_data["step_count"] == 0
        assert reset_data["obstacles"] == [{"x": 0, "y": 0}, {"x": 2, "y": 1}]


def test_seed_upper_bound_and_uninitialized_controller_error() -> None:
    app = create_app()
    with TestClient(app) as client:
        too_large_seed = client.post(
            "/simulation/start",
            json={
                "grid_width": 5,
                "grid_height": 5,
                "num_drones": 2,
                "seed": MAX_SEED + 1,
            },
        )
        assert too_large_seed.status_code == 422

        too_large_reset = client.post(
            "/simulation/reset",
            json={"seed": MAX_SEED + 1},
        )
        assert too_large_reset.status_code == 422

        del app.state.controller
        missing_ctrl = client.get("/simulation/state")
        assert missing_ctrl.status_code == 500
        assert missing_ctrl.json() == {"detail": "simulation controller is not initialized"}

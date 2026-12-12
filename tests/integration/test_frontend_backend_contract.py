"""End-to-end backend contract integration test for frontend consumption (Day 61)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from swarmrl import MAX_DRONES
from swarmrl.backend import create_app
from swarmrl.domain import DroneAction

ALLOWED_HEADERS = {"Origin": "http://localhost:5173"}


def test_fifty_drone_frontend_contract_http_and_websocket_parity() -> None:
    app = create_app()
    with TestClient(app) as client:
        idle = client.get("/simulation/state")
        assert idle.status_code == 200
        idle_body = idle.json()
        assert idle_body["lifecycle_state"] == "idle"
        assert idle_body["explored_cells"] == []
        assert idle_body["obstacles"] == []
        assert idle_body["drones"] == []
        assert idle_body["grid_width"] is None
        assert idle_body["grid_height"] is None

        with client.websocket_connect("/ws/simulation", headers=ALLOWED_HEADERS) as ws:
            ws_init = ws.receive_json()
            assert ws_init == {"type": "state", "state": idle_body, "detail": None}

            # Start 50-drone simulation with deterministic seed and obstacles
            start_resp = client.post(
                "/simulation/start",
                json={
                    "grid_width": 10,
                    "grid_height": 10,
                    "num_drones": MAX_DRONES,
                    "max_steps": 5,
                    "seed": 42,
                    "obstacles": [{"x": 9, "y": 9}, {"x": 0, "y": 0}],
                },
            )
            assert start_resp.status_code == 200
            start_body = start_resp.json()
            ws_start = ws.receive_json()
            assert ws_start == {"type": "state", "state": start_body, "detail": None}

            assert start_body["lifecycle_state"] == "running"
            assert start_body["step_count"] == 0
            assert start_body["grid_width"] == 10
            assert start_body["grid_height"] == 10
            assert start_body["obstacles"] == [{"x": 0, "y": 0}, {"x": 9, "y": 9}]
            assert len(start_body["drones"]) == MAX_DRONES

            seen_ids = set()
            for drone in start_body["drones"]:
                assert drone["drone_id"] not in seen_ids
                seen_ids.add(drone["drone_id"])
                assert 0 <= drone["x"] < 10
                assert 0 <= drone["y"] < 10
                assert drone["status"] in {"active", "collided"}

            # Deterministic (y, x) ordering for explored_cells
            explored_coords = [(c["y"], c["x"]) for c in start_body["explored_cells"]]
            assert explored_coords == sorted(explored_coords)
            assert len(explored_coords) == len(set(explored_coords))

            # Advance one step with explicit valid actions for all active agents
            actions = {agent_id: int(DroneAction.RIGHT) for agent_id in start_body["active_agents"]}
            step_resp = client.post("/simulation/step", json={"actions": actions})
            assert step_resp.status_code == 200
            step_body = step_resp.json()
            ws_step = ws.receive_json()
            assert ws_step == {"type": "state", "state": step_body, "detail": None}
            assert step_body["step_count"] == 1
            assert step_body["coverage_percentage"] >= start_body["coverage_percentage"]
            step_explored = [(c["y"], c["x"]) for c in step_body["explored_cells"]]
            assert step_explored == sorted(step_explored)

            # Pause -> Resume -> Reset cycle preserves WS parity and clears stale state
            pause_resp = client.post("/simulation/pause")
            assert pause_resp.status_code == 200
            pause_body = pause_resp.json()
            assert ws.receive_json() == {"type": "state", "state": pause_body, "detail": None}
            assert pause_body["lifecycle_state"] == "paused"

            resume_resp = client.post("/simulation/resume")
            assert resume_resp.status_code == 200
            resume_body = resume_resp.json()
            assert ws.receive_json() == {"type": "state", "state": resume_body, "detail": None}
            assert resume_body["lifecycle_state"] == "running"

            reset_resp = client.post("/simulation/reset", json={"seed": 42})
            assert reset_resp.status_code == 200
            reset_body = reset_resp.json()
            assert ws.receive_json() == {"type": "state", "state": reset_body, "detail": None}
            assert reset_body["step_count"] == 0
            assert reset_body["lifecycle_state"] == "running"
            assert reset_body["drones"] == start_body["drones"]
            assert reset_body["explored_cells"] == start_body["explored_cells"]

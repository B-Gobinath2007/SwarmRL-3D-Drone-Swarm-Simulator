"""End-to-end API, inference, and WebSocket integration tests (Day 47)."""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from swarmrl import MAX_DRONES, __version__
from swarmrl.backend import create_app
from swarmrl.domain import DroneAction
from swarmrl.learning import CentralizedCritic, DecentralizedActor, save_checkpoint

ALLOWED_HEADERS = {"Origin": "http://localhost:5173"}


def test_end_to_end_http_websocket_and_inference_workflow(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    ckpt_file = ckpt_dir / "policy.safetensors"
    torch.manual_seed(21)
    save_checkpoint(
        ckpt_file,
        DecentralizedActor(hidden_dim=12),
        CentralizedCritic(hidden_dim=16),
        metadata={"tag": "integration"},
    )

    app = create_app(allowed_checkpoint_dir=ckpt_dir)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "service": "swarmrl-backend",
            "version": __version__,
            "max_drones": MAX_DRONES,
        }
        assert client.get("/simulation/state").json()["lifecycle_state"] == "idle"
        assert client.get("/simulation/inference/status").json()["loaded"] is False

        with client.websocket_connect("/ws/simulation", headers=ALLOWED_HEADERS) as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "state"
            assert init_msg["state"]["lifecycle_state"] == "idle"

            # Start simulation with obstacles and max_steps=3
            start_resp = client.post(
                "/simulation/start",
                json={
                    "grid_width": 5,
                    "grid_height": 5,
                    "num_drones": 2,
                    "max_steps": 3,
                    "seed": 7,
                    "obstacles": [{"x": 4, "y": 4}, {"x": 0, "y": 0}],
                },
            )
            assert start_resp.status_code == 200
            ws_start = ws.receive_json()
            assert ws_start["type"] == "state"
            assert ws_start["state"]["lifecycle_state"] == "running"
            assert ws_start["state"]["obstacles"] == [{"x": 0, "y": 0}, {"x": 4, "y": 4}]

            # Load checkpoint and step via inference
            load_resp = client.post(
                "/simulation/inference/load",
                json={
                    "checkpoint_path": "policy.safetensors",
                    "expected_metadata": {"tag": "integration"},
                },
            )
            assert load_resp.status_code == 200
            assert load_resp.json() == {
                "loaded": True,
                "is_trained": True,
                "actor_hidden_dim": 12,
                "checkpoint_loaded": True,
            }

            inf_step1 = client.post(
                "/simulation/inference/step",
                json={"deterministic": True},
            )
            assert inf_step1.status_code == 200
            assert inf_step1.json()["step_count"] == 1
            assert ws.receive_json()["state"]["step_count"] == 1

            # Pause blocks inference step with 409 and preserves step_count=1
            assert client.post("/simulation/pause").status_code == 200
            assert ws.receive_json()["state"]["lifecycle_state"] == "paused"
            assert client.post("/simulation/inference/step").status_code == 409
            assert client.get("/simulation/state").json()["step_count"] == 1

            # Resume -> manual step -> inference step -> reaches max_steps=3 (ENDED)
            assert client.post("/simulation/resume").status_code == 200
            assert ws.receive_json()["state"]["lifecycle_state"] == "running"

            step2 = client.post(
                "/simulation/step",
                json={
                    "actions": {
                        "drone_0": int(DroneAction.STAY),
                        "drone_1": int(DroneAction.STAY),
                    }
                },
            )
            assert step2.status_code == 200
            assert ws.receive_json()["state"]["step_count"] == 2

            step3 = client.post("/simulation/inference/step")
            assert step3.status_code == 200
            assert step3.json()["lifecycle_state"] == "ended"
            assert step3.json()["truncated"] is True
            ws_ended = ws.receive_json()
            assert ws_ended["state"]["lifecycle_state"] == "ended"
            assert ws_ended["state"]["truncated"] is True

            # Reset recovers ENDED -> RUNNING and preserves obstacles
            reset_resp = client.post("/simulation/reset", json={"seed": 7})
            assert reset_resp.status_code == 200
            ws_reset = ws.receive_json()
            assert ws_reset["state"]["lifecycle_state"] == "running"
            assert ws_reset["state"]["step_count"] == 0
            assert ws_reset["state"]["obstacles"] == [{"x": 0, "y": 0}, {"x": 4, "y": 4}]

            # WebSocket commands & malformed message handling
            ws.send_text('{"action": "ping"}')
            assert ws.receive_json()["type"] == "pong"
            ws.send_text('{"action": "get_state"}')
            assert ws.receive_json()["state"]["lifecycle_state"] == "running"
            ws.send_text("{bad-json")
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["detail"] == "invalid websocket command"


def test_integration_error_responses_hide_host_paths_and_tracebacks(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "secure_ckpts"
    ckpt_dir.mkdir()
    corrupt = ckpt_dir / "corrupt.safetensors"
    corrupt.write_bytes(b"not-a-valid-safetensors")

    outside = tmp_path / "outside.safetensors"
    save_checkpoint(outside, DecentralizedActor(hidden_dim=8), CentralizedCritic(hidden_dim=8))

    app = create_app(allowed_checkpoint_dir=ckpt_dir)
    host_marker = str(tmp_path)

    with TestClient(app) as client:
        missing_resp = client.post(
            "/simulation/inference/load",
            json={"checkpoint_path": "missing.safetensors"},
        )
        assert missing_resp.status_code == 404
        assert host_marker not in missing_resp.text
        assert "Traceback" not in missing_resp.text

        corrupt_resp = client.post(
            "/simulation/inference/load",
            json={"checkpoint_path": "corrupt.safetensors"},
        )
        assert corrupt_resp.status_code == 422
        assert corrupt_resp.json() == {"detail": "invalid or incompatible checkpoint"}
        assert host_marker not in corrupt_resp.text
        assert "Traceback" not in corrupt_resp.text

        traversal_resp = client.post(
            "/simulation/inference/load",
            json={"checkpoint_path": "../outside.safetensors"},
        )
        assert traversal_resp.status_code == 422
        assert host_marker not in traversal_resp.text
        assert "Traceback" not in traversal_resp.text


def test_integration_multi_client_broadcast_and_app_isolation(tmp_path: Path) -> None:
    app_a = create_app(allowed_checkpoint_dir=tmp_path, max_ws_connections=4)
    app_b = create_app(allowed_checkpoint_dir=tmp_path, max_ws_connections=4)

    with (
        TestClient(app_a) as client_a,
        TestClient(app_b) as client_b,
        client_a.websocket_connect("/ws/simulation", headers=ALLOWED_HEADERS) as ws_a1,
        client_a.websocket_connect("/ws/simulation", headers=ALLOWED_HEADERS) as ws_a2,
        client_b.websocket_connect("/ws/simulation", headers=ALLOWED_HEADERS) as ws_b1,
    ):
        assert ws_a1.receive_json()["state"]["lifecycle_state"] == "idle"
        assert ws_a2.receive_json()["state"]["lifecycle_state"] == "idle"
        assert ws_b1.receive_json()["state"]["lifecycle_state"] == "idle"

        assert (
            client_a.post(
                "/simulation/start",
                json={"grid_width": 5, "grid_height": 5, "num_drones": 2, "seed": 1},
            ).status_code
            == 200
        )

        # Both clients on app_a receive the broadcast; app_b stays isolated in idle
        assert ws_a1.receive_json()["state"]["lifecycle_state"] == "running"
        assert ws_a2.receive_json()["state"]["lifecycle_state"] == "running"
        assert client_b.get("/simulation/state").json()["lifecycle_state"] == "idle"
        ws_b1.send_text('{"action": "ping"}')
        assert ws_b1.receive_json()["type"] == "pong"

"""Negative security and input-rejection tests for SwarmRL backend (Day 48)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.torch import save_file
from starlette.websockets import WebSocketDisconnect

from swarmrl.backend import PolicyInferenceRunner, create_app
from swarmrl.backend.schemas import MAX_SEED
from swarmrl.learning import (
    CHECKPOINT_FORMAT_NAME,
    CHECKPOINT_FORMAT_VERSION,
    CentralizedCritic,
    DecentralizedActor,
    save_checkpoint,
)

ALLOWED_ORIGIN = {"Origin": "http://localhost:5173"}


@pytest.mark.parametrize(
    "payload",
    [
        {"grid_width": 0, "grid_height": 5, "num_drones": 1},
        {"grid_width": 201, "grid_height": 5, "num_drones": 1},
        {"grid_width": 5, "grid_height": 0, "num_drones": 1},
        {"grid_width": 5, "grid_height": 201, "num_drones": 1},
        {"grid_width": 5, "grid_height": 5, "num_drones": 0},
        {"grid_width": 10, "grid_height": 10, "num_drones": 51},
        {"grid_width": 5, "grid_height": 5, "num_drones": True},
        {"grid_width": 5, "grid_height": 5, "num_drones": 2, "max_steps": 0},
        {"grid_width": 5, "grid_height": 5, "num_drones": 2, "max_steps": 10001},
        {"grid_width": 5, "grid_height": 5, "num_drones": 2, "seed": -1},
        {"grid_width": 5, "grid_height": 5, "num_drones": 2, "seed": MAX_SEED + 1},
        {"grid_width": 5, "grid_height": 5, "num_drones": 2, "seed": True},
        {"grid_width": 5, "grid_height": 5, "num_drones": 2, "unexpected": "x"},
        {
            "grid_width": 3,
            "grid_height": 3,
            "num_drones": 1,
            "obstacles": [{"x": -1, "y": 0}],
        },
        {
            "grid_width": 3,
            "grid_height": 3,
            "num_drones": 1,
            "obstacles": [{"x": 3, "y": 0}],
        },
        {
            "grid_width": 3,
            "grid_height": 3,
            "num_drones": 1,
            "obstacles": [{"x": 1, "y": 1}, {"x": 1, "y": 1}],
        },
        {
            "grid_width": 2,
            "grid_height": 2,
            "num_drones": 3,
            "obstacles": [{"x": 0, "y": 0}, {"x": 1, "y": 1}],
        },
    ],
)
def test_start_rejects_hostile_and_out_of_bounds_inputs_without_mutating_state(
    payload: dict[str, Any],
) -> None:
    app = create_app()
    with TestClient(app) as client:
        ok = client.post(
            "/simulation/start",
            json={"grid_width": 5, "grid_height": 5, "num_drones": 2, "seed": 4},
        )
        assert ok.status_code == 200
        baseline_state = client.get("/simulation/state").json()

        bad = client.post("/simulation/start", json=payload)
        assert bad.status_code == 422
        assert "Traceback" not in bad.text
        assert client.get("/simulation/state").json() == baseline_state


def test_malformed_json_and_invalid_step_actions_preserve_state() -> None:
    app = create_app()
    with TestClient(app) as client:
        malformed = client.post(
            "/simulation/start",
            content=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        assert malformed.status_code == 422
        assert client.get("/simulation/state").json()["lifecycle_state"] == "idle"

        assert (
            client.post(
                "/simulation/start",
                json={"grid_width": 5, "grid_height": 5, "num_drones": 2, "seed": 2},
            ).status_code
            == 200
        )
        before = client.get("/simulation/state").json()

        for bad_step in [
            {"actions": {}},
            {"actions": {"": 0, "drone_1": 0}},
            {"actions": {"drone_0": -1, "drone_1": 0}},
            {"actions": {"drone_0": 5, "drone_1": 0}},
            {"actions": {"drone_0": True, "drone_1": 0}},
            {"actions": {"drone_0": "0", "drone_1": 0}},
            {"actions": {"drone_0": 0, "unknown_drone": 0}},
            {"actions": {"drone_0": 0, "drone_1": 0}, "extra": 1},
        ]:
            resp = client.post("/simulation/step", json=bad_step)
            assert resp.status_code == 422
            assert "Traceback" not in resp.text
            assert client.get("/simulation/state").json() == before


def test_checkpoint_security_path_traversal_and_atomic_preservation(
    tmp_path: Path,
) -> None:
    allowed_dir = tmp_path / "allowed"
    sub_dir = allowed_dir / "nested"
    sub_dir.mkdir(parents=True)

    valid_ckpt = allowed_dir / "valid.safetensors"
    actor = DecentralizedActor(hidden_dim=10)
    critic = CentralizedCritic(hidden_dim=12)
    save_checkpoint(valid_ckpt, actor, critic, metadata={"env": "safe"})

    outside_ckpt = tmp_path / "outside.safetensors"
    save_checkpoint(outside_ckpt, actor, critic)

    corrupt_ckpt = allowed_dir / "corrupt.safetensors"
    corrupt_ckpt.write_bytes(b"bad-header")

    nan_ckpt = allowed_dir / "nan_weights.safetensors"
    tensors = {
        **{f"actor.{k}": v.detach().cpu().clone() for k, v in actor.state_dict().items()},
        **{f"critic.{k}": v.detach().cpu().clone() for k, v in critic.state_dict().items()},
    }
    first_actor_key = next(k for k in tensors if k.startswith("actor."))
    tensors[first_actor_key].view(-1)[0] = float("nan")
    save_file(
        tensors,
        str(nan_ckpt),
        metadata={
            "format": CHECKPOINT_FORMAT_NAME,
            "version": CHECKPOINT_FORMAT_VERSION,
            "actor_class": "DecentralizedActor",
            "actor_hidden_dim": "10",
            "critic_class": "CentralizedCritic",
            "critic_input_dim": str(critic.input_dim),
            "critic_hidden_dim": "12",
        },
    )

    app = create_app(allowed_checkpoint_dir=allowed_dir)
    host_marker = str(tmp_path)
    with TestClient(app) as client:
        # Load valid checkpoint first
        assert (
            client.post(
                "/simulation/inference/load",
                json={"checkpoint_path": "valid.safetensors"},
            ).status_code
            == 200
        )
        valid_status = client.get("/simulation/inference/status").json()

        for bad_path in [
            "",
            "   ",
            "../outside.safetensors",
            "nested/../../outside.safetensors",
            str(outside_ckpt),
            "nested",  # directory, not file
            "corrupt.safetensors",
            "nan_weights.safetensors",
        ]:
            resp = client.post(
                "/simulation/inference/load",
                json={"checkpoint_path": bad_path},
            )
            assert resp.status_code == 422
            assert host_marker not in resp.text
            assert "Traceback" not in resp.text
            assert client.get("/simulation/inference/status").json() == valid_status

        missing = client.post(
            "/simulation/inference/load",
            json={"checkpoint_path": "missing.safetensors"},
        )
        assert missing.status_code == 404
        assert host_marker not in missing.text
        assert client.get("/simulation/inference/status").json() == valid_status


def test_inference_runner_rejects_malformed_observations() -> None:
    runner = PolicyInferenceRunner(DecentralizedActor(hidden_dim=8), is_trained=False)
    with pytest.raises(ValueError, match="range"):
        runner.select_actions(
            {"drone_0": np.full((5, 5), 99, dtype=np.int32)},
            ["drone_0"],
        )
    with pytest.raises(ValueError, match="shape"):
        runner.select_actions(
            {"drone_0": np.zeros((3, 5), dtype=np.int32)},
            ["drone_0"],
        )
    with pytest.raises(ValueError, match="missing active agents"):
        runner.select_actions({}, ["drone_0"])


@pytest.mark.parametrize(
    "bad_headers",
    [
        {},
        {"Origin": ""},
        {"Origin": "   "},
        {"Origin": "https://evil.example"},
        {"Origin": "http://localhost:5173/admin"},
        {"Origin": "http://localhost:5173?x=1"},
        {"Origin": "http://user:pass@localhost:5173"},
        {"Origin": "ws://localhost:5173"},
        {"Origin": "*"},
    ],
)
def test_websocket_rejects_untrusted_or_malformed_origins(
    bad_headers: dict[str, str],
) -> None:
    app = create_app()
    with TestClient(app) as client:
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/ws/simulation", headers=bad_headers) as ws,
        ):
            ws.receive_json()
        assert exc_info.value.code == 1008
        assert app.state.ws_manager.active_count == 0


def test_websocket_rejects_oversized_and_hostile_commands_without_state_leak() -> None:
    app = create_app(max_ws_connections=1, max_ws_message_bytes=64)
    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/simulation", headers=ALLOWED_ORIGIN) as ws,
    ):
        assert ws.receive_json()["type"] == "state"

        # Second client blocked with 1013
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/ws/simulation", headers=ALLOWED_ORIGIN) as ws2,
        ):
            ws2.receive_json()
        assert exc_info.value.code == 1013
        assert app.state.ws_manager.active_count == 1

        # Oversized payload rejected cleanly
        ws.send_text('{"action": "ping", "pad": "' + ("a" * 128) + '"}')
        err_size = ws.receive_json()
        assert err_size == {
            "type": "error",
            "state": None,
            "detail": "message exceeds maximum allowed size",
        }

        # Unsupported command rejected cleanly
        ws.send_text('{"action": "step"}')
        err_cmd = ws.receive_json()
        assert err_cmd == {
            "type": "error",
            "state": None,
            "detail": "invalid websocket command",
        }

        # Connection still healthy
        ws.send_text('{"action": "ping"}')
        assert ws.receive_json()["type"] == "pong"
    assert app.state.ws_manager.active_count == 0

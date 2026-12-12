"""Security regression tests for Day 49 WebSocket byte limits and state integrity."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient

from swarmrl.backend import WebSocketConnectionManager, create_app
from swarmrl.learning import CentralizedCritic, DecentralizedActor, save_checkpoint

ALLOWED_ORIGIN = {"Origin": "http://localhost:5173"}


def test_websocket_message_size_exact_utf8_byte_boundary_and_multibyte_unicode() -> None:
    exact_ping = '{"action": "ping"}'
    exact_bytes = len(exact_ping.encode("utf-8"))
    assert exact_bytes == 18

    app = create_app(max_ws_message_bytes=exact_bytes)
    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/simulation", headers=ALLOWED_ORIGIN) as ws,
    ):
        assert ws.receive_json()["type"] == "state"

        # Exactly at byte limit (18 bytes) succeeds
        ws.send_text(exact_ping)
        assert ws.receive_json()["type"] == "pong"

        # One byte over limit (19 bytes) rejected
        over_one = '{"action": "ping"} '
        assert len(over_one.encode("utf-8")) == exact_bytes + 1
        ws.send_text(over_one)
        err1 = ws.receive_json()
        assert err1 == {
            "type": "error",
            "state": None,
            "detail": "message exceeds maximum allowed size",
        }

        # Multibyte Unicode: 11 chars (< 18 chars) but 20 UTF-8 bytes (> 18 bytes)
        unicode_msg = '{"a":"🚀🚀🚀"}'
        assert len(unicode_msg) < exact_bytes
        assert len(unicode_msg.encode("utf-8")) > exact_bytes
        ws.send_text(unicode_msg)
        err2 = ws.receive_json()
        assert err2 == {
            "type": "error",
            "state": None,
            "detail": "message exceeds maximum allowed size",
        }

        # Repeated invalid messages (<= 18 bytes) keep connection alive and healthy
        for bad in ["not-json", '{"action":"bad"}', '{"action":123}']:
            ws.send_text(bad)
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["detail"] == "invalid websocket command"

        ws.send_text(exact_ping)
        assert ws.receive_json()["type"] == "pong"
    assert app.state.ws_manager.active_count == 0


def test_try_connect_releases_reservation_when_accept_fails() -> None:
    class _FailingAcceptSocket:
        async def accept(self) -> None:
            raise RuntimeError("handshake aborted")

    class _OkSocket:
        async def accept(self) -> None:
            return None

    async def _run() -> tuple[int, bool, int]:
        manager = WebSocketConnectionManager(max_connections=1)
        bad_ws: Any = _FailingAcceptSocket()
        with pytest.raises(RuntimeError, match="handshake aborted"):
            await manager.try_connect(bad_ws)
        count_after_fail = manager.active_count
        ok_ws: Any = _OkSocket()
        accepted = await manager.try_connect(ok_ws)
        return count_after_fail, accepted, manager.active_count

    after_fail, accepted, final_count = asyncio.run(_run())
    assert after_fail == 0
    assert accepted is True
    assert final_count == 1


def test_failed_checkpoint_reload_and_invalid_inference_preserve_app_isolation(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    ckpt_v1 = ckpt_dir / "v1.safetensors"
    torch.manual_seed(3)
    save_checkpoint(
        ckpt_v1,
        DecentralizedActor(hidden_dim=8),
        CentralizedCritic(hidden_dim=8),
        metadata={"ver": "1"},
    )

    app_a = create_app(allowed_checkpoint_dir=ckpt_dir, max_ws_connections=2)
    app_b = create_app(allowed_checkpoint_dir=ckpt_dir, max_ws_connections=2)

    with TestClient(app_a) as c_a, TestClient(app_b) as c_b:
        assert (
            c_a.post(
                "/simulation/inference/load",
                json={"checkpoint_path": "v1.safetensors", "expected_metadata": {"ver": "1"}},
            ).status_code
            == 200
        )
        status_before = c_a.get("/simulation/inference/status").json()

        # Reload with mismatched expected_metadata fails (422) and preserves v1 model
        bad_reload = c_a.post(
            "/simulation/inference/load",
            json={"checkpoint_path": "v1.safetensors", "expected_metadata": {"ver": "2"}},
        )
        assert bad_reload.status_code == 422
        assert bad_reload.json() == {"detail": "invalid or incompatible checkpoint"}
        assert str(tmp_path) not in bad_reload.text
        assert c_a.get("/simulation/inference/status").json() == status_before

        # app_b stays unloaded
        assert c_b.get("/simulation/inference/status").json()["loaded"] is False
        assert c_b.post("/simulation/inference/step").status_code == 409

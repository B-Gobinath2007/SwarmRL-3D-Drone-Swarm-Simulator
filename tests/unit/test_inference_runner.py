"""Unit and integration tests for Day 46 inference runner integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from swarmrl.backend import PolicyInferenceRunner, create_app
from swarmrl.learning import (
    CentralizedCritic,
    DecentralizedActor,
    save_checkpoint,
)


def _clone_params(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def test_policy_inference_runner_deterministic_no_grad_and_validation() -> None:
    torch.manual_seed(11)
    actor = DecentralizedActor(hidden_dim=16)
    actor.train(True)
    params_before = _clone_params(actor)

    runner = PolicyInferenceRunner(actor, is_trained=False)
    assert runner.is_loaded is True
    assert runner.is_trained is False
    assert runner.actor_hidden_dim == 16

    obs = {
        "drone_0": np.zeros((5, 5), dtype=np.int32),
        "drone_1": np.ones((5, 5), dtype=np.int32),
    }
    act_a = runner.select_actions(obs, ["drone_0", "drone_1"], deterministic=True)
    act_b = runner.select_actions(obs, ["drone_0", "drone_1"], deterministic=True)
    assert act_a == act_b
    assert set(act_a.keys()) == {"drone_0", "drone_1"}
    assert all(0 <= v < 5 for v in act_a.values())
    assert actor.training is True

    for p0, p1 in zip(params_before, actor.parameters(), strict=True):
        assert torch.equal(p0, p1)
        assert p1.grad is None

    with pytest.raises(ValueError, match="missing active agents"):
        runner.select_actions({"drone_0": obs["drone_0"]}, ["drone_0", "drone_1"])

    with pytest.raises(ValueError, match="shape"):
        runner.select_actions(
            {"drone_0": np.zeros((4, 4), dtype=np.int32)},
            ["drone_0"],
        )


def test_policy_inference_runner_checkpoint_loading_and_path_traversal(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    ckpt_path = ckpt_dir / "policy.safetensors"

    torch.manual_seed(5)
    actor_src = DecentralizedActor(hidden_dim=12)
    critic_src = CentralizedCritic(hidden_dim=16)
    save_checkpoint(ckpt_path, actor_src, critic_src, metadata={"run": "day46"})

    runner = PolicyInferenceRunner(allowed_checkpoint_dir=ckpt_dir)
    assert runner.is_loaded is False

    with pytest.raises(RuntimeError, match="no actor model loaded"):
        runner.select_actions({}, ["drone_0"])

    # Path traversal outside allowed_checkpoint_dir rejected
    outside = tmp_path / "outside.safetensors"
    save_checkpoint(outside, actor_src, critic_src)
    with pytest.raises(ValueError, match="escapes allowed checkpoint directory"):
        runner.load_from_checkpoint("../outside.safetensors")
    assert runner.is_loaded is False

    # Valid load succeeds
    meta = runner.load_from_checkpoint("policy.safetensors", expected_metadata={"run": "day46"})
    assert meta["run"] == "day46"
    assert runner.is_loaded is True
    assert runner.is_trained is True
    assert runner.actor_hidden_dim == 12

    # Failed subsequent load preserves existing valid actor
    corrupt = ckpt_dir / "corrupt.safetensors"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="failed to read"):
        runner.load_from_checkpoint("corrupt.safetensors")
    assert runner.is_loaded is True
    assert runner.actor_hidden_dim == 12


def test_http_inference_endpoints_websocket_broadcast_and_app_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt_path = tmp_path / "model.safetensors"
    torch.manual_seed(7)
    save_checkpoint(
        ckpt_path,
        DecentralizedActor(hidden_dim=8),
        CentralizedCritic(hidden_dim=8),
    )

    app_a = create_app(allowed_checkpoint_dir=tmp_path)
    app_b = create_app(allowed_checkpoint_dir=tmp_path)
    headers = {"Origin": "http://localhost:5173"}

    with (
        TestClient(app_a) as client_a,
        TestClient(app_b) as client_b,
        client_a.websocket_connect("/ws/simulation", headers=headers) as ws_a,
    ):
        assert ws_a.receive_json()["state"]["lifecycle_state"] == "idle"

        # Status before loading
        status0 = client_a.get("/simulation/inference/status")
        assert status0.status_code == 200
        assert status0.json() == {
            "loaded": False,
            "is_trained": False,
            "actor_hidden_dim": None,
            "checkpoint_loaded": False,
        }

        # Start simulation, but stepping with inference before loading returns 409
        assert (
            client_a.post(
                "/simulation/start",
                json={"grid_width": 5, "grid_height": 5, "num_drones": 2, "seed": 4},
            ).status_code
            == 200
        )
        assert ws_a.receive_json()["state"]["lifecycle_state"] == "running"
        assert client_a.post("/simulation/inference/step").status_code == 409

        # Missing checkpoint returns 404
        assert (
            client_a.post(
                "/simulation/inference/load",
                json={"checkpoint_path": "does_not_exist.safetensors"},
            ).status_code
            == 404
        )

        # Load valid checkpoint -> 200, app_b stays unloaded
        load_resp = client_a.post(
            "/simulation/inference/load",
            json={"checkpoint_path": "model.safetensors"},
        )
        assert load_resp.status_code == 200
        assert load_resp.json() == {
            "loaded": True,
            "is_trained": True,
            "actor_hidden_dim": 8,
            "checkpoint_loaded": True,
        }
        assert client_b.get("/simulation/inference/status").json()["loaded"] is False

        # Step via inference -> 200 and live WebSocket broadcast received
        step_resp = client_a.post(
            "/simulation/inference/step",
            json={"deterministic": True},
        )
        assert step_resp.status_code == 200
        assert step_resp.json()["step_count"] == 1
        pushed = ws_a.receive_json()
        assert pushed["type"] == "state"
        assert pushed["state"]["step_count"] == 1

        # Inference failure does not corrupt controller step_count
        def _boom(*args: object, **kwargs: object) -> dict[str, int]:
            raise ValueError("simulated inference error")

        monkeypatch.setattr(app_a.state.inference_runner, "select_actions", _boom)
        fail_step = client_a.post("/simulation/inference/step")
        assert fail_step.status_code == 422
        assert client_a.get("/simulation/state").json()["step_count"] == 1

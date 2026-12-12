"""Unit and API tests for Day 40 simulation lifecycle controller."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from swarmrl.backend import (
    LifecycleStateError,
    SimulationController,
    SimulationLifecycleState,
    create_app,
)
from swarmrl.domain import DroneAction, GridConfig
from swarmrl.env import SimulationConfig


def test_controller_lifecycle_transitions_pause_resume_and_deterministic_reset() -> None:
    controller = SimulationController()
    assert controller.lifecycle_state is SimulationLifecycleState.IDLE

    idle_state = controller.get_state()
    assert idle_state.lifecycle_state == "idle"
    assert idle_state.step_count == 0
    assert idle_state.active_agents == []

    with pytest.raises(LifecycleStateError):
        controller.pause()
    with pytest.raises(LifecycleStateError):
        controller.resume()
    with pytest.raises(LifecycleStateError):
        controller.reset()
    with pytest.raises(LifecycleStateError):
        controller.step({"drone_0": 0})

    cfg = SimulationConfig(grid=GridConfig(width=6, height=6), num_drones=2, max_steps=10)
    started = controller.start(cfg, seed=12)
    assert controller.lifecycle_state is SimulationLifecycleState.RUNNING
    assert started.lifecycle_state == "running"
    assert started.step_count == 0
    assert started.active_agents == ["drone_0", "drone_1"]
    initial_drones = list(started.drones)

    stepped = controller.step(
        {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)}
    )
    assert stepped.step_count == 1
    assert set(stepped.last_rewards.keys()) == {"drone_0", "drone_1"}

    paused = controller.pause()
    assert controller.lifecycle_state is SimulationLifecycleState.PAUSED
    assert paused.lifecycle_state == "paused"
    assert paused.step_count == 1

    with pytest.raises(LifecycleStateError):
        controller.step({"drone_0": 0, "drone_1": 0})
    with pytest.raises(LifecycleStateError):
        controller.pause()

    resumed = controller.resume()
    assert controller.lifecycle_state is SimulationLifecycleState.RUNNING
    assert resumed.step_count == 1

    reset_state = controller.reset(seed=12)
    assert controller.lifecycle_state is SimulationLifecycleState.RUNNING
    assert reset_state.step_count == 0
    assert reset_state.last_rewards == {}
    assert reset_state.drones == initial_drones


def test_controller_termination_and_truncation_end_episode() -> None:
    # Termination via collision on 4x1 grid
    term_ctrl = SimulationController()
    term_cfg = SimulationConfig(grid=GridConfig(width=4, height=1), num_drones=2, max_steps=10)
    term_ctrl.start(term_cfg, seed=3)
    term_ctrl.step({"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)})
    ended_term = term_ctrl.step(
        {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)}
    )
    assert term_ctrl.lifecycle_state is SimulationLifecycleState.ENDED
    assert ended_term.terminated is True
    assert ended_term.truncated is False
    assert ended_term.active_agents == []

    with pytest.raises(LifecycleStateError):
        term_ctrl.step({"drone_0": 0, "drone_1": 0})
    with pytest.raises(LifecycleStateError):
        term_ctrl.pause()

    # Truncation via max_steps=1
    trunc_ctrl = SimulationController()
    trunc_cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=1)
    trunc_ctrl.start(trunc_cfg, seed=1)
    ended_trunc = trunc_ctrl.step(
        {"drone_0": int(DroneAction.STAY), "drone_1": int(DroneAction.STAY)}
    )
    assert trunc_ctrl.lifecycle_state is SimulationLifecycleState.ENDED
    assert ended_trunc.terminated is False
    assert ended_trunc.truncated is True
    assert ended_trunc.active_agents == []

    # Reset from ENDED returns to RUNNING
    restarted = trunc_ctrl.reset(seed=1)
    assert trunc_ctrl.lifecycle_state is SimulationLifecycleState.RUNNING
    assert restarted.terminated is False
    assert restarted.truncated is False
    assert restarted.step_count == 0


def test_controller_rejects_invalid_actions() -> None:
    ctrl = SimulationController()
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=5)
    ctrl.start(cfg, seed=0)

    with pytest.raises(ValueError, match="missing"):
        ctrl.step({"drone_0": 0})
    with pytest.raises(ValueError, match="unexpected"):
        ctrl.step({"drone_0": 0, "drone_1": 0, "drone_2": 0})
    with pytest.raises(TypeError, match="int"):
        ctrl.step({"drone_0": True, "drone_1": 0})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="in \\[0, 4\\]"):
        ctrl.step({"drone_0": 5, "drone_1": 0})


def test_http_simulation_lifecycle_routes_and_isolation() -> None:
    app_a = create_app()
    app_b = create_app()

    with TestClient(app_a) as client_a, TestClient(app_b) as client_b:
        assert client_a.get("/simulation/state").json()["lifecycle_state"] == "idle"
        assert client_a.post("/simulation/pause").status_code == 409
        assert client_a.post("/simulation/reset", json={}).status_code == 409

        # Invalid start payload (num_drones exceeds grid capacity) -> 422
        bad_start = client_a.post(
            "/simulation/start",
            json={"grid_width": 2, "grid_height": 2, "num_drones": 5, "max_steps": 5},
        )
        assert bad_start.status_code == 422

        start_resp = client_a.post(
            "/simulation/start",
            json={"grid_width": 5, "grid_height": 5, "num_drones": 2, "max_steps": 5, "seed": 7},
        )
        assert start_resp.status_code == 200
        assert start_resp.json()["lifecycle_state"] == "running"
        # app_b must remain isolated in idle
        assert client_b.get("/simulation/state").json()["lifecycle_state"] == "idle"

        # Invalid step action bounds -> 422
        bad_step = client_a.post(
            "/simulation/step",
            json={"actions": {"drone_0": 9, "drone_1": 0}},
        )
        assert bad_step.status_code == 422

        step_resp = client_a.post(
            "/simulation/step",
            json={"actions": {"drone_0": 0, "drone_1": 1}},
        )
        assert step_resp.status_code == 200
        assert step_resp.json()["step_count"] == 1

        pause_resp = client_a.post("/simulation/pause")
        assert pause_resp.status_code == 200
        assert pause_resp.json()["lifecycle_state"] == "paused"

        assert (
            client_a.post(
                "/simulation/step",
                json={"actions": {"drone_0": 0, "drone_1": 0}},
            ).status_code
            == 409
        )

        resume_resp = client_a.post("/simulation/resume")
        assert resume_resp.status_code == 200
        assert resume_resp.json()["lifecycle_state"] == "running"

        reset_resp = client_a.post("/simulation/reset", json={"seed": 7})
        assert reset_resp.status_code == 200
        assert reset_resp.json()["step_count"] == 0
        assert reset_resp.json()["lifecycle_state"] == "running"

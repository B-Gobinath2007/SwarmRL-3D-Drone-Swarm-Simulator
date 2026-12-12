"""Unit and API tests for Day 41 backend validation and edge-case hardening."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from swarmrl.backend import (
    SimulationController,
    SimulationLifecycleState,
    create_app,
)
from swarmrl.domain import DroneAction, GridConfig
from swarmrl.env import SimulationConfig


def test_start_with_obstacles_and_validation_rejections() -> None:
    app = create_app()
    with TestClient(app) as client:
        # Out-of-bounds obstacle -> 422
        oob = client.post(
            "/simulation/start",
            json={
                "grid_width": 3,
                "grid_height": 3,
                "num_drones": 2,
                "obstacles": [{"x": 3, "y": 0}],
            },
        )
        assert oob.status_code == 422

        # Duplicate obstacle -> 422
        dup = client.post(
            "/simulation/start",
            json={
                "grid_width": 3,
                "grid_height": 3,
                "num_drones": 2,
                "obstacles": [{"x": 1, "y": 1}, {"x": 1, "y": 1}],
            },
        )
        assert dup.status_code == 422

        # Too many drones after subtracting obstacles (2x2 - 2 obstacles = 2 free < 3 drones) -> 422
        full = client.post(
            "/simulation/start",
            json={
                "grid_width": 2,
                "grid_height": 2,
                "num_drones": 3,
                "obstacles": [{"x": 0, "y": 0}, {"x": 1, "y": 1}],
            },
        )
        assert full.status_code == 422

        # Valid obstacles -> 200 and obstacle_count == 2
        ok = client.post(
            "/simulation/start",
            json={
                "grid_width": 4,
                "grid_height": 4,
                "num_drones": 2,
                "max_steps": 10,
                "seed": 5,
                "obstacles": [{"x": 0, "y": 0}, {"x": 3, "y": 3}],
            },
        )
        assert ok.status_code == 200
        data = ok.json()
        assert data["obstacle_count"] == 2
        drone_coords = {(d["x"], d["y"]) for d in data["drones"]}
        assert (0, 0) not in drone_coords
        assert (3, 3) not in drone_coords


def test_reset_accepts_empty_body_and_strict_types_rejected() -> None:
    app = create_app()
    with TestClient(app) as client:
        # Strict bool rejection on start
        bool_start = client.post(
            "/simulation/start",
            json={"grid_width": True, "grid_height": 5, "num_drones": 2},
        )
        assert bool_start.status_code == 422

        assert (
            client.post(
                "/simulation/start",
                json={"grid_width": 5, "grid_height": 5, "num_drones": 2, "seed": 3},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/simulation/step",
                json={"actions": {"drone_0": 0, "drone_1": 0}},
            ).status_code
            == 200
        )

        # Empty body reset succeeds cleanly
        reset_empty = client.post("/simulation/reset")
        assert reset_empty.status_code == 200
        assert reset_empty.json()["step_count"] == 0


def test_failed_start_preserves_existing_controller_state() -> None:
    ctrl = SimulationController()
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=10)
    ctrl.start(cfg, seed=1)
    ctrl.step({"drone_0": int(DroneAction.STAY), "drone_1": int(DroneAction.STAY)})

    with pytest.raises(ValueError, match="seed"):
        ctrl.start(cfg, seed=-5)

    assert ctrl.lifecycle_state is SimulationLifecycleState.RUNNING
    assert ctrl.get_state().step_count == 1


def test_controller_thread_safety_under_concurrent_steps_and_reads() -> None:
    ctrl = SimulationController()
    cfg = SimulationConfig(grid=GridConfig(width=10, height=10), num_drones=2, max_steps=100)
    ctrl.start(cfg, seed=9)
    stay_actions = {"drone_0": int(DroneAction.STAY), "drone_1": int(DroneAction.STAY)}

    def _worker(idx: int) -> None:
        if idx % 2 == 0:
            ctrl.step(stay_actions)
        else:
            ctrl.get_state()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(20)))

    assert ctrl.get_state().step_count == 10

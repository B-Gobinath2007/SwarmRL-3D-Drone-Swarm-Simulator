"""Regression tests for Day 58 SimulationStateResponse.explored_cells."""

from __future__ import annotations

import numpy as np
import pytest

from swarmrl.backend import SimulationController
from swarmrl.domain import DroneAction, GridConfig
from swarmrl.env import SimulationConfig


def test_controller_explored_cells_idle_ordering_reset_and_mask_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl = SimulationController()
    assert ctrl.get_state().explored_cells == []

    cfg = SimulationConfig(grid=GridConfig(width=4, height=3), num_drones=2, max_steps=10)
    s0 = ctrl.start(cfg, seed=5)
    assert len(s0.explored_cells) >= 1

    # Verify exact (y, x) ordering and mask parity
    coords = [(c.y, c.x) for c in s0.explored_cells]
    assert coords == sorted(coords)
    assert all(0 <= c.x < 4 and 0 <= c.y < 3 for c in s0.explored_cells)

    s1 = ctrl.step({"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.STAY)})
    assert len(s1.explored_cells) >= len(s0.explored_cells)
    assert s1.coverage_percentage > 0.0

    # Reset clears stale explored cells and matches new reset mask
    s_reset = ctrl.reset(seed=5)
    assert s_reset.explored_cells == s0.explored_cells
    assert s_reset.step_count == 0

    # Empty mask produces empty explored_cells list
    assert ctrl._env is not None  # noqa: SLF001
    monkeypatch.setattr(
        ctrl._env,  # noqa: SLF001
        "get_coverage_mask",
        lambda: np.zeros((3, 4), dtype=np.bool_),
    )
    assert ctrl.get_state().explored_cells == []

    # Inconsistent mask shape raises RuntimeError
    monkeypatch.setattr(
        ctrl._env,  # noqa: SLF001
        "get_coverage_mask",
        lambda: np.zeros((2, 2), dtype=np.bool_),
    )
    with pytest.raises(RuntimeError, match="coverage mask shape"):
        ctrl.get_state()

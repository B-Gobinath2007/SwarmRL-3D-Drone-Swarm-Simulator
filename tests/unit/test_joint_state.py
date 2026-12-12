"""Unit tests for the centralized joint-state construction helper."""

import numpy as np
import pytest
import torch

from swarmrl import MAX_DRONES
from swarmrl.domain import GridConfig
from swarmrl.env import CellEncoding, SimulationConfig, SwarmDisasterEnv
from swarmrl.learning import (
    ACTOR_FLATTENED_DIM,
    JOINT_STATE_DIM,
    NUM_CELL_CATEGORIES,
    SLOT_FEATURE_DIM,
    CentralizedCritic,
    build_joint_state,
)


def _uniform_obs(category: int) -> np.ndarray:
    return np.full((5, 5), category, dtype=np.int32)


def test_build_joint_state_single_and_multiple_drones_with_absent_slots() -> None:
    """build_joint_state places active drones in agent_order slots and zeroes absent ones."""
    obs_0 = _uniform_obs(int(CellEncoding.EMPTY))
    obs_2 = _uniform_obs(int(CellEncoding.OBSTACLE))
    observations = {"drone_2": obs_2, "drone_0": obs_0}
    agent_order = ["drone_0", "drone_1", "drone_2"]

    state = build_joint_state(observations, agent_order)
    assert state.shape == (JOINT_STATE_DIM,)
    assert state.dtype == torch.float32
    assert state.device.type == "cpu"
    assert torch.isfinite(state).all()

    # Slot 0 (drone_0): active flag = 1.0, sum of one-hot = 25.0
    slot0 = state[0:SLOT_FEATURE_DIM]
    assert slot0[ACTOR_FLATTENED_DIM] == 1.0
    assert slot0[:ACTOR_FLATTENED_DIM].sum().item() == pytest.approx(25.0)

    # Slot 1 (drone_1 absent): all zeros including active flag = 0.0
    slot1 = state[SLOT_FEATURE_DIM : 2 * SLOT_FEATURE_DIM]
    assert torch.equal(slot1, torch.zeros(SLOT_FEATURE_DIM, dtype=torch.float32))

    # Slot 2 (drone_2): active flag = 1.0
    slot2 = state[2 * SLOT_FEATURE_DIM : 3 * SLOT_FEATURE_DIM]
    assert slot2[ACTOR_FLATTENED_DIM] == 1.0
    assert slot2[:ACTOR_FLATTENED_DIM].sum().item() == pytest.approx(25.0)

    # Remaining slots 3..49: all zeros
    rest = state[3 * SLOT_FEATURE_DIM :]
    assert torch.equal(rest, torch.zeros((MAX_DRONES - 3) * SLOT_FEATURE_DIM))


def test_build_joint_state_supports_max_drones_and_zero_active_drones() -> None:
    """Supports both MAX_DRONES (50) active drones and empty observations ({})."""
    agent_order = [f"drone_{i}" for i in range(MAX_DRONES)]

    empty_state = build_joint_state({}, agent_order)
    assert empty_state.shape == (JOINT_STATE_DIM,)
    assert torch.equal(empty_state, torch.zeros(JOINT_STATE_DIM, dtype=torch.float32))

    full_obs = {
        agent: _uniform_obs(i % NUM_CELL_CATEGORIES)
        for i, agent in enumerate(agent_order)
    }
    full_state = build_joint_state(full_obs, agent_order)
    assert full_state.shape == (JOINT_STATE_DIM,)
    for slot_idx in range(MAX_DRONES):
        flag_idx = (slot_idx * SLOT_FEATURE_DIM) + ACTOR_FLATTENED_DIM
        assert full_state[flag_idx].item() == 1.0


@pytest.mark.parametrize("category", list(CellEncoding))
def test_build_joint_state_one_hot_encoding_per_category(category: CellEncoding) -> None:
    """Each CellEncoding category sets only its exact one-hot indices."""
    obs = _uniform_obs(int(category))
    state = build_joint_state({"drone_0": obs}, ["drone_0"])
    slot_obs = state[:ACTOR_FLATTENED_DIM].reshape(25, NUM_CELL_CATEGORIES)

    expected = torch.zeros((25, NUM_CELL_CATEGORIES), dtype=torch.float32)
    expected[:, int(category)] = 1.0
    assert torch.equal(slot_obs, expected)


def test_build_joint_state_determinism_reordering_and_non_mutation() -> None:
    """Identical inputs match; reordered agent_order swaps slots; inputs are unmutated."""
    obs_a = _uniform_obs(int(CellEncoding.EMPTY))
    obs_b = _uniform_obs(int(CellEncoding.DRONE))
    obs_a_copy = obs_a.copy()

    s1 = build_joint_state({"drone_0": obs_a, "drone_1": obs_b}, ["drone_0", "drone_1"])
    s2 = build_joint_state({"drone_0": obs_a, "drone_1": obs_b}, ["drone_0", "drone_1"])
    assert torch.equal(s1, s2)
    assert np.array_equal(obs_a, obs_a_copy)

    reordered = build_joint_state(
        {"drone_0": obs_a, "drone_1": obs_b},
        ["drone_1", "drone_0"],
    )
    assert torch.equal(
        s1[0:SLOT_FEATURE_DIM],
        reordered[SLOT_FEATURE_DIM : 2 * SLOT_FEATURE_DIM],
    )
    assert torch.equal(
        s1[SLOT_FEATURE_DIM : 2 * SLOT_FEATURE_DIM],
        reordered[0:SLOT_FEATURE_DIM],
    )


def test_build_joint_state_rejects_malformed_inputs() -> None:
    """Rejects bad shapes, out-of-range values, bad dtypes, duplicates, and excess drones."""
    valid_obs = _uniform_obs(int(CellEncoding.SELF))

    with pytest.raises(ValueError, match="shape"):
        build_joint_state({"drone_0": np.zeros((4, 5), dtype=np.int32)}, ["drone_0"])

    neg_obs = valid_obs.copy()
    neg_obs[0, 0] = -1
    with pytest.raises(ValueError, match="encodings"):
        build_joint_state({"drone_0": neg_obs}, ["drone_0"])

    high_obs = valid_obs.copy()
    high_obs[1, 1] = NUM_CELL_CATEGORIES
    with pytest.raises(ValueError, match="encodings"):
        build_joint_state({"drone_0": high_obs}, ["drone_0"])

    with pytest.raises(TypeError):
        build_joint_state({"drone_0": valid_obs.astype(np.float32)}, ["drone_0"])

    with pytest.raises(TypeError):
        build_joint_state({"drone_0": np.zeros((5, 5), dtype=np.bool_)}, ["drone_0"])

    with pytest.raises(ValueError, match="duplicate"):
        build_joint_state({"drone_0": valid_obs}, ["drone_0", "drone_0"])

    with pytest.raises(ValueError, match="exceeds"):
        build_joint_state(
            {},
            [f"drone_{i}" for i in range(MAX_DRONES + 1)],
        )

    with pytest.raises(ValueError, match="non-empty"):
        build_joint_state({}, ["  "])

    with pytest.raises(ValueError, match="not in agent_order"):
        build_joint_state({"drone_99": valid_obs}, ["drone_0"])


def test_build_joint_state_compatible_with_env_and_centralized_critic() -> None:
    """SwarmDisasterEnv observations -> build_joint_state -> CentralizedCritic works on CPU."""
    cfg = SimulationConfig(grid=GridConfig(width=6, height=6), num_drones=3, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    obs, _ = env.reset(seed=42)

    joint_state = build_joint_state(obs, agent_order=env.possible_agents)
    assert joint_state.shape == (JOINT_STATE_DIM,)
    assert joint_state.dtype == torch.float32
    assert joint_state.device.type == "cpu"

    torch.manual_seed(0)
    critic = CentralizedCritic()
    critic.eval()
    value = critic(joint_state)
    assert value.shape == (1,)
    assert torch.isfinite(value).all()
    env.close()

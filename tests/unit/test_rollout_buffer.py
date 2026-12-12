"""Unit tests for RolloutStep and RolloutBuffer."""

import numpy as np
import pytest
import torch

from swarmrl.domain import DroneAction, GridConfig
from swarmrl.env import CellEncoding, SimulationConfig, SwarmDisasterEnv
from swarmrl.learning import (
    JOINT_STATE_DIM,
    NUM_ACTIONS,
    NUM_CELL_CATEGORIES,
    CentralizedCritic,
    RolloutBuffer,
    RolloutStep,
    build_joint_state,
)


def _make_step(
    value: float = 0.5,
    terminated: bool = False,
    truncated: bool = False,
) -> RolloutStep:
    obs0 = np.full((5, 5), int(CellEncoding.EMPTY), dtype=np.int32)
    obs1 = np.full((5, 5), int(CellEncoding.OBSTACLE), dtype=np.int32)
    order = ("drone_0", "drone_1")
    obs_map = {"drone_0": obs0, "drone_1": obs1}
    joint = build_joint_state(obs_map, order)
    return RolloutStep(
        agent_order=order,
        observations=obs_map,
        actions={"drone_0": int(DroneAction.UP), "drone_1": int(DroneAction.STAY)},
        rewards={"drone_0": 1.0, "drone_1": 0.0},
        terminations={"drone_0": terminated, "drone_1": False},
        truncations={"drone_0": truncated, "drone_1": truncated},
        joint_state=joint,
        log_probs={"drone_0": -1.2, "drone_1": -0.8},
        value_estimate=value,
    )


def test_rollout_buffer_init_append_order_capacity_and_clear_reuse() -> None:
    """Buffer tracks capacity, preserves insertion order, rejects full, and clears."""
    buf = RolloutBuffer(capacity=2)
    assert buf.capacity == 2
    assert len(buf) == 0
    assert buf.remaining_capacity == 2
    assert buf.is_full is False
    assert buf.get_records() == ()

    s1 = _make_step(value=1.0, terminated=True, truncated=False)
    s2 = _make_step(value=2.0, terminated=False, truncated=True)
    buf.append(s1)
    assert len(buf) == 1
    assert buf.remaining_capacity == 1
    assert buf.is_full is False

    buf.append(s2)
    assert len(buf) == 2
    assert buf.remaining_capacity == 0
    assert buf.is_full is True

    with pytest.raises(RuntimeError, match="full"):
        buf.append(_make_step())

    records = buf.get_records()
    assert len(records) == 2
    assert records[0].value_estimate == 1.0
    assert records[1].value_estimate == 2.0
    assert records[0].terminations["drone_0"] is True
    assert records[0].truncations["drone_0"] is False
    assert records[1].terminations["drone_0"] is False
    assert records[1].truncations["drone_0"] is True

    buf.clear()
    assert len(buf) == 0
    assert buf.remaining_capacity == 2
    assert buf.is_full is False
    buf.append(s2)
    assert len(buf) == 1
    assert buf.get_records()[0].value_estimate == 2.0


def test_rollout_buffer_rejects_invalid_capacity() -> None:
    """RolloutBuffer rejects zero, negative, bool, and non-int capacities."""
    for bad in (0, -1, True, "5"):
        with pytest.raises((TypeError, ValueError)):
            RolloutBuffer(capacity=bad)  # type: ignore[arg-type]


def test_rollout_step_defensive_copies_on_input_and_retrieval() -> None:
    """Mutating caller inputs or retrieved records never corrupts buffer data."""
    obs = np.full((5, 5), int(CellEncoding.SELF), dtype=np.int32)
    joint = build_joint_state({"drone_0": obs}, ["drone_0"])
    step = RolloutStep(
        agent_order=("drone_0",),
        observations={"drone_0": obs},
        actions={"drone_0": 0},
        rewards={"drone_0": 1.0},
        terminations={"drone_0": False},
        truncations={"drone_0": False},
        joint_state=joint,
    )

    buf = RolloutBuffer(capacity=2)
    buf.append(step)

    # Mutate original caller arrays/tensors after append.
    obs[0, 0] = 0
    joint[0] = 999.0

    retrieved = buf.get_records()
    assert int(retrieved[0].observations["drone_0"][0, 0]) == int(CellEncoding.SELF)
    assert float(retrieved[0].joint_state[0].item()) == 0.0

    # Mutate retrieved record arrays/tensors; stored buffer data stays intact.
    retrieved[0].observations["drone_0"][0, 0] = 2
    retrieved[0].joint_state[0] = -55.0

    retrieved_again = buf.get_records()
    assert int(retrieved_again[0].observations["drone_0"][0, 0]) == int(CellEncoding.SELF)
    assert float(retrieved_again[0].joint_state[0].item()) == 0.0


def test_rollout_step_zero_active_agents_supported() -> None:
    """RolloutStep and RolloutBuffer support empty active agent sets."""
    joint = build_joint_state({}, ["drone_0"])
    empty_step = RolloutStep(
        agent_order=(),
        observations={},
        actions={},
        rewards={},
        terminations={},
        truncations={},
        joint_state=joint,
    )
    buf = RolloutBuffer(capacity=1)
    buf.append(empty_step)
    rec = buf.get_records()[0]
    assert rec.agent_order == ()
    assert len(rec.observations) == 0


def test_rollout_step_rejects_malformed_fields() -> None:
    """RolloutStep rejects bad shapes, dtypes, actions, keys, duplicates, and non-finite."""
    valid_obs = np.full((5, 5), int(CellEncoding.EMPTY), dtype=np.int32)
    valid_joint = build_joint_state({"drone_0": valid_obs}, ["drone_0"])

    def _base_kwargs() -> dict[str, object]:
        return {
            "agent_order": ("drone_0",),
            "observations": {"drone_0": valid_obs},
            "actions": {"drone_0": 0},
            "rewards": {"drone_0": 0.0},
            "terminations": {"drone_0": False},
            "truncations": {"drone_0": False},
            "joint_state": valid_joint,
        }

    # Invalid observation shape & dtype & range
    bad_shape = _base_kwargs()
    bad_shape["observations"] = {"drone_0": np.zeros((4, 5), dtype=np.int32)}
    with pytest.raises(ValueError, match="shape"):
        RolloutStep(**bad_shape)  # type: ignore[arg-type]

    bad_dtype = _base_kwargs()
    bad_dtype["observations"] = {"drone_0": valid_obs.astype(np.float32)}
    with pytest.raises(TypeError):
        RolloutStep(**bad_dtype)  # type: ignore[arg-type]

    bad_range = _base_kwargs()
    bad_arr = valid_obs.copy()
    bad_arr[0, 0] = NUM_CELL_CATEGORIES
    bad_range["observations"] = {"drone_0": bad_arr}
    with pytest.raises(ValueError, match="encodings"):
        RolloutStep(**bad_range)  # type: ignore[arg-type]

    # Invalid action type & range
    bad_act_type = _base_kwargs()
    bad_act_type["actions"] = {"drone_0": True}
    with pytest.raises(TypeError):
        RolloutStep(**bad_act_type)  # type: ignore[arg-type]

    bad_act_range = _base_kwargs()
    bad_act_range["actions"] = {"drone_0": NUM_ACTIONS}
    with pytest.raises(ValueError, match="action"):
        RolloutStep(**bad_act_range)  # type: ignore[arg-type]

    # Missing key & duplicate agent_id
    missing_key = _base_kwargs()
    missing_key["rewards"] = {}
    with pytest.raises(ValueError, match="keys must match"):
        RolloutStep(**missing_key)  # type: ignore[arg-type]

    dup_agent = _base_kwargs()
    dup_agent["agent_order"] = ("drone_0", "drone_0")
    with pytest.raises(ValueError, match="duplicate"):
        RolloutStep(**dup_agent)  # type: ignore[arg-type]

    # Non-finite reward, log_prob, value_estimate, and joint_state
    nan_rew = _base_kwargs()
    nan_rew["rewards"] = {"drone_0": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        RolloutStep(**nan_rew)  # type: ignore[arg-type]

    inf_lp = _base_kwargs()
    inf_lp["log_probs"] = {"drone_0": float("-inf")}
    with pytest.raises(ValueError, match="finite"):
        RolloutStep(**inf_lp)  # type: ignore[arg-type]

    nan_val = _base_kwargs()
    nan_val["value_estimate"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        RolloutStep(**nan_val)  # type: ignore[arg-type]

    bad_joint = _base_kwargs()
    bad_joint["joint_state"] = torch.zeros((JOINT_STATE_DIM - 1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="shape"):
        RolloutStep(**bad_joint)  # type: ignore[arg-type]


def test_rollout_buffer_integration_with_env_and_critic() -> None:
    """RolloutBuffer stores SwarmDisasterEnv transitions compatible with CentralizedCritic."""
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=5)
    env = SwarmDisasterEnv(cfg)
    obs, _ = env.reset(seed=42)

    actions = {"drone_0": int(DroneAction.RIGHT), "drone_1": int(DroneAction.LEFT)}
    _, rewards, terms, truncs, _ = env.step(actions)
    joint_state = build_joint_state(obs, env.possible_agents)

    critic = CentralizedCritic()
    critic.eval()
    with torch.no_grad():
        val = float(critic(joint_state).item())

    buf = RolloutBuffer(capacity=4)
    buf.append(
        RolloutStep(
            agent_order=tuple(env.possible_agents),
            observations=obs,
            actions=actions,
            rewards=rewards,
            terminations=terms,
            truncations=truncs,
            joint_state=joint_state,
            value_estimate=val,
        )
    )
    stored = buf.get_records()[0]
    assert stored.joint_state.shape == (JOINT_STATE_DIM,)
    assert stored.value_estimate == pytest.approx(val)
    env.close()

"""Unit tests for Generalized Advantage Estimation (GAE)."""

import numpy as np
import pytest

from swarmrl.env import CellEncoding
from swarmrl.learning import (
    GAEResult,
    RolloutBuffer,
    RolloutStep,
    build_joint_state,
    compute_gae,
)


def _step(
    rewards: dict[str, float],
    value_estimate: float | None,
    terminations: dict[str, bool] | None = None,
    truncations: dict[str, bool] | None = None,
    terminal_next_value: float | None = None,
) -> RolloutStep:
    agents = tuple(rewards.keys())
    obs = {a: np.full((5, 5), int(CellEncoding.EMPTY), dtype=np.int32) for a in agents}
    joint = build_joint_state(obs, agents)
    return RolloutStep(
        agent_order=agents,
        observations=obs,
        actions={a: 0 for a in agents},
        rewards=rewards,
        terminations=terminations or {a: False for a in agents},
        truncations=truncations or {a: False for a in agents},
        joint_state=joint,
        value_estimate=value_estimate,
        terminal_next_value=terminal_next_value,
    )


def test_gae_one_step_nonterminal_and_terminal() -> None:
    """Verify hand-calculated 1-step GAE for nonterminal and terminal transitions."""
    # Non-terminal: r=1.0, V_0=0.4, next_V=0.6, gamma=0.9 -> A_0 = 1.0 + 0.9*0.6 - 0.4 = 1.14
    s_nonterm = _step({"drone_0": 1.0}, value_estimate=0.4)
    res = compute_gae([s_nonterm], gamma=0.9, gae_lambda=0.95, next_value=0.6)
    assert isinstance(res, GAEResult)
    assert res.advantages[0]["drone_0"] == pytest.approx(1.14)
    assert res.returns[0]["drone_0"] == pytest.approx(1.14 + 0.4)

    # Terminal: r=1.0, V_0=0.4, next_value=99.0 (ignored) -> A_0 = 1.0 - 0.4 = 0.6
    s_term = _step(
        {"drone_0": 1.0},
        value_estimate=0.4,
        terminations={"drone_0": True},
    )
    res_term = compute_gae([s_term], gamma=0.9, gae_lambda=0.95, next_value=99.0)
    assert res_term.advantages[0]["drone_0"] == pytest.approx(0.6)
    assert res_term.returns[0]["drone_0"] == pytest.approx(1.0)

    # Terminal final step does not require next_value
    res_term_no_next = compute_gae([s_term], gamma=0.9, gae_lambda=0.95)
    assert res_term_no_next.advantages[0]["drone_0"] == pytest.approx(0.6)


def test_gae_multi_step_hand_computed_and_truncation_reset_boundary() -> None:
    """Verify multi-step GAE recursion and truncation vs termination boundaries."""
    # Two-step rollout ending at collection boundary:
    # t=0: r=1.0, V_0=0.5; t=1: r=2.0, V_1=0.8; next_V=1.0, gamma=0.5, lambda=0.5
    # delta_1 = 2.0 + 0.5*1.0 - 0.8 = 1.7; A_1 = 1.7
    # delta_0 = 1.0 + 0.5*0.8 - 0.5 = 0.9; A_0 = 0.9 + (0.5*0.5)*1.7 = 1.325
    s0 = _step({"drone_0": 1.0}, value_estimate=0.5)
    s1 = _step({"drone_0": 2.0}, value_estimate=0.8)
    res = compute_gae([s0, s1], gamma=0.5, gae_lambda=0.5, next_value=1.0)
    assert res.advantages[1]["drone_0"] == pytest.approx(1.7)
    assert res.returns[1]["drone_0"] == pytest.approx(2.5)
    assert res.advantages[0]["drone_0"] == pytest.approx(1.325)
    assert res.returns[0]["drone_0"] == pytest.approx(1.825)

    # Truncated transition at t=0 followed by new episode at t=1:
    # t=0: truncated=True, r=1.0, V_0=0.5, terminal_next_value=3.0 (pre-reset final state)
    # t=1 (new episode reset state): V_1=99.0 (must NOT be used by t=0!), r=2.0, next_V=1.0
    # delta_1 = 2.0 + 0.5*1.0 - 99.0 = -96.5; A_1 = -96.5
    # delta_0 = 1.0 + 0.5*3.0 - 0.5 = 2.0; continue_mask=0 -> A_0 = 2.0 (no A_1 leak!)
    s0_trunc = _step(
        {"drone_0": 1.0},
        value_estimate=0.5,
        truncations={"drone_0": True},
        terminal_next_value=3.0,
    )
    s1_new_ep = _step({"drone_0": 2.0}, value_estimate=99.0)
    res_trunc = compute_gae([s0_trunc, s1_new_ep], gamma=0.5, gae_lambda=0.5, next_value=1.0)
    assert res_trunc.advantages[1]["drone_0"] == pytest.approx(-96.5)
    assert res_trunc.advantages[0]["drone_0"] == pytest.approx(2.0)
    assert res_trunc.returns[0]["drone_0"] == pytest.approx(2.5)

    # Changing terminal_next_value changes A_0 accordingly (proves V_1=99.0 is ignored).
    s0_trunc_alt = _step(
        {"drone_0": 1.0},
        value_estimate=0.5,
        truncations={"drone_0": True},
        terminal_next_value=5.0,
    )
    res_trunc_alt = compute_gae(
        [s0_trunc_alt, s1_new_ep], gamma=0.5, gae_lambda=0.5, next_value=1.0
    )
    # delta_0 = 1.0 + 0.5*5.0 - 0.5 = 3.0
    assert res_trunc_alt.advantages[0]["drone_0"] == pytest.approx(3.0)

    # Mid-rollout truncation without terminal_next_value must fail rather than using V_1.
    s0_missing_tv = _step(
        {"drone_0": 1.0},
        value_estimate=0.5,
        truncations={"drone_0": True},
    )
    with pytest.raises(ValueError, match="terminal_next_value is required"):
        compute_gae([s0_missing_tv, s1_new_ep], gamma=0.5, gae_lambda=0.5, next_value=1.0)

    # Truncation at end of rollout uses terminal_next_value when set, or next_value.
    s_end_trunc = _step(
        {"drone_0": 1.0},
        value_estimate=0.5,
        truncations={"drone_0": True},
        terminal_next_value=4.0,
    )
    res_end_tv = compute_gae([s_end_trunc], gamma=0.5, gae_lambda=0.5)
    assert res_end_tv.advantages[0]["drone_0"] == pytest.approx(1.0 + 0.5 * 4.0 - 0.5)


def test_gae_per_agent_rewards_share_centralized_value_baseline() -> None:
    """Agents with different rewards share V_t and receive distinct advantages."""
    s0 = _step({"drone_0": 1.0, "drone_1": -100.0}, value_estimate=2.0)
    res = compute_gae([s0], gamma=0.9, gae_lambda=0.95, next_value=1.0)

    # drone_0: 1.0 + 0.9*1.0 - 2.0 = -0.1
    # drone_1: -100.0 + 0.9*1.0 - 2.0 = -101.1
    assert res.advantages[0]["drone_0"] == pytest.approx(-0.1)
    assert res.advantages[0]["drone_1"] == pytest.approx(-101.1)
    assert res.returns[0]["drone_0"] == pytest.approx(1.9)
    assert res.returns[0]["drone_1"] == pytest.approx(-99.1)


def test_gae_boundary_hyperparameters_zero_and_one() -> None:
    """Verify gamma=0, gae_lambda=0, and gamma=1, gae_lambda=1 edge cases."""
    s0 = _step({"drone_0": 2.0}, value_estimate=1.0)
    s1 = _step({"drone_0": 3.0}, value_estimate=1.5)

    # gamma=0: A_t = r_t - V_t
    r_g0 = compute_gae([s0, s1], gamma=0.0, gae_lambda=0.95, next_value=10.0)
    assert r_g0.advantages[0]["drone_0"] == pytest.approx(1.0)
    assert r_g0.advantages[1]["drone_0"] == pytest.approx(1.5)

    # gae_lambda=0: A_t = delta_t (no multi-step recursion)
    r_l0 = compute_gae([s0, s1], gamma=0.5, gae_lambda=0.0, next_value=2.0)
    assert r_l0.advantages[1]["drone_0"] == pytest.approx(3.0 + 0.5 * 2.0 - 1.5)
    assert r_l0.advantages[0]["drone_0"] == pytest.approx(2.0 + 0.5 * 1.5 - 1.0)

    # gamma=1, gae_lambda=1: Monte-Carlo style telescoping sum -> R_0 = r_0 + r_1 + next_V
    r_11 = compute_gae([s0, s1], gamma=1.0, gae_lambda=1.0, next_value=4.0)
    assert r_11.returns[0]["drone_0"] == pytest.approx(2.0 + 3.0 + 4.0)
    assert r_11.advantages[0]["drone_0"] == pytest.approx(9.0 - 1.0)


def test_gae_validation_and_buffer_non_mutation() -> None:
    """compute_gae validates parameters/values and never mutates RolloutBuffer."""
    s0 = _step({"drone_0": 1.0}, value_estimate=0.5)
    buf = RolloutBuffer(capacity=2)
    buf.append(s0)
    before = buf.get_records()

    res = compute_gae(before, gamma=0.99, gae_lambda=0.95, next_value=0.0)
    assert len(res.advantages) == 1
    assert buf.get_records()[0].rewards["drone_0"] == before[0].rewards["drone_0"]

    with pytest.raises(ValueError, match="at least one"):
        compute_gae([])

    with pytest.raises(ValueError, match="next_value is required"):
        compute_gae([s0], gamma=0.99, gae_lambda=0.95, next_value=None)

    no_val = _step({"drone_0": 1.0}, value_estimate=None)
    with pytest.raises(ValueError, match="value_estimate is required"):
        compute_gae([no_val], next_value=0.0)

    for bad_param in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
            compute_gae([s0], gamma=bad_param, next_value=0.0)
        with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
            compute_gae([s0], gae_lambda=bad_param, next_value=0.0)

    with pytest.raises(TypeError):
        compute_gae([s0], gamma=True, next_value=0.0)

    with pytest.raises(ValueError, match="finite"):
        compute_gae([s0], next_value=float("inf"))

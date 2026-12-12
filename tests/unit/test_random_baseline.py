"""Unit tests for the reproducible single-episode random baseline runner."""

import pytest

from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.evaluation import RandomBaselineResult, run_random_baseline_episode


def test_random_baseline_runner_terminates_and_reproduces() -> None:
    """Repeated runs with identical seeds produce identical RandomBaselineResult."""
    cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=3, max_steps=15)

    res_a = run_random_baseline_episode(cfg, environment_seed=42, policy_seed=99)
    res_b = run_random_baseline_episode(cfg, environment_seed=42, policy_seed=99)

    assert isinstance(res_a, RandomBaselineResult)
    assert res_a.environment_seed == 42
    assert res_a.policy_seed == 99
    assert 1 <= res_a.summary.steps <= 15
    assert res_a.summary.active_drones + res_a.summary.collided_drones == 3
    assert res_a.summary.total_reward == pytest.approx(
        sum(res_a.summary.per_agent_rewards.values())
    )
    assert res_a == res_b


def test_random_baseline_runner_independent_seeds_and_close_called() -> None:
    """Runner calls env.close() and handles immediate zero-step termination."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=10)

    class ImmediateEndEnv(SwarmDisasterEnv):
        def __init__(self, config: SimulationConfig) -> None:
            super().__init__(config)
            self.closed = False

        def reset(self, seed=None, options=None):  # type: ignore[override]
            obs, infos = super().reset(seed=seed, options=options)
            self.agents = []
            return obs, infos

        def close(self) -> None:
            self.closed = True

    env = ImmediateEndEnv(cfg)
    result = run_random_baseline_episode(cfg, environment_seed=1, policy_seed=2, env=env)
    assert env.closed is True
    assert result.summary.steps == 0
    assert result.summary.total_reward == 0.0
    assert result.summary.active_drones == 2
    assert result.summary.collided_drones == 0


def test_random_baseline_runner_validates_inputs() -> None:
    """Runner rejects invalid config or mismatched env."""
    cfg = SimulationConfig(grid=GridConfig(width=4, height=4), num_drones=2, max_steps=5)
    other_cfg = SimulationConfig(grid=GridConfig(width=5, height=5), num_drones=2, max_steps=5)

    with pytest.raises(TypeError):
        run_random_baseline_episode("bad_cfg")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="must match"):
        run_random_baseline_episode(cfg, env=SwarmDisasterEnv(other_cfg))

"""Unit tests for the seeded RandomAgentPolicy."""

import gymnasium as gym
import numpy as np
import pytest

from swarmrl.baselines import RandomAgentPolicy
from swarmrl.domain import DroneAction


def test_random_agent_selects_valid_actions_for_active_agents() -> None:
    """select_actions returns valid Discrete actions keyed by active agents."""
    policy = RandomAgentPolicy(seed=10)
    space = gym.spaces.Discrete(len(DroneAction))
    agents = ["drone_0", "drone_1", "drone_2"]

    actions = policy.select_actions(agents, lambda _: space)
    assert list(actions.keys()) == agents
    for action in actions.values():
        assert isinstance(action, int)
        assert space.contains(action)


def test_random_agent_handles_empty_active_agents() -> None:
    """select_actions returns an empty dict when active_agents is empty."""
    policy = RandomAgentPolicy(seed=10)
    space = gym.spaces.Discrete(len(DroneAction))
    assert policy.select_actions([], lambda _: space) == {}


def test_random_agent_seed_reproducibility_and_diversity() -> None:
    """Same seed reproduces identical sequences; distinct seeds can diverge."""
    space = gym.spaces.Discrete(len(DroneAction))
    agents = ["drone_0", "drone_1"]

    p1 = RandomAgentPolicy(seed=42)
    p2 = RandomAgentPolicy(seed=42)
    seq1 = [p1.select_actions(agents, lambda _: space) for _ in range(10)]
    seq2 = [p2.select_actions(agents, lambda _: space) for _ in range(10)]
    assert seq1 == seq2

    distinct = {
        tuple(RandomAgentPolicy(seed=s).select_actions(agents, lambda _: space).values())
        for s in range(5)
    }
    assert len(distinct) > 1


def test_random_agent_accepts_explicit_generator_and_rejects_bad_inputs() -> None:
    """RandomAgentPolicy validates seed/rng arguments and action space types."""
    rng = np.random.default_rng(7)
    policy = RandomAgentPolicy(rng=rng)
    space = gym.spaces.Discrete(5)
    assert space.contains(policy.select_actions(["drone_0"], {"drone_0": space})["drone_0"])

    with pytest.raises(ValueError, match="not both"):
        RandomAgentPolicy(seed=1, rng=np.random.default_rng(1))

    with pytest.raises(TypeError):
        RandomAgentPolicy(seed=True)

    with pytest.raises(TypeError):
        RandomAgentPolicy(seed="42")  # type: ignore[arg-type]

    with pytest.raises((ValueError, gym.error.Error)):
        RandomAgentPolicy(seed=-1)

    with pytest.raises(TypeError):
        RandomAgentPolicy(rng="not_rng")  # type: ignore[arg-type]

    box_space = gym.spaces.Box(low=0, high=1, shape=(2,))
    with pytest.raises(TypeError):
        policy.select_actions(["drone_0"], lambda _: box_space)  # type: ignore[arg-type, return-value]

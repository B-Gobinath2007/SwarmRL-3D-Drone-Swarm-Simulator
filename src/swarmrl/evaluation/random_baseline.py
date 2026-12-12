"""Single-episode reproducible random-agent baseline runner for SwarmRL."""

from collections.abc import Mapping
from dataclasses import dataclass

from swarmrl.baselines import RandomAgentPolicy
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.evaluation.metrics import EpisodeSummary, summarize_episode


@dataclass(frozen=True, slots=True)
class RandomBaselineResult:
    """Immutable result of running one random-agent baseline episode."""

    environment_seed: int | None
    policy_seed: int | None
    summary: EpisodeSummary


def run_random_baseline_episode(
    config: SimulationConfig,
    environment_seed: int | None = None,
    policy_seed: int | None = None,
    env: SwarmDisasterEnv | None = None,
) -> RandomBaselineResult:
    """Run one complete episode with RandomAgentPolicy and return its summary."""
    if not isinstance(config, SimulationConfig):
        raise TypeError(
            f"config must be a SimulationConfig, got {type(config).__name__}"
        )

    if env is not None:
        if not isinstance(env, SwarmDisasterEnv):
            raise TypeError(
                f"env must be a SwarmDisasterEnv or None, got {type(env).__name__}"
            )
        if env.config != config:
            raise ValueError("provided env.config must match config")
        target_env = env
    else:
        target_env = SwarmDisasterEnv(config)

    policy = RandomAgentPolicy(seed=policy_seed)
    step_rewards: list[Mapping[str, float]] = []

    try:
        target_env.reset(seed=environment_seed)
        while target_env.agents:
            actions = policy.select_actions(
                active_agents=target_env.agents,
                action_spaces=target_env.action_space,
            )
            _, rewards, _, _, _ = target_env.step(actions)
            step_rewards.append(rewards)
        summary = summarize_episode(target_env, step_rewards)
    finally:
        target_env.close()

    return RandomBaselineResult(
        environment_seed=environment_seed,
        policy_seed=policy_seed,
        summary=summary,
    )

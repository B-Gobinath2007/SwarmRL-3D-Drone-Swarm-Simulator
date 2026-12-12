"""Simulation rollout collector connecting SwarmDisasterEnv to RolloutBuffer."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from swarmrl import MAX_DRONES
from swarmrl.env import SwarmDisasterEnv
from swarmrl.learning.actor import DecentralizedActor
from swarmrl.learning.critic import CentralizedCritic
from swarmrl.learning.joint_state import build_joint_state
from swarmrl.learning.rollout_buffer import RolloutBuffer, RolloutStep


@dataclass(frozen=True, slots=True)
class RolloutCollectionSummary:
    """Summary of environment transitions collected into a RolloutBuffer."""

    steps_collected: int
    episodes_completed: int
    terminated_episodes: int
    truncated_episodes: int
    final_bootstrap_value: float | None


def collect_rollout(
    env: SwarmDisasterEnv,
    actor: DecentralizedActor,
    critic: CentralizedCritic,
    buffer: RolloutBuffer,
    *,
    num_steps: int,
    seed: int | None = None,
    action_generator: torch.Generator | None = None,
) -> RolloutCollectionSummary:
    """Collect ``num_steps`` environment transitions into ``buffer``.

    Resets ``env`` (with ``seed`` on the initial reset), samples discrete actions
    from ``actor`` logits, evaluates pre-action centralized ``critic`` values,
    records ``RolloutStep`` entries (preserving ``terminal_next_value`` on
    truncation from the final pre-reset state), and restores model modes.
    """
    if not isinstance(env, SwarmDisasterEnv):
        raise TypeError(f"env must be a SwarmDisasterEnv, got {type(env).__name__}")
    if not isinstance(actor, DecentralizedActor):
        raise TypeError(
            f"actor must be a DecentralizedActor, got {type(actor).__name__}"
        )
    if not isinstance(critic, CentralizedCritic):
        raise TypeError(
            f"critic must be a CentralizedCritic, got {type(critic).__name__}"
        )
    if not isinstance(buffer, RolloutBuffer):
        raise TypeError(
            f"buffer must be a RolloutBuffer, got {type(buffer).__name__}"
        )
    if isinstance(num_steps, bool) or not isinstance(num_steps, int):
        raise TypeError(
            f"num_steps must be an int, got {type(num_steps).__name__}"
        )
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if action_generator is not None and not isinstance(
        action_generator, torch.Generator
    ):
        raise TypeError(
            f"action_generator must be a torch.Generator or None, "
            f"got {type(action_generator).__name__}"
        )
    if len(env.possible_agents) > MAX_DRONES:
        raise ValueError(
            f"environment agent count ({len(env.possible_agents)}) "
            f"exceeds MAX_DRONES ({MAX_DRONES})"
        )
    if buffer.remaining_capacity < num_steps:
        raise ValueError(
            f"RolloutBuffer remaining capacity ({buffer.remaining_capacity}) "
            f"is less than num_steps ({num_steps})"
        )

    possible_order = tuple(env.possible_agents)
    actor_was_training = actor.training
    critic_was_training = critic.training

    episodes_completed = 0
    terminated_episodes = 0
    truncated_episodes = 0
    last_episode_ended = False
    last_terminal_next_value: float | None = None

    actor.eval()
    critic.eval()
    try:
        observations, _ = env.reset(seed=seed)
        if not env.agents:
            raise RuntimeError("environment has no active agents after initial reset")

        with torch.no_grad():
            for step_idx in range(num_steps):
                active_set = set(env.agents)
                active_order = tuple(a for a in possible_order if a in active_set)
                if not active_order:
                    raise RuntimeError("environment has no active agents to step")

                obs_tensors = [
                    torch.from_numpy(observations[agent]).to(dtype=torch.int32)
                    for agent in active_order
                ]
                obs_batch = torch.stack(obs_tensors, dim=0)
                logits = actor(obs_batch)
                if not bool(torch.isfinite(logits).all().item()):
                    raise ValueError("actor produced non-finite logits")

                probs = F.softmax(logits, dim=-1)
                log_probs_all = F.log_softmax(logits, dim=-1)
                sampled = torch.multinomial(
                    probs, num_samples=1, generator=action_generator
                ).squeeze(-1)
                selected_log_probs = log_probs_all.gather(
                    1, sampled.unsqueeze(1)
                ).squeeze(1)

                action_dict = {
                    agent: int(sampled[i].item())
                    for i, agent in enumerate(active_order)
                }
                log_prob_dict = {
                    agent: float(selected_log_probs[i].item())
                    for i, agent in enumerate(active_order)
                }

                joint_state = build_joint_state(
                    observations, agent_order=possible_order
                )
                value_tensor = critic(joint_state)
                value_estimate = float(value_tensor.item())
                if not math.isfinite(value_estimate):
                    raise ValueError(
                        f"critic produced non-finite value_estimate: {value_estimate}"
                    )

                next_observations, rewards, terminations, truncations, _ = env.step(
                    action_dict
                )

                any_terminated = any(
                    bool(terminations[agent]) for agent in active_order
                )
                any_truncated = any(
                    bool(truncations[agent]) and not bool(terminations[agent])
                    for agent in active_order
                )
                episode_ended = (
                    (not env.agents) or any_terminated or any_truncated
                )

                terminal_next_value: float | None = None
                if any_truncated:
                    # next_observations from env.step() is the pre-reset final state.
                    terminal_joint = build_joint_state(
                        next_observations, agent_order=possible_order
                    )
                    terminal_next_value = float(critic(terminal_joint).item())
                    if not math.isfinite(terminal_next_value):
                        raise ValueError(
                            "critic produced non-finite terminal_next_value: "
                            f"{terminal_next_value}"
                        )

                buffer.append(
                    RolloutStep(
                        agent_order=active_order,
                        observations={a: observations[a] for a in active_order},
                        actions=action_dict,
                        rewards={a: float(rewards[a]) for a in active_order},
                        terminations={
                            a: bool(terminations[a]) for a in active_order
                        },
                        truncations={
                            a: bool(truncations[a]) for a in active_order
                        },
                        joint_state=joint_state,
                        log_probs=log_prob_dict,
                        value_estimate=value_estimate,
                        terminal_next_value=terminal_next_value,
                    )
                )

                last_episode_ended = episode_ended
                last_terminal_next_value = terminal_next_value

                if episode_ended:
                    episodes_completed += 1
                    if any_terminated and not any_truncated:
                        terminated_episodes += 1
                    elif any_truncated:
                        truncated_episodes += 1

                    if step_idx + 1 < num_steps:
                        observations, _ = env.reset(seed=None)
                        if not env.agents:
                            raise RuntimeError(
                                "environment has no active agents after episode reset"
                            )
                    else:
                        observations = next_observations
                else:
                    observations = next_observations

            final_bootstrap_value: float | None
            if not last_episode_ended:
                final_joint = build_joint_state(
                    observations, agent_order=possible_order
                )
                final_bootstrap_value = float(critic(final_joint).item())
                if not math.isfinite(final_bootstrap_value):
                    raise ValueError(
                        "critic produced non-finite final_bootstrap_value: "
                        f"{final_bootstrap_value}"
                    )
            else:
                final_bootstrap_value = last_terminal_next_value
    finally:
        actor.train(actor_was_training)
        critic.train(critic_was_training)

    return RolloutCollectionSummary(
        steps_collected=num_steps,
        episodes_completed=episodes_completed,
        terminated_episodes=terminated_episodes,
        truncated_episodes=truncated_episodes,
        final_bootstrap_value=final_bootstrap_value,
    )

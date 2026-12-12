"""YAML configuration loading and experiment runner for SwarmRL MAPPO."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml

from swarmrl import MAX_DRONES
from swarmrl.domain import GridConfig
from swarmrl.env import SimulationConfig, SwarmDisasterEnv
from swarmrl.learning.actor import DecentralizedActor
from swarmrl.learning.checkpointing import _validate_metadata_mapping, _validate_path
from swarmrl.learning.critic import CentralizedCritic
from swarmrl.learning.ppo import _validate_clip_epsilon, _validate_non_negative_coef
from swarmrl.learning.ppo_update import _validate_positive_float
from swarmrl.learning.reward_shaping import RewardShapedSwarmEnv, RewardShapingConfig
from swarmrl.learning.trainer import _validate_positive_int
from swarmrl.learning.training_pipeline import (
    PPOTrainingIterationResult,
    _validate_unit_interval_float,
    run_training_iteration,
)


def _reject_unknown_keys(
    mapping: Mapping[str, Any],
    allowed: frozenset[str],
    section: str,
) -> None:
    unknown = set(mapping.keys()) - allowed
    if unknown:
        raise ValueError(f"unknown configuration keys in {section}: {sorted(unknown)}")


def _require_mapping(value: object, section: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{section} must be a mapping, got {type(value).__name__}")
    for key in value:
        if not isinstance(key, str):
            raise TypeError(f"{section} keys must be strings, got {type(key).__name__}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True, slots=True)
class EnvironmentExperimentConfig:
    """Validated environment settings matching SimulationConfig."""

    grid_width: int = 8
    grid_height: int = 8
    num_drones: int = 3
    max_steps: int = 50

    def __post_init__(self) -> None:
        _validate_positive_int(self.grid_width, "environment.grid_width")
        _validate_positive_int(self.grid_height, "environment.grid_height")
        drones = _validate_positive_int(self.num_drones, "environment.num_drones")
        if drones > MAX_DRONES:
            raise ValueError(
                f"environment.num_drones must be <= {MAX_DRONES}, got {drones}"
            )
        _validate_positive_int(self.max_steps, "environment.max_steps")


@dataclass(frozen=True, slots=True)
class ModelExperimentConfig:
    """Validated actor, critic, and optimizer settings."""

    actor_hidden_dim: int = 64
    critic_hidden_dim: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3

    def __post_init__(self) -> None:
        _validate_positive_int(self.actor_hidden_dim, "model.actor_hidden_dim")
        _validate_positive_int(self.critic_hidden_dim, "model.critic_hidden_dim")
        _validate_positive_float(self.actor_lr, "model.actor_lr")
        _validate_positive_float(self.critic_lr, "model.critic_lr")


@dataclass(frozen=True, slots=True)
class TrainingExperimentConfig:
    """Validated PPO training settings forwarded to run_training_iteration()."""

    iterations: int = 1
    rollout_steps: int = 32
    epochs: int = 4
    minibatch_size: int = 16
    gamma: float = 0.99
    gae_lambda: float = 0.95
    normalize_advantages: bool = True
    advantage_norm_eps: float = 1e-8
    clip_epsilon: float = 0.2
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    shuffle: bool = True

    def __post_init__(self) -> None:
        _validate_positive_int(self.iterations, "training.iterations")
        _validate_positive_int(self.rollout_steps, "training.rollout_steps")
        _validate_positive_int(self.epochs, "training.epochs")
        _validate_positive_int(self.minibatch_size, "training.minibatch_size")
        _validate_unit_interval_float(self.gamma, "training.gamma")
        _validate_unit_interval_float(self.gae_lambda, "training.gae_lambda")
        _require_bool(self.normalize_advantages, "training.normalize_advantages")
        _validate_positive_float(self.advantage_norm_eps, "training.advantage_norm_eps")
        _validate_clip_epsilon(self.clip_epsilon)
        _validate_non_negative_coef(self.value_loss_coef, "training.value_loss_coef")
        _validate_non_negative_coef(self.entropy_coef, "training.entropy_coef")
        _validate_positive_float(self.max_grad_norm, "training.max_grad_norm")
        _require_bool(self.shuffle, "training.shuffle")


@dataclass(frozen=True, slots=True)
class CheckpointExperimentConfig:
    """Validated optional checkpoint settings."""

    path: str | None = None
    save_every_iteration: bool = False
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.path is not None:
            _validate_path(self.path)
        _require_bool(self.save_every_iteration, "checkpoint.save_every_iteration")
        validated_meta = _validate_metadata_mapping(
            self.metadata,
            name="checkpoint.metadata",
            allow_reserved=False,
        )
        object.__setattr__(self, "metadata", validated_meta)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Top-level validated YAML experiment configuration."""

    name: str = "swarmrl_experiment"
    seed: int | None = None
    environment: EnvironmentExperimentConfig = field(
        default_factory=EnvironmentExperimentConfig
    )
    model: ModelExperimentConfig = field(default_factory=ModelExperimentConfig)
    training: TrainingExperimentConfig = field(default_factory=TrainingExperimentConfig)
    checkpoint: CheckpointExperimentConfig = field(
        default_factory=CheckpointExperimentConfig
    )
    reward_shaping: RewardShapingConfig = field(default_factory=RewardShapingConfig)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "name")
        if self.seed is not None:
            if isinstance(self.seed, bool) or not isinstance(self.seed, int):
                raise TypeError(f"seed must be an int or None, got {type(self.seed).__name__}")
            if self.seed < 0:
                raise ValueError(f"seed must be >= 0, got {self.seed}")
        if not isinstance(self.environment, EnvironmentExperimentConfig):
            raise TypeError("environment must be an EnvironmentExperimentConfig")
        if not isinstance(self.model, ModelExperimentConfig):
            raise TypeError("model must be a ModelExperimentConfig")
        if not isinstance(self.training, TrainingExperimentConfig):
            raise TypeError("training must be a TrainingExperimentConfig")
        if not isinstance(self.checkpoint, CheckpointExperimentConfig):
            raise TypeError("checkpoint must be a CheckpointExperimentConfig")
        if not isinstance(self.reward_shaping, RewardShapingConfig):
            raise TypeError("reward_shaping must be a RewardShapingConfig")
        if (
            self.reward_shaping.strategy == "potential_coverage"
            and not math.isclose(
                self.reward_shaping.gamma,
                self.training.gamma,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ValueError(
                "reward_shaping.gamma must match training.gamma for potential_coverage "
                f"shaping (got {self.reward_shaping.gamma} != {self.training.gamma})"
            )


@dataclass(frozen=True, slots=True)
class ExperimentRunResult:
    """Structured summary returned by :func:`run_experiment`."""

    config: ExperimentConfig
    iteration_results: tuple[PPOTrainingIterationResult, ...]
    final_checkpoint_path: Path | None


def load_experiment_config(path: str | os.PathLike[str]) -> ExperimentConfig:
    """Safely load and validate an :class:`ExperimentConfig` from a YAML file."""
    src = _validate_path(path)
    if not src.exists():
        raise FileNotFoundError(f"experiment config file does not exist: {src}")
    if not src.is_file():
        raise ValueError(f"experiment config path is not a file: {src}")

    raw_text = src.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"malformed YAML in {src}: {exc}") from exc

    if parsed is None:
        raise ValueError(f"experiment config file {src} is empty")
    root = _require_mapping(parsed, "root")
    _reject_unknown_keys(
        root,
        frozenset(
            {
                "name",
                "seed",
                "environment",
                "model",
                "training",
                "checkpoint",
                "reward_shaping",
            }
        ),
        "root",
    )

    env_raw = _require_mapping(root.get("environment", {}), "environment")
    _reject_unknown_keys(
        env_raw,
        frozenset({"grid_width", "grid_height", "num_drones", "max_steps"}),
        "environment",
    )
    env_cfg = EnvironmentExperimentConfig(**env_raw)

    model_raw = _require_mapping(root.get("model", {}), "model")
    _reject_unknown_keys(
        model_raw,
        frozenset({"actor_hidden_dim", "critic_hidden_dim", "actor_lr", "critic_lr"}),
        "model",
    )
    model_cfg = ModelExperimentConfig(**model_raw)

    train_raw = _require_mapping(root.get("training", {}), "training")
    _reject_unknown_keys(
        train_raw,
        frozenset(
            {
                "iterations",
                "rollout_steps",
                "epochs",
                "minibatch_size",
                "gamma",
                "gae_lambda",
                "normalize_advantages",
                "advantage_norm_eps",
                "clip_epsilon",
                "value_loss_coef",
                "entropy_coef",
                "max_grad_norm",
                "shuffle",
            }
        ),
        "training",
    )
    train_cfg = TrainingExperimentConfig(**train_raw)

    ckpt_raw = _require_mapping(root.get("checkpoint", {}), "checkpoint")
    _reject_unknown_keys(
        ckpt_raw,
        frozenset({"path", "save_every_iteration", "metadata"}),
        "checkpoint",
    )
    ckpt_cfg = CheckpointExperimentConfig(**ckpt_raw)

    shaping_raw = _require_mapping(root.get("reward_shaping", {}), "reward_shaping")
    _reject_unknown_keys(
        shaping_raw,
        frozenset({"strategy", "step_penalty", "potential_scale", "gamma"}),
        "reward_shaping",
    )
    shaping_cfg = RewardShapingConfig(**shaping_raw)

    return ExperimentConfig(
        name=root.get("name", "swarmrl_experiment"),
        seed=root.get("seed", None),
        environment=env_cfg,
        model=model_cfg,
        training=train_cfg,
        checkpoint=ckpt_cfg,
        reward_shaping=shaping_cfg,
    )


def _validate_checkpoint_destination(config: ExperimentConfig) -> Path | None:
    if config.checkpoint.path is None:
        return None
    dest = _validate_path(config.checkpoint.path)
    if dest.exists() and dest.is_dir():
        raise IsADirectoryError(f"checkpoint path points to a directory: {dest}")
    if not dest.parent.is_dir():
        raise FileNotFoundError(
            f"checkpoint destination directory does not exist: {dest.parent}"
        )
    return dest


def run_experiment(
    config: ExperimentConfig | str | os.PathLike[str],
) -> ExperimentRunResult:
    """Run a configured multi-iteration PPO experiment via :func:`run_training_iteration`."""
    if isinstance(config, ExperimentConfig):
        cfg = config
    elif isinstance(config, (str, os.PathLike)):
        cfg = load_experiment_config(config)
    else:
        raise TypeError(
            "config must be an ExperimentConfig or path, "
            f"got {type(config).__name__}"
        )

    ckpt_dest = _validate_checkpoint_destination(cfg)

    sim_config = SimulationConfig(
        grid=GridConfig(
            width=cfg.environment.grid_width,
            height=cfg.environment.grid_height,
        ),
        num_drones=cfg.environment.num_drones,
        max_steps=cfg.environment.max_steps,
    )
    env: SwarmDisasterEnv = (
        SwarmDisasterEnv(sim_config)
        if cfg.reward_shaping.strategy == "none"
        else RewardShapedSwarmEnv(sim_config, cfg.reward_shaping)
    )

    action_gen: torch.Generator | None = None
    mb_gen: torch.Generator | None = None
    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
        action_gen = torch.Generator().manual_seed(cfg.seed + 1)
        mb_gen = torch.Generator().manual_seed(cfg.seed + 2)

    actor = DecentralizedActor(hidden_dim=cfg.model.actor_hidden_dim)
    critic = CentralizedCritic(hidden_dim=cfg.model.critic_hidden_dim)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=cfg.model.actor_lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.model.critic_lr)

    results: list[PPOTrainingIterationResult] = []
    last_ckpt_path: Path | None = None
    total_iters = cfg.training.iterations

    for idx in range(total_iters):
        should_save = ckpt_dest is not None and (
            cfg.checkpoint.save_every_iteration or idx == total_iters - 1
        )
        iter_ckpt = ckpt_dest if should_save else None
        iter_meta: dict[str, str] | None = None
        if should_save:
            iter_meta = {
                "experiment": cfg.name,
                "iteration": str(idx + 1),
                **cfg.checkpoint.metadata,
            }

        iter_seed = (cfg.seed + idx) if cfg.seed is not None else None
        res = run_training_iteration(
            env,
            actor,
            critic,
            actor_optimizer,
            critic_optimizer,
            rollout_steps=cfg.training.rollout_steps,
            epochs=cfg.training.epochs,
            minibatch_size=cfg.training.minibatch_size,
            gamma=cfg.training.gamma,
            gae_lambda=cfg.training.gae_lambda,
            normalize_advantages_enabled=cfg.training.normalize_advantages,
            advantage_norm_eps=cfg.training.advantage_norm_eps,
            clip_epsilon=cfg.training.clip_epsilon,
            value_loss_coef=cfg.training.value_loss_coef,
            entropy_coef=cfg.training.entropy_coef,
            max_grad_norm=cfg.training.max_grad_norm,
            shuffle=cfg.training.shuffle,
            seed=iter_seed,
            action_generator=action_gen,
            minibatch_generator=mb_gen,
            checkpoint_path=iter_ckpt,
            checkpoint_metadata=iter_meta,
        )
        results.append(res)
        if res.checkpoint_path is not None:
            last_ckpt_path = res.checkpoint_path

    return ExperimentRunResult(
        config=cfg,
        iteration_results=tuple(results),
        final_checkpoint_path=last_ckpt_path,
    )

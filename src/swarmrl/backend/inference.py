"""Safe PyTorch actor inference runner for the SwarmRL FastAPI backend."""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors import SafetensorError, safe_open

from swarmrl.learning.actor import NUM_ACTIONS, DecentralizedActor
from swarmrl.learning.checkpointing import load_checkpoint
from swarmrl.learning.critic import CentralizedCritic


def _resolve_within_allowed_dir(
    path: str | os.PathLike[str],
    allowed_dir: Path | None,
) -> Path:
    if isinstance(path, bool) or not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"path must be a str or PathLike, got {type(path).__name__}")
    raw = os.fspath(path)
    if not raw or not raw.strip():
        raise ValueError("checkpoint path must not be empty")
    candidate = Path(raw)
    if allowed_dir is not None:
        base = allowed_dir.resolve()
        resolved = (
            (base / candidate).resolve(strict=False)
            if not candidate.is_absolute()
            else candidate.resolve(strict=False)
        )
        if not resolved.is_relative_to(base):
            raise ValueError("checkpoint path escapes allowed checkpoint directory")
        return resolved
    return candidate.resolve(strict=False)


class PolicyInferenceRunner:
    """Thread-safe inference wrapper over ``DecentralizedActor`` for backend stepping."""

    def __init__(
        self,
        actor: DecentralizedActor | None = None,
        *,
        is_trained: bool = False,
        allowed_checkpoint_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if actor is not None and not isinstance(actor, DecentralizedActor):
            raise TypeError(
                f"actor must be a DecentralizedActor or None, got {type(actor).__name__}"
            )
        if not isinstance(is_trained, bool):
            raise TypeError(f"is_trained must be a bool, got {type(is_trained).__name__}")
        self._lock = threading.RLock()
        self._actor: DecentralizedActor | None = actor
        self._is_trained: bool = is_trained if actor is not None else False
        self._checkpoint_path: Path | None = None
        self._allowed_dir: Path | None = (
            Path(os.fspath(allowed_checkpoint_dir)).resolve()
            if allowed_checkpoint_dir is not None
            else None
        )

    @property
    def is_loaded(self) -> bool:
        """Return True when an actor model is available for inference."""
        with self._lock:
            return self._actor is not None

    @property
    def is_trained(self) -> bool:
        """Return True only when loaded from a verified checkpoint or marked trained."""
        with self._lock:
            return self._is_trained

    @property
    def actor_hidden_dim(self) -> int | None:
        """Return the loaded actor's hidden dimension, or None if unloaded."""
        with self._lock:
            return self._actor.hidden_dim if self._actor is not None else None

    @property
    def checkpoint_path(self) -> Path | None:
        """Return the loaded checkpoint path if loaded from disk, else None."""
        with self._lock:
            return self._checkpoint_path

    def load_from_checkpoint(
        self,
        path: str | os.PathLike[str],
        *,
        expected_metadata: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        """Validate and load a safetensors checkpoint atomically without mutating on error."""
        with self._lock:
            target = _resolve_within_allowed_dir(path, self._allowed_dir)
            if not target.exists():
                raise FileNotFoundError(f"checkpoint file does not exist: {target}")
            if not target.is_file():
                raise ValueError(f"checkpoint path is not a file: {target}")

            try:
                with safe_open(str(target), framework="pt", device="cpu") as reader:
                    raw_meta = reader.metadata()
            except (SafetensorError, OSError, RuntimeError, ValueError) as exc:
                raise ValueError(f"failed to read checkpoint metadata: {exc}") from exc

            if not raw_meta:
                raise ValueError("checkpoint is missing required metadata")

            try:
                actor_hidden = int(raw_meta["actor_hidden_dim"])
                critic_input = int(raw_meta["critic_input_dim"])
                critic_hidden = int(raw_meta["critic_hidden_dim"])
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"checkpoint metadata missing valid architecture dimensions: {exc}"
                ) from exc

            candidate_actor = DecentralizedActor(hidden_dim=actor_hidden)
            candidate_critic = CentralizedCritic(
                input_dim=critic_input,
                hidden_dim=critic_hidden,
            )
            loaded_meta = load_checkpoint(
                target,
                candidate_actor,
                candidate_critic,
                expected_metadata=expected_metadata,
            )

            self._actor = candidate_actor
            self._is_trained = True
            self._checkpoint_path = target
            return loaded_meta

    def select_actions(
        self,
        observations: Mapping[str, NDArray[np.int32]],
        active_agents: Sequence[str],
        *,
        deterministic: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, int]:
        """Select discrete actions for ``active_agents`` under ``torch.no_grad()``."""
        if not isinstance(deterministic, bool):
            raise TypeError(
                f"deterministic must be a bool, got {type(deterministic).__name__}"
            )
        if generator is not None and not isinstance(generator, torch.Generator):
            raise TypeError(
                f"generator must be a torch.Generator or None, got {type(generator).__name__}"
            )
        if not isinstance(observations, Mapping):
            raise TypeError(
                f"observations must be a mapping, got {type(observations).__name__}"
            )

        with self._lock:
            if self._actor is None:
                raise RuntimeError("no actor model loaded for inference")
            if not active_agents:
                return {}

            missing = [agent for agent in active_agents if agent not in observations]
            if missing:
                raise ValueError(f"observations missing active agents: {missing}")

            first_param = next(self._actor.parameters(), None)
            device = first_param.device if first_param is not None else torch.device("cpu")

            obs_tensors = [
                torch.as_tensor(observations[agent], dtype=torch.int32)
                for agent in active_agents
            ]
            obs_batch = torch.stack(obs_tensors, dim=0).to(device=device)

            was_training = self._actor.training
            try:
                self._actor.eval()
                with torch.no_grad():
                    logits = self._actor(obs_batch)
                    if not bool(torch.isfinite(logits).all().item()):
                        raise ValueError("actor produced non-finite logits during inference")

                    if deterministic:
                        chosen = torch.argmax(logits, dim=-1)
                    else:
                        probs = torch.softmax(logits, dim=-1)
                        chosen = torch.multinomial(
                            probs,
                            num_samples=1,
                            generator=generator,
                        ).squeeze(-1)
            finally:
                self._actor.train(was_training)

            actions: dict[str, int] = {}
            for idx, agent in enumerate(active_agents):
                act = int(chosen[idx].item())
                if not 0 <= act < NUM_ACTIONS:
                    raise ValueError(f"selected invalid action {act} for {agent!r}")
                actions[agent] = act
            return actions

"""Advantage normalization and minibatch index sampling utilities for PPO."""

import math
from collections.abc import Iterator

import torch


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def normalize_advantages(
    advantages: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Normalize a 1D batch of advantages using population std dev (correction=0).

    Computes ``(advantages - mean) / (std + eps)`` on the supplied batch only,
    preserving input dtype and device without mutating ``advantages``.
    """
    if not isinstance(advantages, torch.Tensor):
        raise TypeError(
            f"advantages must be a torch.Tensor, got {type(advantages).__name__}"
        )
    if not advantages.is_floating_point():
        raise TypeError(
            f"advantages must have a floating-point dtype, got {advantages.dtype}"
        )
    if advantages.ndim != 1:
        raise ValueError(
            f"advantages must be a 1D tensor, got {advantages.ndim}D"
        )
    if advantages.numel() == 0:
        raise ValueError("advantages must be non-empty")
    if not bool(torch.isfinite(advantages).all().item()):
        raise ValueError("advantages must contain only finite values")

    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError(f"eps must be numeric, got {type(eps).__name__}")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f"eps must be finite and > 0.0, got {eps}")

    mean = advantages.mean()
    std = advantages.std(correction=0)
    return (advantages - mean) / (std + eps_val)


def iter_minibatch_indices(
    num_samples: int,
    minibatch_size: int,
    *,
    shuffle: bool = True,
    generator: torch.Generator | None = None,
) -> Iterator[torch.Tensor]:
    """Yield 1D torch.long index tensors covering 0..num_samples-1 once per epoch.

    Retains the final incomplete minibatch when ``num_samples`` is not divisible
    by ``minibatch_size``. Uses ``generator`` exclusively when provided without
    modifying global RNG state.
    """
    count = _validate_positive_int(num_samples, "num_samples")
    batch_size = _validate_positive_int(minibatch_size, "minibatch_size")
    if not isinstance(shuffle, bool):
        raise TypeError(f"shuffle must be a bool, got {type(shuffle).__name__}")
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError(
            f"generator must be a torch.Generator or None, got {type(generator).__name__}"
        )

    def _generate() -> Iterator[torch.Tensor]:
        if shuffle:
            indices = torch.randperm(count, generator=generator, dtype=torch.long)
        else:
            indices = torch.arange(count, dtype=torch.long)
        for start in range(0, count, batch_size):
            yield indices[start : start + batch_size]

    return _generate()

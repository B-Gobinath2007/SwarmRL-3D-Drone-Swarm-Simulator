"""Unit tests for advantage normalization and PPO minibatch index sampling."""

import pytest
import torch

from swarmrl.learning import iter_minibatch_indices, normalize_advantages


def test_normalize_advantages_hand_calculated_and_zero_mean_unit_std() -> None:
    """Verify hand-calculated normalization, zero mean, unit pop std, and non-mutation."""
    # Batch [1.0, 3.0]: mean = 2.0, pop std = 1.0 -> with eps=1e-8 -> [-1.0, 1.0]
    adv = torch.tensor([1.0, 3.0], dtype=torch.float32)
    adv_before = adv.clone()
    normed = normalize_advantages(adv, eps=1e-8)

    assert torch.equal(adv, adv_before)
    assert normed.dtype == torch.float32
    assert normed.device == adv.device
    assert torch.allclose(normed, torch.tensor([-1.0, 1.0], dtype=torch.float32), atol=1e-6)
    assert float(normed.mean().item()) == pytest.approx(0.0, abs=1e-6)
    assert float(normed.std(correction=0).item()) == pytest.approx(1.0, abs=1e-6)

    # Preserve float64 dtype
    adv64 = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float64)
    normed64 = normalize_advantages(adv64)
    assert normed64.dtype == torch.float64
    assert float(normed64.mean().item()) == pytest.approx(0.0, abs=1e-12)
    assert float(normed64.std(correction=0).item()) == pytest.approx(1.0, abs=1e-7)


def test_normalize_advantages_single_and_constant_batches() -> None:
    """Single-element and constant-advantage batches yield finite zeros."""
    single = normalize_advantages(torch.tensor([42.0], dtype=torch.float32))
    assert single.shape == (1,)
    assert torch.isfinite(single).all()
    assert float(single.item()) == 0.0

    const = normalize_advantages(torch.tensor([5.0, 5.0, 5.0], dtype=torch.float32))
    assert torch.isfinite(const).all()
    assert torch.equal(const, torch.zeros(3, dtype=torch.float32))


def test_normalize_advantages_rejects_invalid_inputs() -> None:
    """Rejects non-tensor, non-float, multidimensional, empty, NaN/Inf, and bad eps."""
    with pytest.raises(TypeError):
        normalize_advantages([1.0, 2.0])  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        normalize_advantages(torch.tensor([1, 2], dtype=torch.int32))

    with pytest.raises(ValueError, match="1D"):
        normalize_advantages(torch.zeros((2, 2), dtype=torch.float32))

    with pytest.raises(ValueError, match="non-empty"):
        normalize_advantages(torch.empty(0, dtype=torch.float32))

    with pytest.raises(ValueError, match="finite"):
        normalize_advantages(torch.tensor([1.0, float("nan")], dtype=torch.float32))

    with pytest.raises(ValueError, match="finite"):
        normalize_advantages(torch.tensor([1.0, float("inf")], dtype=torch.float32))

    valid = torch.tensor([1.0, 2.0], dtype=torch.float32)
    for bad_eps in (0.0, -1e-5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="eps"):
            normalize_advantages(valid, eps=bad_eps)

    with pytest.raises(TypeError):
        normalize_advantages(valid, eps=True)


def test_iter_minibatch_indices_coverage_incomplete_tail_and_unshuffled() -> None:
    """Covers every index once, keeps incomplete tail, and orders sequentially when unshuffled."""
    batches = list(iter_minibatch_indices(num_samples=7, minibatch_size=3, shuffle=False))
    assert len(batches) == 3
    assert [len(b) for b in batches] == [3, 3, 1]
    for b in batches:
        assert b.dtype == torch.long
        assert b.ndim == 1
    assert torch.equal(torch.cat(batches), torch.arange(7, dtype=torch.long))


def test_iter_minibatch_indices_seeded_reproducibility_and_global_rng_isolation() -> None:
    """Identical generators match; distinct seeds can differ; global RNG state is untouched."""
    g1 = torch.Generator(device="cpu").manual_seed(123)
    g2 = torch.Generator(device="cpu").manual_seed(123)
    b1 = list(iter_minibatch_indices(20, 6, shuffle=True, generator=g1))
    b2 = list(iter_minibatch_indices(20, 6, shuffle=True, generator=g2))
    assert all(torch.equal(x, y) for x, y in zip(b1, b2, strict=True))
    assert sorted(torch.cat(b1).tolist()) == list(range(20))

    # Distinct seeds produce different permutations on 20 elements
    g3 = torch.Generator(device="cpu").manual_seed(456)
    b3 = list(iter_minibatch_indices(20, 6, shuffle=True, generator=g3))
    assert not torch.equal(torch.cat(b1), torch.cat(b3))

    # Dedicated generator must not alter global PyTorch RNG state
    torch.manual_seed(999)
    rng_state_before = torch.get_rng_state()
    _ = list(
        iter_minibatch_indices(
            15, 4, shuffle=True, generator=torch.Generator().manual_seed(1)
        )
    )
    assert torch.equal(torch.get_rng_state(), rng_state_before)


def test_iter_minibatch_indices_rejects_invalid_arguments_eagerly() -> None:
    """Invalid sizes, booleans, shuffle, and generator types raise immediately."""
    for bad in (0, -3, True, "5"):
        with pytest.raises((TypeError, ValueError)):
            iter_minibatch_indices(bad, 2)  # type: ignore[arg-type]
        with pytest.raises((TypeError, ValueError)):
            iter_minibatch_indices(5, bad)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        iter_minibatch_indices(5, 2, shuffle=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        iter_minibatch_indices(5, 2, generator="bad_gen")  # type: ignore[arg-type]

"""Unit tests for DecentralizedActor and CentralizedCritic CPU foundations."""

import pytest
import torch

from swarmrl.learning import (
    JOINT_STATE_DIM,
    NUM_ACTIONS,
    NUM_CELL_CATEGORIES,
    CentralizedCritic,
    DecentralizedActor,
)


def _sample_obs(seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, NUM_CELL_CATEGORIES, (5, 5), generator=gen, dtype=torch.int32)


def test_actor_single_and_batched_forward_shapes_and_finite_logits() -> None:
    """DecentralizedActor outputs finite (5,) and (batch, 5) unnormalized logits."""
    torch.manual_seed(42)
    actor = DecentralizedActor(hidden_dim=32)
    actor.eval()

    single = _sample_obs(1)
    single_logits = actor(single)
    assert single_logits.device.type == "cpu"
    assert single_logits.shape == (NUM_ACTIONS,)
    assert torch.isfinite(single_logits).all()

    batch_one = single.unsqueeze(0)
    batch_one_logits = actor(batch_one)
    assert batch_one_logits.shape == (1, NUM_ACTIONS)
    assert torch.allclose(batch_one_logits.squeeze(0), single_logits)

    batch = torch.stack([_sample_obs(1), _sample_obs(2), _sample_obs(3)], dim=0)
    batch_logits = actor(batch)
    assert batch_logits.shape == (3, NUM_ACTIONS)
    assert torch.isfinite(batch_logits).all()


def test_actor_eval_determinism_and_gradient_propagation() -> None:
    """Actor is deterministic in eval mode and propagates finite gradients."""
    torch.manual_seed(7)
    actor = DecentralizedActor(hidden_dim=32)
    obs = torch.stack([_sample_obs(4), _sample_obs(5)], dim=0)

    actor.eval()
    out_a = actor(obs)
    out_b = actor(obs)
    assert torch.equal(out_a, out_b)

    actor.train()
    actor.zero_grad()
    loss = actor(obs).pow(2).mean()
    loss.backward()
    grads = [p.grad for p in actor.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum().item()) > 0.0 for g in grads if g is not None)


def test_actor_rejects_invalid_dtypes_shapes_and_out_of_range_values() -> None:
    """DecentralizedActor rejects non-int dtypes, bad shapes, and invalid cell codes."""
    actor = DecentralizedActor()

    with pytest.raises(TypeError):
        actor(_sample_obs().float())

    with pytest.raises(TypeError):
        actor(torch.ones((5, 5), dtype=torch.bool))

    with pytest.raises(ValueError, match="shape"):
        actor(torch.zeros((4, 5), dtype=torch.int32))

    with pytest.raises(ValueError, match="shape"):
        actor(torch.zeros((0, 5, 5), dtype=torch.int32))

    with pytest.raises(ValueError, match="2D or 3D"):
        actor(torch.zeros((25,), dtype=torch.int32))

    bad_neg = _sample_obs()
    bad_neg[0, 0] = -1
    with pytest.raises(ValueError, match="encodings"):
        actor(bad_neg)

    bad_high = _sample_obs()
    bad_high[2, 2] = NUM_CELL_CATEGORIES
    with pytest.raises(ValueError, match="encodings"):
        actor(bad_high)


def test_critic_single_and_batched_forward_shapes_and_finite_values() -> None:
    """CentralizedCritic outputs finite (1,) and (batch, 1) scalar state values."""
    torch.manual_seed(42)
    critic = CentralizedCritic(input_dim=JOINT_STATE_DIM, hidden_dim=64)
    critic.eval()

    gen = torch.Generator(device="cpu").manual_seed(10)
    single_state = torch.rand((JOINT_STATE_DIM,), generator=gen, dtype=torch.float32)
    single_val = critic(single_state)
    assert single_val.device.type == "cpu"
    assert single_val.shape == (1,)
    assert torch.isfinite(single_val).all()

    batch_one_val = critic(single_state.unsqueeze(0))
    assert batch_one_val.shape == (1, 1)
    assert torch.allclose(batch_one_val.squeeze(0), single_val)

    batch_state = torch.rand((4, JOINT_STATE_DIM), generator=gen, dtype=torch.float32)
    batch_val = critic(batch_state)
    assert batch_val.shape == (4, 1)
    assert torch.isfinite(batch_val).all()


def test_critic_eval_determinism_and_gradient_propagation() -> None:
    """Critic is deterministic in eval mode and propagates finite gradients."""
    torch.manual_seed(11)
    critic = CentralizedCritic(input_dim=JOINT_STATE_DIM, hidden_dim=64)
    gen = torch.Generator(device="cpu").manual_seed(12)
    state = torch.rand((2, JOINT_STATE_DIM), generator=gen, dtype=torch.float32)

    critic.eval()
    assert torch.equal(critic(state), critic(state))

    critic.train()
    critic.zero_grad()
    loss = critic(state).pow(2).mean()
    loss.backward()
    grads = [p.grad for p in critic.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum().item()) > 0.0 for g in grads if g is not None)


def test_critic_rejects_invalid_dtypes_shapes_and_non_finite_values() -> None:
    """CentralizedCritic rejects non-float dtypes, wrong dimensions, and NaN/Inf."""
    critic = CentralizedCritic(input_dim=JOINT_STATE_DIM)

    with pytest.raises(TypeError):
        critic(torch.zeros((JOINT_STATE_DIM,), dtype=torch.int32))

    with pytest.raises(ValueError, match="shape"):
        critic(torch.zeros((JOINT_STATE_DIM - 1,), dtype=torch.float32))

    with pytest.raises(ValueError, match="shape"):
        critic(torch.zeros((0, JOINT_STATE_DIM), dtype=torch.float32))

    with pytest.raises(ValueError, match="1D or 2D"):
        critic(torch.zeros((1, 1, JOINT_STATE_DIM), dtype=torch.float32))

    nan_state = torch.zeros((JOINT_STATE_DIM,), dtype=torch.float32)
    nan_state[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        critic(nan_state)

    inf_state = torch.zeros((2, JOINT_STATE_DIM), dtype=torch.float32)
    inf_state[1, 5] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        critic(inf_state)

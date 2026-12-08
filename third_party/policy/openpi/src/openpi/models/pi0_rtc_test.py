"""Training-time real-time chunking of pi05: committed prefix, per-action flow time, masked loss."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import pi0_config

BATCH = 2


def _config(rtc_max_delay: int = 0) -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(
        pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", rtc_max_delay=rtc_max_delay
    )


def _model(config: pi0_config.Pi0Config):
    """A model with every parameter perturbed, so that the zero-initialised adaRMS projection reads the time."""
    graphdef, state = nnx.split(config.create(jax.random.key(0)))
    leaves, treedef = jax.tree.flatten(state)
    keys = jax.random.split(jax.random.key(1), len(leaves))
    leaves = [x + 0.05 * jax.random.normal(k, x.shape, x.dtype) for x, k in zip(leaves, keys, strict=True)]
    return nnx.merge(graphdef, jax.tree.unflatten(treedef, leaves))


def _inputs(config: pi0_config.Pi0Config):
    obs = config.fake_obs(BATCH)
    actions = jax.random.normal(jax.random.key(2), config.fake_act(BATCH).shape)
    noise = jax.random.normal(jax.random.key(3), actions.shape)
    return obs, actions, noise


def test_zero_length_prefix_samples_as_plain_chunk():
    config = _config()
    model = _model(config)
    obs, actions, noise = _inputs(config)
    plain = model.sample_actions(jax.random.key(4), obs, num_steps=3, noise=noise)
    zero = model.sample_actions(
        jax.random.key(4), obs, num_steps=3, noise=noise, action_prefix=actions, prefix_length=jnp.zeros(BATCH, int)
    )
    np.testing.assert_allclose(zero, plain, atol=1e-5)


def test_sample_keeps_committed_prefix_and_reads_it():
    config = _config()
    model = _model(config)
    obs, actions, noise = _inputs(config)
    plain = model.sample_actions(jax.random.key(4), obs, num_steps=3, noise=noise)
    out = model.sample_actions(
        jax.random.key(4), obs, num_steps=3, noise=noise, action_prefix=actions, prefix_length=jnp.array([5, 0])
    )
    np.testing.assert_array_equal(out[0, :5], actions[0, :5])
    # The predicted actions of the first sample depend on its prefix; the second sample has none.
    assert not np.allclose(out[0, 5:], plain[0, 5:], atol=1e-4)
    np.testing.assert_allclose(out[1], plain[1], atol=1e-5)


def test_prefix_needs_its_length():
    config = _config()
    model = _model(config)
    obs, actions, noise = _inputs(config)
    with pytest.raises(ValueError, match="go together"):
        model.sample_actions(jax.random.key(4), obs, num_steps=2, noise=noise, action_prefix=actions)


def test_loss_skips_committed_actions():
    config = _config(rtc_max_delay=20)
    model = _model(config)
    obs, actions, _ = _inputs(config)
    key = jax.random.key(5)
    loss = np.asarray(model.compute_loss(key, obs, actions, train=False))
    committed = np.asarray(model.sample_committed(jax.random.split(key, 4)[3], (BATCH,)))
    assert loss.shape == (BATCH, config.action_horizon)
    for row, mask in zip(loss, committed, strict=True):
        delay = int(mask.sum())
        assert mask[:delay].all() and not mask[delay:].any()
        assert (row[:delay] == 0).all() and (row[delay:] > 0).all()


def test_committed_delays_cover_the_range():
    model = _model(_config(rtc_max_delay=20))
    delays = np.asarray(model.sample_committed(jax.random.key(6), (4000,)).sum(-1))
    assert delays.min() == 0 and delays.max() == 20
    assert set(np.unique(delays)) == set(range(21))


def test_rtc_needs_pi05_and_a_delay_below_the_horizon():
    with pytest.raises(ValueError, match="pi05"):
        pi0_config.Pi0Config(rtc_max_delay=4)
    with pytest.raises(ValueError, match="rtc_max_delay"):
        pi0_config.Pi0Config(pi05=True, rtc_max_delay=50)

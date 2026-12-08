"""Policy.infer with a committed prefix: the prefix reaches the sampler, which keeps it."""

import jax
import numpy as np
import pytest

from openpi.models import pi0_config
from openpi.policies import policy as _policy


def _policy_and_obs():
    config = pi0_config.Pi0Config(
        pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", rtc_max_delay=20
    )
    model = config.create(jax.random.key(0))
    obs = jax.tree.map(lambda x: np.asarray(x)[0], config.fake_obs(1).to_dict())
    return _policy.Policy(model, sample_kwargs={"num_steps": 2}), obs, config


def test_the_committed_actions_come_back_unchanged():
    policy, obs, config = _policy_and_obs()
    chunk = np.random.default_rng(0).normal(size=(config.action_horizon, config.action_dim)).astype(np.float32)

    actions = policy.infer({**obs, "actions": chunk}, prefix_length=7)["actions"]

    np.testing.assert_array_equal(actions[:7], chunk[:7])
    assert not np.allclose(actions[7:], chunk[7:])


def test_a_prefix_length_needs_the_chunk():
    policy, obs, _ = _policy_and_obs()
    with pytest.raises(KeyError, match="actions"):
        policy.infer(obs, prefix_length=3)

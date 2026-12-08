import numpy as np
import pytest

from yam_abc_reproduce.deploy.servers.openpi_server import (
    ACTION_PREFIX,
    LAST_COMMAND,
    PREFIX_LENGTH,
    RemapPolicy,
)


class FakePolicy:
    def __init__(self):
        self.seen = None
        self.prefix_length = None

    def infer(self, obs, *, prefix_length=None):
        self.seen, self.prefix_length = obs, prefix_length
        return {"actions": np.zeros((1, 14))}


def _request(prefix: np.ndarray, length: int) -> dict:
    return {
        "images": {"top": np.zeros((2, 2, 3), np.uint8)},
        "state": np.ones(14),
        "prompt": "p",
        LAST_COMMAND: np.full(14, 2.0),
        ACTION_PREFIX: prefix,
        PREFIX_LENGTH: length,
    }


def _remap(policy, horizon: int = 6, max_prefix: int = 4) -> RemapPolicy:
    return RemapPolicy(
        policy, {}, "observation/", "observation/state", "observation/last_command",
        prefix_horizon=horizon, max_prefix=max_prefix,
    )


def test_the_prefix_opens_a_chunk_padded_with_the_last_command():
    policy = FakePolicy()
    prefix = np.arange(3 * 14, dtype=np.float32).reshape(3, 14)
    _remap(policy).infer(_request(prefix, 3))

    assert policy.prefix_length == 3
    chunk = policy.seen["actions"]
    assert chunk.shape == (6, 14)
    np.testing.assert_array_equal(chunk[:3], prefix)
    np.testing.assert_array_equal(chunk[3:], np.full((3, 14), 2.0))


def test_an_empty_prefix_commits_nothing():
    policy = FakePolicy()
    _remap(policy).infer(_request(np.zeros((0, 14)), 0))

    assert policy.prefix_length == 0
    np.testing.assert_array_equal(policy.seen["actions"], np.full((6, 14), 2.0))


@pytest.mark.parametrize(("rows", "length"), [(2, 3), (5, 5)], ids=["count differs", "over the trained range"])
def test_a_prefix_the_checkpoint_did_not_train_on_is_refused(rows, length):
    with pytest.raises(ValueError, match="committed prefix"):
        _remap(FakePolicy()).infer(_request(np.zeros((rows, 14)), length))


def test_a_prefix_needs_the_last_command():
    with pytest.raises(ValueError, match="last command"):
        RemapPolicy(FakePolicy(), {}, "observation/", prefix_horizon=6, max_prefix=4)


def test_without_a_prefix_horizon_the_request_goes_as_before():
    policy = FakePolicy()
    RemapPolicy(policy, {}, "observation/", "observation/state", "observation/last_command").infer(
        _request(np.zeros((1, 14)), 1)
    )
    assert policy.prefix_length is None
    assert "actions" not in policy.seen

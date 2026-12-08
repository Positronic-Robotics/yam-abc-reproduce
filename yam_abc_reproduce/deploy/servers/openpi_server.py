"""openpi (pi0 / pi0.5) policy server on the YAM-ABC-Reproduce wire protocol.

Needs the `openpi` group (uv sync --extra deploy --group openpi). Loads your trained
checkpoint via openpi's ``create_trained_policy`` and serves it with openpi's native
``WebsocketPolicyServer``, which already speaks the client's wire protocol -- so there
is no custom wire code here.

The only glue is a key remap: the client sends

    {"images": {<role>: HWC uint8}, "state": (S,), "prompt": str}

and, for a config whose state input is the last command, "last_command": (S,), the last
command sent to the arms.

while your trained config's Input transform expects the feature keys your LeRobot
dataset used (see data/formats/lerobot_format.py and your openpi TrainConfig). Bridge
the two with --image-key-map; a config already reading `images`/`state`/`prompt`
(aloha-style) needs no flag.

Run (cd third_party/policy/openpi for its sources; python from the repo's .venv):
    python <yam_abc_reproduce>/yam_abc_reproduce/deploy/servers/openpi_server.py \
        --config <your_train_config_name> \
        --checkpoint checkpoints/<your_config>/<exp>/<step> \
        --prompt "default instruction" --port 8000

    # remap YAM-ABC-Reproduce camera roles to your model's image keys, e.g.:
    #   --image-key-map top=cam_high,left=cam_left_wrist,right=cam_right_wrist
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np

# Serving fetches the PaliGemma tokenizer from gs://big_vision via gcsfs, whose aiohttp
# session ignores http_proxy without trust_env=True. Must be at module scope: fsspec reads
# FSSPEC_GS when imported, which happens under the `from openpi...` imports in main().
os.environ.setdefault("FSSPEC_GS", '{"session_kwargs": {"trust_env": true}}')

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("yam_abc_reproduce.deploy.openpi")

# The request field of the last command sent to the arms, in the layout of ``state``.
LAST_COMMAND = "last_command"
# The request fields of a committed prefix: the first actions of the next chunk, in the layout of ``state``, and their
# count. The model keeps them and predicts the rest of the chunk after them.
ACTION_PREFIX = "action_prefix"
PREFIX_LENGTH = "prefix_length"


def _parse_key_map(spec: str | None) -> dict[str, str]:
    if not spec:
        return {}
    out: dict[str, str] = {}
    for pair in spec.split(","):
        role, _, key = pair.partition("=")
        if not key:
            raise SystemExit(f"bad --image-key-map entry {pair!r}; use role=model_key")
        out[role.strip()] = key.strip()
    return out


class RemapPolicy:
    """Wrap an openpi Policy so it accepts the YAM-ABC-Reproduce observation dict.

    Renames image keys per ``image_key_map`` (role -> model key); passes
    ``state``/``prompt`` through. If your config expects images flattened as
    top-level ``observation/...`` keys instead of a nested ``images`` dict,
    set ``flatten_prefix`` and each image goes to
    ``f"{flatten_prefix}{model_key}"``. With ``last_command_key``, the request's
    ``last_command`` goes to that key, and a request without it is refused.

    With ``prefix_horizon`` (the chunk length) and ``max_prefix``, each request holds a committed prefix in
    ``action_prefix`` and ``prefix_length``. The prefix goes to ``actions``, padded to the chunk length with the last
    command, so that the policy's input transforms encode it as a training label.
    """

    def __init__(self, policy, image_key_map: dict[str, str], flatten_prefix: str | None,
                 state_key: str = "state", last_command_key: str | None = None,
                 prefix_horizon: int | None = None, max_prefix: int = 0):
        self._policy = policy
        self._map = image_key_map
        self._flatten = flatten_prefix
        self._state_key = state_key
        self._last_command_key = last_command_key
        self._prefix_horizon = prefix_horizon
        self._max_prefix = max_prefix
        if prefix_horizon is not None and last_command_key is None:
            raise ValueError("a committed prefix needs the last command, which pads the chunk")
        self.metadata = getattr(policy, "metadata", {})

    def _committed_chunk(self, obs: dict) -> tuple[np.ndarray, int]:
        length = int(obs[PREFIX_LENGTH])
        last = np.asarray(obs[LAST_COMMAND], dtype=np.float32)
        prefix = np.asarray(obs[ACTION_PREFIX], dtype=np.float32).reshape(-1, last.shape[-1])
        if len(prefix) != length or not 0 <= length <= self._max_prefix:
            raise ValueError(
                f"a committed prefix of {len(prefix)} actions with prefix_length {length}; "
                f"the checkpoint trained with 0 to {self._max_prefix}"
            )
        chunk = np.tile(last, (self._prefix_horizon, 1))
        chunk[:length] = prefix
        return chunk, length

    def infer(self, obs: dict) -> dict:
        images = obs.get("images", {})
        remapped = {self._map.get(role, role): np.asarray(img) for role, img in images.items()}
        model_obs: dict = {self._state_key: np.asarray(obs["state"], dtype=np.float32)}
        if self._last_command_key is not None:
            if LAST_COMMAND not in obs:
                raise KeyError(f"the request has no {LAST_COMMAND!r}: the state input needs it")
            model_obs[self._last_command_key] = np.asarray(obs[LAST_COMMAND], dtype=np.float32)
        if "prompt" in obs:
            model_obs["prompt"] = str(obs["prompt"])
        if self._flatten:
            for key, img in remapped.items():
                model_obs[f"{self._flatten}{key}"] = img
        else:
            model_obs["images"] = remapped
        if self._prefix_horizon is None:
            return self._policy.infer(model_obs)
        model_obs["actions"], length = self._committed_chunk(obs)
        return self._policy.infer(model_obs, prefix_length=length)

    def reset(self) -> None:
        if hasattr(self._policy, "reset"):
            self._policy.reset()


def main() -> None:
    p = argparse.ArgumentParser(description="openpi YAM-ABC-Reproduce websocket server")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--config", required=True, help="openpi TrainConfig name (config.get_config)")
    p.add_argument("--checkpoint", required=True, help="checkpoint dir (local or gs://)")
    p.add_argument(
        "--norm-stats-path",
        default=None,
        help="local norm_stats.json override for task-specific checkpoint assets",
    )
    p.add_argument("--prompt", default=None, help="default prompt if obs lacks one")
    p.add_argument("--device", default=None, help="pytorch device for torch checkpoints")
    p.add_argument(
        "--image-key-map",
        default=None,
        help="comma list role=model_key, e.g. top=cam_high,left=cam_left_wrist",
    )
    p.add_argument(
        "--flatten-prefix",
        default=None,
        help="if set, images go to top-level keys f'{prefix}{model_key}' "
        "(e.g. 'observation/') instead of a nested 'images' dict",
    )
    p.add_argument(
        "--state-key",
        default="state",
        help="key the model's Input transform reads state from (e.g. "
        "'observation/state' for the YAM-ABC-Reproduce YAM config; default 'state')",
    )
    p.add_argument(
        "--last-command-key",
        default=None,
        help="key the model's Input transform reads the last command from (e.g. "
        "'observation/last_command' for a YAM config with a last-command state input); "
        "if set, each request must hold 'last_command'",
    )
    p.add_argument(
        "--action-prefix",
        action="store_true",
        help="each request holds a committed prefix in 'action_prefix' and 'prefix_length'; needs a config trained "
        "with one (rtc_max_delay > 0) and --last-command-key",
    )
    args = p.parse_args()

    from openpi.policies import policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config as _config

    train_config = _config.get_config(args.config)
    norm_stats = None
    if args.norm_stats_path is not None:
        from openpi.shared import normalize

        norm_stats_path = Path(args.norm_stats_path).expanduser().resolve(strict=True)
        norm_stats = normalize.deserialize_json(norm_stats_path.read_text())
        log.info("loading normalization stats from %s", norm_stats_path)

    policy = policy_config.create_trained_policy(
        train_config,
        args.checkpoint,
        default_prompt=args.prompt,
        norm_stats=norm_stats,
        pytorch_device=args.device,
    )
    wrapped = RemapPolicy(
        policy,
        _parse_key_map(args.image_key_map),
        args.flatten_prefix,
        args.state_key,
        args.last_command_key,
        prefix_horizon=train_config.model.action_horizon if args.action_prefix else None,
        max_prefix=getattr(train_config.model, "rtc_max_delay", 0),
    )
    if args.action_prefix and not getattr(train_config.model, "rtc_max_delay", 0):
        raise SystemExit(f"--action-prefix needs a config trained with a committed prefix; {args.config} has none")

    # Expose the raw state dim (7 per arm) in metadata for the client's dim check (YAM configs).
    meta = {"backend": "openpi", "config": args.config, **wrapped.metadata}
    num_arms = getattr(train_config.data, "num_arms", None)
    if num_arms is not None:
        meta["state_dim"] = 7 * num_arms

    # Warm-up inference: trigger the XLA JIT compile now rather than on the first live request.
    try:
        import time as _time
        n_arms = getattr(train_config.data, "num_arms", None) or 2
        dummy = {
            "images": {role: np.zeros((480, 640, 3), dtype=np.uint8)
                       for role in _parse_key_map(args.image_key_map)},
            "state": np.zeros(7 * n_arms, dtype=np.float32),
            "prompt": args.prompt or "warmup",
        }
        if args.last_command_key is not None:
            dummy[LAST_COMMAND] = np.zeros(7 * n_arms, dtype=np.float32)
        if args.action_prefix:
            dummy[ACTION_PREFIX] = np.zeros((0, 7 * n_arms), dtype=np.float32)
            dummy[PREFIX_LENGTH] = 0
        log.info("warm-up inference (JIT compile, may take 1-2 min)...")
        t0 = _time.time()
        wrapped.infer(dummy)
        log.info("warm-up done in %.1f s", _time.time() - t0)
    except Exception as e:  # noqa: BLE001
        log.warning("warm-up inference failed (continuing): %s", e)

    log.info("serving openpi config=%s on %s:%d", args.config, args.host, args.port)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=wrapped,
        host=args.host,
        port=args.port,
        metadata=meta,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()

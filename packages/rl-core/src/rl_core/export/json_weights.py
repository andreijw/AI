"""
Write a discrete :class:`~rl_core.agents.inference.InferencePolicy` as one JSON file that a small
reader in any language can run (the first is a C# helper with no packages beyond .NET's own), and
check it by reading it back. ``docs/json-weights.md`` specifies the format.

The normalisation runs in float64 and the layers in float32: an observation entry that hardly
changed in training has a scale near 1e-4, which magnifies a float32 mean's rounding past the
tolerance. The weights are written as the shortest decimals that give back the same float32.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt

from rl_core.agents.inference import DenseLayer, InferencePolicy
from rl_core.agents.observation_normalizer import CLIP
from rl_core.export.float32 import finite_float32
from rl_core.export.verify import ATOL, RTOL, VerificationReport, compare, near_ties

__all__ = ["render_json_weights", "verify_json_weights"]

FORMAT = "rl_core.mlp"
VERSION = 1
ROLLOUT_CASES = 64
CLIP_CASES = 8
# A case is kept only if its two largest outputs are this many tolerances apart: a reader may be one
# tolerance off on each, so a gap of two can already flip a correct reader's action.
TIE_MARGIN = 10.0


def _float32_decimal(value: float) -> float:
    """The float64 that prints as the shortest decimal of ``value`` rounded to float32."""
    return float(str(finite_float32(value)))


def _matrix(rows: Iterable[Iterable[float]]) -> str:
    """A flat JSON array of float32 values, one row of the matrix to a line."""
    lines = [", ".join(json.dumps(_float32_decimal(v)) for v in row) for row in rows]
    return "[\n" + ",\n".join(lines) + "\n]"


def _object(fields: dict[str, str]) -> str:
    """A JSON object of already rendered values, one field to a line."""
    return "{\n" + ",\n".join(f"{json.dumps(k)}: {v}" for k, v in fields.items()) + "\n}"


def _layer(layer: DenseLayer) -> str:
    return _object(
        {
            "inputs": json.dumps(layer.inputs),
            "outputs": json.dumps(layer.outputs),
            "activation": json.dumps("relu" if layer.relu else "linear"),
            "weights": _matrix(layer.weight.T),
            "biases": _matrix([layer.bias]),
        }
    )


def _usable(policy: InferencePolicy, observations: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """The observations (B, input), as float32, whose greedy action is clear of a tie."""
    obs = np.asarray(observations, dtype=np.float32).reshape(-1, policy.input_dim)
    return obs[~near_ties(policy.outputs(obs), margin=TIE_MARGIN)]


def _spread(rows: npt.NDArray[np.float32], count: int) -> npt.NDArray[np.float32]:
    """At most ``count`` of ``rows``, evenly spaced from the first to the last."""
    picks = np.linspace(0, len(rows) - 1, min(count, len(rows)))
    return rows[picks.round().astype(int)]


def _past_the_clip(
    policy: InferencePolicy, rows: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """``rows`` with every other entry pushed to twice the clip, above and below the mean in turn;
    the entries left alone still test the mean and the scale."""
    assert policy.obs_mean is not None and policy.obs_scale is not None
    row, entry = np.indices(rows.shape)
    side = np.where(row // 2 % 2 == 0, 1.0, -1.0)
    pushed = policy.obs_mean + side * 2.0 * CLIP * policy.obs_scale
    return np.where((row + entry) % 2 == 0, pushed, rows).astype(np.float32)


def _checks(policy: InferencePolicy, observations: npt.ArrayLike) -> str:
    """The cases a reader's own test runs, with the outputs and actions it should get."""
    groups = [_spread(_usable(policy, observations), ROLLOUT_CASES)]
    if policy.normalizes:
        groups.append(_usable(policy, _past_the_clip(policy, groups[0]))[:CLIP_CASES])
    if not all(len(group) for group in groups):
        raise ValueError(
            "no observation to check a reader on: every one leaves the two best actions nearly tied"
        )
    rows = np.concatenate(groups)
    outputs = policy.outputs(rows)
    cases = [
        json.dumps(
            {
                "observation": [_float32_decimal(v) for v in row],
                "outputs": out.tolist(),
                "action": int(np.argmax(out)),
            }
        )
        for row, out in zip(rows, outputs, strict=True)
    ]
    return _object(
        {
            "atol": json.dumps(ATOL),
            "rtol": json.dumps(RTOL),
            "cases": "[\n" + ",\n".join(cases) + "\n]",
        }
    )


def render_json_weights(
    policy: InferencePolicy,
    source: str | None = None,
    observations: npt.ArrayLike | None = None,
) -> str:
    """
    The JSON file for ``policy``: the same policy and observations give the same text.

    Args:
        policy: The policy to export; its head must be ``argmax``.
        source: A line naming where the policy came from (a checkpoint and its hash).
        observations: Observations (B, input) from the environment. Given, the file carries cases
            chosen from them, with the outputs and actions a reader should get.

    Raises:
        ValueError: For a continuous policy, a weight float32 cannot hold, or observations that
            leave no case clear of a tie.
    """
    if not policy.discrete:
        raise ValueError(
            f"the JSON weights hold a discrete policy only, not one with the {policy.head} head"
        )
    normalization = "null"
    if policy.obs_mean is not None and policy.obs_scale is not None:
        normalization = _object(
            {
                "mean": json.dumps(policy.obs_mean.tolist()),
                "scale": json.dumps(policy.obs_scale.tolist()),
                "clip": json.dumps(float(CLIP)),
            }
        )
    fields = {
        "format": json.dumps(FORMAT),
        "version": json.dumps(VERSION),
        "agent": json.dumps(policy.agent_name),
        "source": json.dumps(source or ""),
        "observation_settings": json.dumps(dict(policy.observation_settings), sort_keys=True),
        "input_dim": json.dumps(policy.input_dim),
        "output_dim": json.dumps(policy.output_dim),
        "head": json.dumps(policy.head),
        "normalization": normalization,
        "layers": "[\n" + ",\n".join(_layer(layer) for layer in policy.layers) + "\n]",
    }
    if observations is not None:
        fields["checks"] = _checks(policy, observations)
    return _object(fields) + "\n"


def _run(data: dict[str, Any], observations: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """The outputs the file gives on ``observations``, from its numbers alone."""
    x = observations
    normalization = data["normalization"]
    if normalization is not None:
        z = (x.astype(np.float64) - normalization["mean"]) / normalization["scale"]
        x = np.clip(z, -normalization["clip"], normalization["clip"]).astype(np.float32)
    for layer in data["layers"]:
        weights = np.array(layer["weights"], dtype=np.float32)
        x = x @ weights.reshape(layer["outputs"], layer["inputs"]).T
        x = x + np.array(layer["biases"], dtype=np.float32)
        if layer["activation"] == "relu":
            x = np.maximum(x, np.float32(0.0))
    return x


def verify_json_weights(
    text: str, policy: InferencePolicy, observations: npt.ArrayLike
) -> VerificationReport:
    """
    Read ``text`` back, run it as the format specifies, and compare it with ``policy`` computed in
    float64 on ``observations`` (B, input), and with the cases the file carries.
    """
    data = json.loads(text)
    obs = np.asarray(observations, dtype=np.float32).reshape(-1, policy.input_dim)
    expected_outputs = policy.outputs(obs)
    expected_actions = np.asarray(policy.act(obs))
    cases = data.get("checks", {}).get("cases", [])
    if cases:
        stored = np.array([c["observation"] for c in cases], dtype=np.float32)
        obs = np.concatenate([obs, stored])
        expected_outputs = np.concatenate([expected_outputs, [c["outputs"] for c in cases]])
        expected_actions = np.concatenate([expected_actions, [c["action"] for c in cases]])
    outputs = _run(data, obs)
    return compare(
        expected_outputs, expected_actions, outputs, outputs.argmax(axis=1), True, target="JSON"
    )

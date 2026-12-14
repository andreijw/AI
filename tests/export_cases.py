"""The agents and exporters the export tests share: ``tests/test_export.py`` (the NumPy reference, the C
header and the checks common to every format), ``tests/test_export_onnx.py`` (the ONNX model) and
``tests/test_export_json.py`` (the JSON weights)."""

import numpy as np
import pytest

from rl_core.agents import (
    ActorCriticAgent,
    ContinuousActorCriticAgent,
    ContinuousPPOAgent,
    DDPGAgent,
    DQNAgent,
    PPOAgent,
    ReinforceAgent,
    SACAgent,
    TD3Agent,
)
from rl_core.agents.inference import DenseLayer
from rl_core.export import c_header, json_weights, onnx_model, verify
from tests.helpers import minimal_config, needs_cc, needs_onnx, run_main

OBS_DIM = 5
BOUNDS = {"action_low": [-2.0, -0.5], "action_high": [2.0, 1.5]}
DISCRETE = [
    (ReinforceAgent, {"seed": 3, "hidden_dim": 6}),
    (ActorCriticAgent, {"seed": 3, "hidden_dim": 6}),
    (PPOAgent, {"seed": 3, "hidden_dim": 6}),
    (PPOAgent, {"seed": 3, "hidden_dim": 6, "normalize_observations": True}),
    (DQNAgent, {"seed": 3, "hidden_dim": 6}),
    (DQNAgent, {"seed": 3, "hidden_dim": 6, "dueling": True}),
    (DQNAgent, {"seed": 3, "hidden_dim": 6, "normalize_observations": True}),
]
CONTINUOUS = [
    (ContinuousActorCriticAgent, {"seed": 3, "hidden_dim": 6}),
    (ContinuousActorCriticAgent, {"seed": 3, "hidden_dim": 6, "bounded_mean": True, **BOUNDS}),
    (ContinuousPPOAgent, {"seed": 3, "hidden_dim": 6, **BOUNDS}),
    (ContinuousPPOAgent, {"seed": 3, "hidden_dim": 6, "normalize_observations": True, **BOUNDS}),
    (DDPGAgent, {"seed": 3, "hidden_sizes": [7, 5], **BOUNDS}),
    (DDPGAgent, {"seed": 3, "hidden_sizes": [7, 5], "normalize_observations": True, **BOUNDS}),
    (TD3Agent, {"seed": 3, "hidden_sizes": [6], **BOUNDS}),
    (SACAgent, {"seed": 3, "hidden_sizes": [7, 5], **BOUNDS}),
    (SACAgent, {"seed": 3, "hidden_sizes": [6], "normalize_observations": True, **BOUNDS}),
]
EXPORTABLE = DISCRETE + CONTINUOUS
# Cases whose action passes through tanh or whose input is normalised: huge inputs must saturate.
SQUASHING = [
    c for c in EXPORTABLE if c[1].get("bounded_mean") or c[1].get("normalize_observations")
]
SQUASHING += [c for c in CONTINUOUS if c[0] in (DDPGAgent, SACAgent)]
NORMALISING = [c for c in EXPORTABLE if c[1].get("normalize_observations")]


def case_id(case):
    cls, config = case
    options = [k for k in ("dueling", "bounded_mean", "normalize_observations") if config.get(k)]
    return "-".join([cls.__name__, *options])


def action_dim(cls):
    return 3 if any(cls is c for c, _ in DISCRETE) else 2


def random_observations(n=200, seed=0, scale=1.5):
    return np.random.default_rng(seed).normal(0.0, scale, size=(n, OBS_DIM)).astype(np.float32)


def make_agent(cls, config):
    """An agent with its initial weights; a normalising one has seen 300 shifted observations, so
    its statistics are far from the identity."""
    agent = cls(observation_dim=OBS_DIM, action_dim=action_dim(cls), config=dict(config))
    if config.get("normalize_observations"):
        for obs in random_observations(300, seed=9, scale=3.0) + 2.0:
            agent.normalize_observation(obs, training=True)
    return agent


def constant_entry_policy(value):
    """A normalising policy whose second observation entry was always ``value`` in training, so its
    scale collapsed (to a few 1e-4, or 0.03 for a large value), and observations of the same kind."""
    agent = PPOAgent(
        observation_dim=OBS_DIM,
        action_dim=3,
        config={"seed": 3, "hidden_dim": 64, "normalize_observations": True},
    )
    observations = random_observations(2500)
    observations[:, 1] = value
    for obs in observations[:2000]:
        agent.normalize_observation(obs, training=True)
    policy = agent.inference_policy()
    assert policy.obs_scale.min() < 0.05, "the fixture should have a collapsed scale"
    return policy, observations[2000:]


def dense_layer(n_in, n_out, relu=True, value=0.1):
    return DenseLayer(weight=np.full((n_in, n_out), value), bias=np.zeros(n_out), relu=relu)


def make_checkpoint(tmp_path, cls=PPOAgent, config=None):
    """A checkpoint for the 4-observation, 2-action environment of ``minimal_config``."""
    path = str(tmp_path / "agent.pt")
    cls(observation_dim=4, action_dim=2, config=config or {}).save(path)
    return path


OUTPUT_NAMES = {"c": "policy_weights.h", "onnx": "policy.onnx", "json": "policy.json"}


def run_export(
    tmp_path, monkeypatch, export_format="c", agent_type="ppo", extra=(), checkpoint=None
):
    """Run export.py on ``minimal_config``; returns the --output path (tmp_path/out/...). C passes
    no --format, so the C tests run the default."""
    output = tmp_path / "out" / OUTPUT_NAMES[export_format]
    chosen = [] if export_format == "c" else ["--format", export_format]
    run_main(
        ["--config", minimal_config(tmp_path), "--agent-type", agent_type, *chosen]
        + ["--checkpoint", checkpoint or make_checkpoint(tmp_path), "--output", str(output)]
        + list(extra),
        monkeypatch,
        module="export",
    )
    return output


def check_c(policy, observations, workdir):
    """Compile the policy's C header (warnings are errors) and compare it with NumPy."""
    header = c_header.render_c_header(policy)
    return verify.verify_c_header(header, policy, observations, workdir=workdir, werror=True)


def check_onnx(policy, observations, workdir):
    """Run the policy's ONNX model in onnxruntime and compare it with NumPy."""
    return onnx_model.verify_onnx_model(onnx_model.render_onnx_model(policy), policy, observations)


def check_json(policy, observations, workdir):
    """Read the policy's JSON weights back, run them as specified and compare with NumPy."""
    text = json_weights.render_json_weights(policy)
    return json_weights.verify_json_weights(text, policy, observations)


# Each exporter as (policy, observations, workdir) -> VerificationReport, for the checks every
# format must pass. JSON holds discrete policies only.
_C = ("c", check_c, needs_cc)
_ONNX = ("onnx", check_onnx, needs_onnx)
_JSON = ("json", check_json, ())
EXPORTERS = [pytest.param(check, marks=marks, id=name) for name, check, marks in (_C, _ONNX)]
DISCRETE_EXPORTERS = [*EXPORTERS, pytest.param(check_json, id="json")]


def exporter_cases(cases):
    """(exporter, case) for every format that holds the case."""
    return [
        pytest.param(check, case, marks=marks, id=f"{name}-{case_id(case)}")
        for name, check, marks in (_C, _ONNX, _JSON)
        for case in cases
        if name != "json" or case in DISCRETE
    ]

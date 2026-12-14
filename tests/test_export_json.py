"""Tests for the JSON weights (``rl_core.export.json_weights``) and ``export.py --format json``. The checks
every format shares are in ``tests/test_export.py``."""

import hashlib
import json
import math

import numpy as np
import pytest

from rl_core.agents import DDPGAgent, DQNAgent, PPOAgent
from rl_core.agents.inference import DenseLayer, InferencePolicy
from rl_core.export import json_weights, verify
from tests.export_cases import (
    BOUNDS,
    DISCRETE,
    OBS_DIM,
    case_id,
    dense_layer,
    make_agent,
    random_observations,
    run_export,
)

PLAIN = (PPOAgent, {"seed": 3, "hidden_dim": 6})
NORMALISING = (PPOAgent, {"seed": 3, "hidden_dim": 6, "normalize_observations": True})


def _export(case=PLAIN, observations=None, source=None):
    policy = make_agent(*case).inference_policy()
    text = json_weights.render_json_weights(policy, source=source, observations=observations)
    return policy, text, json.loads(text)


def _linear_policy(weight, bias=None, **kwargs):
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.zeros(weight.shape[1]) if bias is None else np.asarray(bias)
    return InferencePolicy(layers=(DenseLayer(weight, bias, relu=False),), head="argmax", **kwargs)


# ---------------------------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------------------------


def test_the_file_describes_the_network():
    agent = make_agent(*PLAIN)
    agent.record_observation_settings({"frame_stack": 4}, {"frame_stack": 1})
    data = json.loads(
        json_weights.render_json_weights(agent.inference_policy(), source="agent.pt (sha256 abc)")
    )
    assert (data["format"], data["version"]) == ("rl_core.mlp", 1)
    assert (data["agent"], data["source"]) == ("PPOAgent", "agent.pt (sha256 abc)")
    assert data["observation_settings"]["frame_stack"] == 4
    assert (data["input_dim"], data["output_dim"], data["head"]) == (OBS_DIM, 3, "argmax")
    assert data["normalization"] is None, "an agent that does not normalise says so with null"
    shapes = [(la["inputs"], la["outputs"], la["activation"]) for la in data["layers"]]
    assert shapes[0] == (OBS_DIM, 6, "relu") and shapes[-1] == (6, 3, "linear")
    assert "checks" not in data, "no observations were given, so there are no cases"
    _, _, unnamed = _export()
    assert unnamed["source"] == "", "no source is an empty string: a reader refuses null"


def test_weights_are_stored_by_output_then_input():
    """Two inputs, three outputs: output j's weights are entries 2j and 2j + 1."""
    policy = _linear_policy([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], bias=[7.0, 8.0, 9.0])
    layer = json.loads(json_weights.render_json_weights(policy))["layers"][0]
    assert layer["weights"] == [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    assert layer["biases"] == [7.0, 8.0, 9.0]


def test_weights_round_trip_float32_and_statistics_float64():
    policy, _, data = _export(NORMALISING)
    for layer, written in zip(policy.layers, data["layers"], strict=True):
        np.testing.assert_array_equal(
            np.array(written["weights"], dtype=np.float32), layer.weight.T.ravel().astype("f4")
        )
        np.testing.assert_array_equal(
            np.array(written["biases"], dtype=np.float32), layer.bias.astype("f4")
        )
    np.testing.assert_array_equal(data["normalization"]["mean"], policy.obs_mean)
    np.testing.assert_array_equal(data["normalization"]["scale"], policy.obs_scale)
    assert data["normalization"]["clip"] == 10.0


def test_weights_are_written_as_the_shortest_float32_decimal():
    text = json_weights.render_json_weights(_linear_policy([[0.1, 1e-7]]))
    assert "\n0.1,\n1e-07\n" in text, "0.1, not float64's 0.10000000149011612"


def test_the_bytes_are_reproducible_and_plain():
    observations = random_observations(100)
    _, first, _ = _export(NORMALISING, observations, source="modèle.pt")
    _, second, _ = _export(NORMALISING, observations, source="modèle.pt")
    assert first == second
    assert first.isascii() and "\r" not in first and first.endswith("}\n")


def test_a_continuous_policy_is_refused():
    policy = make_agent(DDPGAgent, {"seed": 3, "hidden_sizes": [4], **BOUNDS}).inference_policy()
    with pytest.raises(ValueError, match="discrete"):
        json_weights.render_json_weights(policy)


def test_a_weight_beyond_float32_is_refused():
    with pytest.raises(ValueError, match="float32"):
        json_weights.render_json_weights(_linear_policy([[1e39, 1.0]]))


# ---------------------------------------------------------------------------------------------
# Running it back
# ---------------------------------------------------------------------------------------------


def test_an_observation_that_never_changed_in_training_still_exports():
    """Its scale falls to about 1e-4, which magnifies the mean's float32 rounding past the tolerance:
    the normalisation has to run in float64."""
    agent = PPOAgent(
        observation_dim=OBS_DIM,
        action_dim=3,
        config={"seed": 3, "hidden_dim": 64, "normalize_observations": True},
    )
    observations = random_observations(2500)
    observations[:, 1] = 0.7
    for obs in observations[:2000]:
        agent.normalize_observation(obs, training=True)
    policy = agent.inference_policy()
    assert policy.obs_scale.min() < 1e-3, "the fixture should have a collapsed scale"
    text = json_weights.render_json_weights(policy, observations=observations[2000:])
    report = json_weights.verify_json_weights(text, policy, observations[2000:])
    assert report.passed, report.summary()
    assert report.worst_tolerance_share < 0.5, report.summary()


def _edited(text, edit):
    data = json.loads(text)
    edit(data)
    return json.dumps(data)


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["layers"][0]["weights"].__setitem__(0, d["layers"][0]["weights"][0] + 0.5),
        lambda d: d["layers"][-1]["biases"].__setitem__(0, d["layers"][-1]["biases"][0] + 0.5),
        lambda d: d["normalization"]["mean"].__setitem__(0, d["normalization"]["mean"][0] + 0.5),
        lambda d: d["checks"]["cases"][0]["outputs"].__setitem__(0, 99.0),
        lambda d: d["checks"]["cases"][0].__setitem__("action", -1),
    ],
    ids=["weight", "bias", "mean", "case-output", "case-action"],
)
def test_verification_reads_the_file_not_the_policy(edit):
    observations = random_observations(50)
    policy, text, _ = _export(NORMALISING, observations)
    assert json_weights.verify_json_weights(text, policy, observations).passed
    report = json_weights.verify_json_weights(_edited(text, edit), policy, observations)
    assert not report.passed, "a changed file should fail against the policy"
    assert report.target == "JSON"


# ---------------------------------------------------------------------------------------------
# The cases in the file
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", DISCRETE, ids=[case_id(c) for c in DISCRETE])
def test_cases_hold_the_policys_outputs_and_actions(case):
    policy, _, data = _export(case, random_observations(300))
    checks = data["checks"]
    assert (checks["atol"], checks["rtol"]) == (verify.ATOL, verify.RTOL)
    assert 64 <= len(checks["cases"]) <= 72
    for stored in checks["cases"]:
        observation = np.array(stored["observation"], dtype=np.float32)
        np.testing.assert_allclose(stored["outputs"], policy.outputs(observation), rtol=1e-12)
        assert stored["action"] == policy.act(observation)


def test_cases_are_spread_over_the_whole_rollout():
    observations = random_observations(1000)
    _, _, data = _export(PLAIN, observations)
    first_entries = [c["observation"][0] for c in data["checks"]["cases"]]
    rows = [int(np.flatnonzero(observations[:, 0] == np.float32(v))[0]) for v in first_entries]
    assert len(rows) == 64
    assert rows[0] < 20 and rows[-1] > 980 and max(np.diff(rows)) < 40, rows


def test_a_short_rollout_gives_every_observation_once():
    _, _, data = _export(PLAIN, random_observations(5))
    assert len({tuple(c["observation"]) for c in data["checks"]["cases"]}) == 5


def test_a_normalising_policy_has_cases_past_the_clip():
    """Both sides of the clip, and never every entry: the others still test the mean and scale."""
    policy, _, data = _export(NORMALISING, random_observations(300))
    observations = np.array([c["observation"] for c in data["checks"]["cases"]])
    z = (observations - policy.obs_mean) / policy.obs_scale
    past = np.abs(z) > 10.0
    assert past.any(axis=1).sum() == 8
    assert not past.all(axis=1).any()
    assert (z > 10.0).any() and (z < -10.0).any()


def test_near_ties_are_left_out_with_a_wide_margin():
    """A correct float32 reader may be a tolerance off on each of two outputs, so a gap of a few
    tolerances could still flip its action. Output gaps here are the observation itself: about 2,
    8 and 1,000 tolerances (one tolerance is 1e-5 around zero)."""
    policy = _linear_policy([[1.0, 0.0]])
    observations = np.array([[2e-5], [8e-5], [1e-2], [-1e-2]], dtype=np.float32)
    cases = json.loads(json_weights.render_json_weights(policy, observations=observations))[
        "checks"
    ]["cases"]
    kept = [c["observation"][0] for c in cases]
    np.testing.assert_allclose(kept, [1e-2, -1e-2])


def test_near_ties_are_dropped_before_the_spread_is_chosen():
    policy = _linear_policy([[1.0, 0.0]])
    observations = np.zeros((1000, 1), dtype=np.float32)
    observations[::10, 0] = np.linspace(1.0, 2.0, 100)
    text = json_weights.render_json_weights(policy, observations=observations)
    assert len(json.loads(text)["checks"]["cases"]) == 64


def test_near_ties_among_the_cases_past_the_clip_are_left_out():
    """Action 0 scores the first normalised input, action 1 always 10: an input pushed past the upper
    clip ties them exactly."""
    policy = _linear_policy(
        [[1.0, 0.0], [0.0, 0.0]], bias=[0.0, 10.0], obs_mean=np.zeros(2), obs_scale=np.ones(2)
    )
    observations = random_observations(100)[:, :2]
    text = json_weights.render_json_weights(policy, observations=observations)
    cases = json.loads(text)["checks"]["cases"]
    assert len(cases) == 72, "8 cases past the clip should remain once the tied ones are dropped"
    assert all(abs(c["outputs"][0] - c["outputs"][1]) > 1e-3 for c in cases), "a tied case was kept"


def test_no_usable_case_is_an_error():
    tied = InferencePolicy(layers=(dense_layer(OBS_DIM, 4, relu=False, value=0.0),), head="argmax")
    with pytest.raises(ValueError, match="no observation"):
        json_weights.render_json_weights(tied, observations=random_observations(20))


# ---------------------------------------------------------------------------------------------
# export.py --format json
# ---------------------------------------------------------------------------------------------


def test_export_writes_verified_json(tmp_path, monkeypatch, capsys):
    output = run_export(tmp_path, monkeypatch, "json", extra=["--verify-episodes", "1"])
    data = json.loads(output.read_bytes())
    assert "JSON verification passed" in capsys.readouterr().out
    assert data["checks"]["cases"], "a checked export should carry its cases"
    digest = hashlib.sha256((tmp_path / "agent.pt").read_bytes()).hexdigest()
    assert digest in data["source"], "the file should name the checkpoint it came from"


def test_export_writes_json_without_a_compiler(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "find_c_compiler", lambda: None)
    assert run_export(tmp_path, monkeypatch, "json", extra=["--verify-episodes", "1"]).exists()


def test_export_writes_unchecked_json_without_cases(tmp_path, monkeypatch):
    output = run_export(tmp_path, monkeypatch, "json", extra=["--verify-episodes", "0"])
    assert "checks" not in json.loads(output.read_bytes())


def test_export_keeps_no_json_that_failed_verification(tmp_path, monkeypatch, capsys):
    real = json_weights.verify_json_weights

    def on_a_broken_file(text, policy, observations):
        return real(
            _edited(text, lambda d: d["layers"][-1]["biases"].__setitem__(0, 1e3)),
            policy,
            observations,
        )

    monkeypatch.setattr(json_weights, "verify_json_weights", on_a_broken_file)
    with pytest.raises(SystemExit) as stop:
        run_export(tmp_path, monkeypatch, "json", extra=["--verify-episodes", "1"])
    assert stop.value.code == 1
    assert not (tmp_path / "out" / "policy.json").exists()
    assert "JSON weights" in capsys.readouterr().err


def test_dueling_dqn_is_one_network_in_the_file():
    config = {"seed": 3, "hidden_dim": 6, "dueling": True}
    policy, _, data = _export((DQNAgent, config))
    assert math.prod(layer.outputs for layer in policy.layers) == math.prod(
        layer["outputs"] for layer in data["layers"]
    )
    assert data["output_dim"] == 3

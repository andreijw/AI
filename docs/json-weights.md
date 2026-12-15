# JSON weights: the format

`python export.py --format json` writes a trained discrete policy as one JSON file, for a program that runs the policy
with a small reader of its own instead of a C compiler or an ONNX runtime. This page is the whole contract: a reader
written from it alone gives the policy's actions. How to export is in
[usage.md](usage.md#export-a-trained-agent-to-json).

## The file

One JSON object in ASCII, with LF line ends. Line breaks and field order carry no meaning.

The shape of it, with `...` for the numbers left out:

```text
{
"format": "rl_core.mlp",
"version": 1,
"agent": "PPOAgent",
"source": "agent_episode_600.pt (sha256 ...)",
"observation_settings": {"mask_velocity": false},
"input_dim": 2,
"output_dim": 3,
"head": "argmax",
"normalization": {"mean": [0.5, -1.0], "scale": [2.0, 0.25], "clip": 10.0},
"layers": [
  {"inputs": 2, "outputs": 4, "activation": "relu", "weights": [0.1, 0.2, ...], "biases": [...]},
  {"inputs": 4, "outputs": 3, "activation": "linear", "weights": [...], "biases": [...]}
],
"checks": {"atol": 1e-05, "rtol": 1e-05, "cases": [{"observation": [0.1, 0.2], "outputs": [1.5, 0.3, -2.0], "action": 0}]}
}
```

| Field | Meaning |
| :--- | :--- |
| `format`, `version` | Always `"rl_core.mlp"` and `1` for this page |
| `agent`, `source` | Where the policy came from, for a person. Either may be empty |
| `observation_settings` | What the training environment did to an observation before the policy saw it (below) |
| `input_dim`, `output_dim` | The length of an observation, and the number of actions |
| `head` | How outputs become an action. Version 1 has only `"argmax"` |
| `normalization` | `null`, or the `mean` and `scale` of each input (`input_dim` numbers each) and one `clip` |
| `layers` | The dense layers, first to last |
| `checks` | Optional: cases for the reader's own test (below). Running the policy does not need them |

Every field but `checks` is always there. A layer's `weights` is a flat array, one output after another: the weight
from input `i` to output `j` is `weights[j * inputs + i]`. Any JSON number form can appear (`1`, `-0.0`, `1e-07`).

Weights and biases are float32, written as the shortest decimal that gives the same float32 back: parse them straight
to single precision. `mean`, `scale`, `clip` and everything in `checks` except `observation` are float64.

## Running it

For an observation `x` of `input_dim` finite float32 numbers:

1. **Normalise**, if `normalization` is not null, **in float64**: `z[i] = (x[i] - mean[i]) / scale[i]`, then limit
   `z[i]` to between `-clip` and `clip`, then convert it to float32. In float32 the subtraction can lose too much: an
   input that hardly changed in training has a scale near 1e-4, which magnifies the rounding of its mean.
2. **Each layer in turn**, in float32: `y[j] = biases[j] + sum over i of weights[j * inputs + i] * x[i]`. With
   `"relu"`, a negative `y[j]` becomes 0; with `"linear"` it stays. `y` is the next layer's `x`. The order of the sum is
   free.
3. **The action** is the index of the largest of the last layer's outputs, the first one if several are equal. It is
   the training environment's action number, from 0.

**With illegal actions.** A policy trained on an environment that reports which actions are legal
(`info["action_mask"]`) learned to choose among those only, and must be run with the same mask. If some actions are not
allowed now, take the first largest output among the legal ones. Start the search at the first legal action, not at
action 0, which may be illegal. If none is legal there is no answer: `InferencePolicy.act` raises a
ValueError rather than return an illegal action.

The outputs are scores whose order is what matters: action preferences (logits) or estimated returns (Q-values),
depending on the agent. They are not probabilities.

### Observation settings

The file names them and does not apply them: the caller passes the observation as it is after them, in this order. A
setting that is missing has the default.

| Setting | Default | What the caller does to the environment's own observation |
| :--- | :--- | :--- |
| `mask_velocity` | `false` | Set the velocity entries to 0; the length stays. The file does not say which those are: the training environment defines them (`VELOCITY_INDICES` of its wrapper) |
| `frame_stack` | `1` | Join the latest `K` observations, oldest first. At the start of an episode every slot holds its first observation |
| `frame_deltas` | `false` | With a stack of `K`: in its place, the newest observation, then the `K - 1` differences between consecutive ones (newer minus older), newest first, taken in float32. The length stays `K` observations. Only with a `frame_stack` of 2 or more |

A caller that applies none of them should refuse a file where one is not at its default, or that names another setting:
the policy would run on observations it was not trained on. `input_dim` already counts the stack, so compare it with the
number of inputs the caller has.

## What a reader should refuse

Stop with an error on loading, rather than run a policy that is not the trained one:

- another `format` or `version`, or an unknown `head` or `activation`;
- a missing field at any level, other than `checks` itself and the entries of `observation_settings`, or a field of the
  wrong JSON type (`null` is valid only for `normalization`);
- a dimension, `inputs`, `outputs` or `frame_stack` that is not a whole number of 1 or more;
- `weights` that are not `inputs * outputs` long, `biases` that are not `outputs` long, or a `mean` or `scale` that is
  not `input_dim` long;
- no layers; a first layer whose `inputs` is not `input_dim`; a layer whose `inputs` is not the `outputs` of the one
  before; a last layer whose `outputs` is not `output_dim`, or that is not `"linear"`;
- a number that is not finite once parsed (some parsers read `1e39` as a single-precision infinity without an error), or
  a `scale` or `clip` that is not above 0;
- in `checks`, a case whose arrays have the wrong length or whose `action` is not an action number.

Ignore fields this page does not name, except in `observation_settings`, where an unknown name is the caller's to refuse
(above). New fields that a reader can safely ignore may be added to version 1; any change that alters the result, or
that a reader must know about, is a new `version`. A new observation setting is the exception: it appears in version 1
under its name.

When running, refuse an observation or a mask of the wrong length, and an observation that is not finite.

## Testing a reader

`checks.cases` holds observations (float32) from the policy's own environment, each with the outputs (float64) and
the action the trained policy gives. There are up to 64, and up to 8 more for a policy that normalises, which push some
inputs past `clip`, normally on both sides. For every case, computed in float64:

- each output: `|got - expected| <= atol + rtol * |expected|`;
- the action: equal. Cases whose two best outputs are nearly tied are left out, so a correct reader never fails on one.

Test the outputs, not the action alone: normalising in float32, or leaving the clip out, changes no action in our
example files and shows only in the outputs. Include a file from a policy that normalises, since the others cannot test
that step.

A test should fail if there are no cases. `checks` is missing when the file was exported with `--verify-episodes 0`,
which also means that nothing checked it. The cases do not cover illegal actions: test those on outputs made by hand.

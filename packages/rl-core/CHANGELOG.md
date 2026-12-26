# Changelog

What changed in `rl-core`, newest first, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
with [semantic versions](https://semver.org/) (0.x: a minor version may break the API). A release's notes are its
section here. The repository's day-by-day log is the root CHANGELOG.md.

## [Unreleased]

## [0.3.2] - 2026-12-25

### Fixed

- `JsonLineProcess.start()` names the program in the `FileNotFoundError` (or other `OSError`) of one that cannot be
  run on Windows too, where the error came without a file name ("[WinError 2] The system cannot find the file
  specified").

## [0.3.1] - 2026-12-19

### Added

- Action masks: an environment that reports `info["action_mask"]` (one entry per action, 1 where legal, on every reset
  and step; `rl_core.environments.ACTION_MASK_KEY`) has the agent choose among the legal actions only, in training and
  evaluation. `BaseAgent.select_masked_action(obs, mask, training)` is the new entry point; `RandomAgent`,
  `ReinforceAgent`, `ActorCriticAgent`, `PPOAgent` and `DQNAgent` implement it and learn over the legal actions (the
  batch's `action_masks` and `next_action_masks`; PPO keeps them in its rollout and checkpoint), and every other agent
  refuses masks with a ValueError. DQN's target maximises (with `double_q`, takes the online argmax) over the next
  state's legal actions; `ReplayBuffer(mask_width=...)` stores each transition's `next_action_masks` and saves them
  as `replay_next_action_masks`. `InferencePolicy.act(obs, action_mask=None)` and the export's verification rollout pick
  the first largest legal output. Without a mask nothing changes.
- `rl_core.utils.check_bool(name, value)`, the boolean check `BaseEnvWrapper` gives `mask_velocity`, for a
  challenge's own switch (`rl-challenges`' Taxi checks `action_mask` with it).
- `rl_core.environments.missing_simulator(env_name)`: how to install the simulator an environment runs in (Box2D;
  MuJoCo with `imageio`), or `None` when it is installed or the id is not one of Gymnasium's. `BaseEnvWrapper` now
  raises it as an `ImportError` before `gym.make` for Gymnasium's MuJoCo environments too, naming `rl-challenges`'
  `mujoco` extra, as it already did for Box2D.
- `rl_core.environments.JsonLineProcess`: a simulator run as a child process that answers one line of JSON with one
  line, with a deadline on every wait. It is ended on close, on an error and at a normal interpreter exit. Its errors
  are `LineProcessError` and its subclasses `ProcessExitedError`, `ProcessTimeoutError` and `LineFormatError`.
- `training.env_pool: threaded` steps the environments of `training.num_envs` at the same time, one thread each, with
  the same results as the default `inline`. It helps environments whose `step` waits or releases the GIL (a simulator
  run as a child process) and slows those computed in Python. Each environment is reset and stepped in a thread that
  ends before its `close()`, and a step that can hang needs a timeout of its own.

## [0.3.0] - 2026-12-14

### Added

- `rl_core.export.json_weights` (`render_json_weights`, `verify_json_weights`): a discrete policy as one JSON file for a
  reader in another language, with test cases inside. The format is `docs/json-weights.md` in the repository.
- `rl_core.export.verify.near_ties(outputs, margin=1.0)`: `margin` scales how close two outputs count as a tie.

### Changed

- **Breaking:** `rl_core.utils.video.TrainingVideoRecorder` no longer derives from Gymnasium's `RecordVideo`; it
  subclasses the new `EpisodeVideoRecorder`, which streams frames to ffmpeg through imageio-ffmpeg. The inherited
  `RecordVideo` API (`start_recording`, `stop_recording`, `recording`, `episode_trigger`, `recorded_frames`,
  `step_trigger`, `video_length`, `gc_trigger`) is gone; file names, the every-Nth-episode rule, the `render_mode`
  check and the overwrite warning are unchanged. A clip ends when its episode terminates or truncates.
  `require_imageio_ffmpeg()` names the extra to install.
- The `video` extra no longer installs moviepy.

### Fixed

- The C header and the ONNX model of a policy that normalises an observation entry that hardly changed in training no
  longer fail their check: each mean is two float32 values (`policy_obs_mean` and `policy_obs_mean_low` in C). Such a
  header refuses `-ffast-math` and `-Ofast`.

### Security

- No dependency caps Pillow below 12 any more (moviepy was the one), so the repository's lock pins Pillow 13.0.0.

### Removed

- **Breaking:** `rl_core.training.robustness`, deprecated since 0.2.0: import the nine names from `rl_core.robustness`.
- `rl_core.utils.config_values.async_envs_setting` (private), unused since the challenges' vector factories went.

## [0.2.0] - 2026-11-20

### Added

- `plot_benchmark_comparison` takes `dpi` (default 150, unchanged).

### Fixed

- `ActorCriticAgent` and `ContinuousActorCritic` (with `n_steps: 0`) take `bootstrap_truncation` (default false):
  a time-limit cut is bootstrapped from V(next state) instead of treated as an end. PPO and continuous PPO share
  the same bootstrap; their behaviour is unchanged.
- `TorchTD3Agent` raises on the NumPy-only `_td3_targets` and `_target_actions` instead of silently running them,
  like the other NumPy training maths the torch backends replace.

### Changed

- **Breaking:** the public API is the `__all__` of `rl_core.agents`, `rl_core.challenges`, `rl_core.environments`,
  `rl_core.export` (its modules `c_header`, `onnx_model`, `rollout` and `verify`, each with its own `__all__`),
  `rl_core.robustness`, `rl_core.seeding`, `rl_core.training` and `rl_core.utils`; `rl_core.__all__` is
  `["__version__"]`. Every other module path (`rl_core.utils.config_values`, `rl_core.agents.base_agent`, ...) is
  private and may change in any release. No name the 0.1.0 packages exported has left. `read_env_settings`,
  `check_positive_int` and `non_negative_int` now import from `rl_core.utils`. `rl_core.seeding` and the four export
  modules now have an `__all__`, so a star import gives only those names, and the rest at those public paths
  (`WRAPPER_STREAM`, `ATOL`, ...) are private. `import rl_core.export` now loads its four modules, and through `rollout`
  also `rl_core.challenges` and Gymnasium (never onnx or onnxruntime).
- **Breaking:** matplotlib is no longer a dependency: install `rl-core[plot]` (checkout:
  `pip install -e "./packages/rl-core[plot]" -c requirements-lock.txt`). Without it the plot functions, now also
  exported by `rl_core.utils`, raise `ModuleNotFoundError` with the install command, and so do `run_benchmark` and
  `BenchmarkRunner.run` with their default `save_plot=True`.
- Checkpoint save and load live in `rl_core.agents.checkpointing.CheckpointMixin`, which `BaseAgent` inherits; every
  name it defined in 0.1.0 still imports from `rl_core.agents.base_agent` (a private path from 0.2.0: import
  from `rl_core.agents`). The checkpoint format is unchanged.

### Deprecated

- `rl_core.training.robustness` moved to `rl_core.robustness`, so the training package imports no challenge (the
  challenges import it: the one package cycle is gone). The old path still gives the same nine names, with a
  `DeprecationWarning` on each use, and is removed in 0.3.0. Patching a name at the old path no longer changes
  behaviour: patch `rl_core.robustness`.

## [0.1.0] - 2026-11-11

### Added

- First release as its own distribution, split out of `rl-cartpole` 0.1.0 with unchanged import names.

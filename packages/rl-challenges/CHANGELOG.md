# Changelog

What changed in `rl-challenges`, newest first, in the style of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
with [semantic versions](https://semver.org/) (0.x: a minor version may break the API). A release's notes are its
section here. The repository's day-by-day log is the root CHANGELOG.md.

## [Unreleased]

## [0.3.2] - 2026-12-25

### Added

- The Reacher-v5 challenge (`reacher`, package `rl_reacher`): Gymnasium's MuJoCo two-joint arm, which brings its
  fingertip to a target drawn anew each episode; 10 observations, two torques in [-1, 1], 50-step episodes that nothing
  ends early. Solved at a 100-episode average of -5, not Gymnasium's -3.75: the reward charges for torque and the
  training average includes exploration. Random, SAC and TD3 configs in the repository's `configs/`. It needs the
  `mujoco` extra, which already covered it: no new dependency. On seeds 3 to 7 neither SAC nor TD3 solves: final
  training averages -6.08 to -5.40, greedy evaluation -4.96 to -3.79 against -11.5 for an arm left still (the
  repository's `docs/benchmarks/reacher_results.md`).

## [0.3.1] - 2026-12-19

### Added

- The Taxi-v4 challenge (`taxi`, package `rl_taxi`): Gymnasium's Taxi, whose environment reports which actions are
  legal (`info["action_mask"]`), observed as a 500-entry one-hot of its state. `environment.action_mask: false` hides
  the mask, so a run with and without it differs in that one setting. Solved at a 100-episode average of 7, not
  Gymnasium's 8, which is above the optimal policy's 7.93 from Taxi-v4's start states. Random, PPO and DQN configs in
  the repository's `configs/`, each with an `_unmasked` twin. It needs Gymnasium 1.3 or later (an older one gets an
  error naming the upgrade); the new `toy-text` extra (pygame-ce) draws its frames. On
  seeds 1 to 5 with the mask, DQN and PPO solve and hold on 5; without it neither solves on any seed (the repository's
  `docs/benchmarks/taxi_results.md` and `taxi_unmasked_results.md`).
- The InvertedPendulum-v5 challenge (`invertedpendulum`, package `rl_invertedpendulum`): Gymnasium's MuJoCo
  inverted pendulum, 1000-step episodes, solved at a 100-episode average of 950, with random, SAC and TD3 configs
  in the repository's `configs/`. It needs the new `mujoco` extra (`gymnasium[mujoco]`, `mujoco>=4.1`). On seeds 1 to
  5, SAC solves and holds on 5 and TD3 on 4, with greedy evaluation 1000 on all 10 runs (the repository's
  `docs/benchmarks/invertedpendulum_results.md`).
- The InvertedDoublePendulum-v5 challenge (`inverteddoublependulum`, in `rl_invertedpendulum`, with
  `make_double_env_from_config`): Gymnasium's MuJoCo double inverted pendulum, 1000-step episodes, solved at a
  100-episode average of 9100, with random, SAC and TD3 configs in the repository's `configs/` (TD3 with a target
  policy noise of 0.1). On seeds 1 to 5 both solve on 5; SAC holds on 5 and TD3 on 4, with greedy evaluation 9350 to
  9360 on all 10 runs (the repository's `docs/benchmarks/inverteddoublependulum_results.md`).
- The Hopper-v5 challenge (`hopper`, package `rl_hopper`): Gymnasium's MuJoCo one-legged hopper, 11 observations,
  three torques in [-1, 1], 1000-step episodes ended early by a fall, solved at a 100-episode average of 3800
  (Gymnasium's `reward_threshold`). Random, SAC and TD3 configs in the repository's `configs/`; SAC and TD3 take
  rl-zoo's Hopper settings (1,000,000 steps) and train on `rl-core`'s PyTorch backend. It needs the `mujoco` extra,
  which already covered it: no new dependency. On seeds 1 to 5 neither reaches 3800 within 1,000,000 steps:
  final 100-episode training averages 2443 to 3313 (SAC) and 2501 to 3487 (TD3), greedy evaluation 826 to 3621 against
  the random agent's 15 to 28 (the repository's `docs/benchmarks/hopper_results.md`). Its pictures come through the
  model's `track` camera, which follows the hopper: Gymnasium 1.4 renders `rgb_array` through a free camera that
  ignores its `trackbodyid`, and the hopper would leave the picture.
- The HalfCheetah-v5 challenge (`halfcheetah`, package `rl_halfcheetah`): Gymnasium's MuJoCo two-legged cheetah, 17
  observations, six torques in [-1, 1], 1000-step episodes that nothing ends early, solved at a 100-episode average of
  4800 (Gymnasium's `reward_threshold`). Random, SAC and TD3 configs in the repository's `configs/`; SAC and TD3 take
  Hopper's settings, which are rl-zoo's for HalfCheetah (1,000,000 steps), and train on `rl-core`'s PyTorch backend.
  It needs the `mujoco` extra, which already covered it: no new dependency. On seeds 1 to 5 both solve and hold on 5,
  at 135,000 to 174,000 steps, with greedy evaluation 7023 to 11100 against the random agent's -309 to -242 (the
  repository's `docs/benchmarks/halfcheetah_results.md`). It renders through the model's `track` camera, as Hopper
  does.

## [0.3.0] - 2026-12-14

### Changed

- **Breaking:** requires `rl-core~=0.3.0`.
- **Breaking:** an environment section of CartPole or Pendulum that sets `async_envs` to a value now raises
  "does not support environment setting(s) async_envs", as for any unknown setting; `false` and `null` are still
  accepted, being "left off". The key had no effect in `make_env_from_config`.

### Removed

- **Breaking:** `make_env`, `make_vec_env` and `make_vec_env_from_config` of `rl_cartpole` and `rl_pendulum`, deprecated
  since 0.2.0. Build `CartPoleEnv(...)` or `PendulumEnv(...)` directly, or use `make_env_from_config`; for several
  training environments set `training.num_envs` (environment i is seeded with `rl_core.seeding.env_seed`; the removed
  factories seeded it with seed + i). Stay on `~=0.2.0` to keep the old names.

## [0.2.0] - 2026-11-20

### Changed

- **Breaking:** requires `rl-core~=0.2.0`. The CartPole and Pendulum factories import `read_env_settings` from
  `rl_core.utils`, rl-core's public API.

### Deprecated

- `make_env`, `make_vec_env` and `make_vec_env_from_config` of `rl_cartpole` and `rl_pendulum` warn on every call
  (`DeprecationWarning`) and are removed in 0.3.0. Build `CartPoleEnv(...)` or `PendulumEnv(...)` directly, or use
  `make_env_from_config`, which the challenges build with and which does not warn; for several training
  environments set `training.num_envs` (seeded with `rl_core.seeding.env_seed`, where these seed environment i
  with seed + i).

## [0.1.0] - 2026-11-11

### Added

- First release as its own distribution, split out of `rl-cartpole` 0.1.0 with unchanged import names.

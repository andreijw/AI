# HalfCheetah-v5

Make a two-legged robot run forward in MuJoCo as fast as it can. It is the second MuJoCo locomotion task after
[Hopper](hopper.md), and the first with nothing that ends an episode early: the cheetah cannot fall, so the only
signal is speed. [SAC](../algorithms/sac.md) and [TD3](../algorithms/ddpg-td3.md) are measured on it, on the PyTorch
backend.

## The task

A torso carries a back leg and a front leg, each a thigh, a shin and a foot joined by hinges, and moves in a vertical
plane: it can pitch forward or back and travel along the ground, but not sideways. Torques on the six hinges make it
run. This repository runs Gymnasium's [`HalfCheetah-v5`](https://gymnasium.farama.org/environments/mujoco/half_cheetah/)
through `rl_halfcheetah.environments.halfcheetah_env.HalfCheetahEnv`, built by
`rl_halfcheetah.environments.make_env.make_env_from_config`. It needs MuJoCo, `rl-challenges`' `mujoco` extra, the same
one the pendulums and Hopper use; see [usage.md](../../usage.md#mujoco-tasks).

Every time the environment is built, MuJoCo 4.x prints `WARNING: compiler attribute 'settotalmass' is deprecated and
will be removed in a future release: ...` to the terminal. Gymnasium's `half_cheetah.xml` sets that attribute; the
warning is harmless, comes from MuJoCo's C compiler rather than Python's `warnings`, and Hopper and the pendulums do not
print it (TESTING.md `ENV-9`).

## Observation, action and reward

- **Observation**: `Box(17,)`: the torso's height and pitch, the six hinge angles, then nine velocities (the torso's
  forward and vertical speeds, its pitch rate, and the six hinges'). The torso's forward position is left out, so the
  policy cannot see how far it has come. `mask_velocity: true` hides the nine velocities, entries 8 to 16 (TESTING.md
  `ENV-9`).
- **Action**: six torques, one per hinge, `Box(6,)` in `[-1, 1]`. The agents get these bounds from the environment
  (`rl_core.challenges.with_box_action_bounds`), as on every MuJoCo task (TESTING.md `ENV-9`).
- **Reward**: the torso's forward speed, less `0.1` times the squared torques (TESTING.md `TR-45`). There is no reward
  for staying up, so standing still earns nothing and running backwards earns less than nothing. Hopper's healthy
  bonus of 1 a step keeps its reward almost always positive; here only forward speed pays.

## How an episode ends and the solve threshold

Nothing **terminates** an episode: the cheetah has no unhealthy state, and even flipped upside down it keeps running
until it is **truncated** at `1000` steps ([terminated and truncated](../foundations.md#terminated-and-truncated)).
Every episode is therefore exactly 1000 steps long, and every transition is stored as non-terminal (TESTING.md `ENV-9`,
`TR-45`).

The return has no cap, since forward speed has none. A run solves it when its 100-episode training average reaches
4800, Gymnasium's `reward_threshold` (`rl_halfcheetah.benchmark.HalfCheetahChallenge.solve_threshold`), as the
maintainer decided on 2026-12-17 (TESTING.md `TR-45`). With no healthy reward to collect, all of it must come from
running forward, with the exploration of training included.

## Who solves it

SAC and TD3 both solve it and hold it on all 5 seeds, within the first fifth of rl-zoo's 1,000,000 steps, and keep
improving after: their final 100-episode training averages lie between 6571 and 11283, well above 4800. The table is in
[results.md](../../results.md#which-agents-solve-which-challenge), and the runs, with the random floor, in [the
HalfCheetah report](../../benchmarks/halfcheetah_results.md).

## What was hard

- **The networks need a GPU.** The configs take Hopper's settings, which are rl-zoo's own for HalfCheetah: its
  HalfCheetah entry is the MuJoCo defaults Hopper's borrows (1,000,000 steps, 10,000 warm-up steps; SAC at 256×256,
  TD3 at 400×300). At that size NumPy is too slow on the Jetson's CPU ([Hopper](hopper.md#what-was-hard) has the
  measurement), so both run on the PyTorch backend, as the maintainer decided on 2026-12-17 (TESTING.md `TR-45`).
  Their checkpoints are the NumPy agent's format, so `record.py` replays them without PyTorch.
- **Checkpoints that hold the buffer.** The replay buffer keeps the whole run, 1,000,000 transitions of 329 bytes, and
  every checkpoint saves it: about 330 MB once full. Every episode is 1000 steps, so a run is exactly 1000 episodes,
  and saving every 500 writes two checkpoints, about 660 MB a run (TESTING.md `TR-45`).
- **Running on its back.** With nothing to end a flipped episode, a policy can learn to run upside down, and a seed can
  settle there, below the threshold, rather than turn over (TESTING.md `TR-45`). Watch the clip of any seed that stops
  improving.
- **In the runs it was not hard to solve.** Every seed of both agents reached 4800 between 135,000 and 174,000 steps and
  held it; none stalled below the threshold. The spread is at the top instead: TD3's seeds 1 and 5 end at training
  averages of 7279 and 6571, its seeds 3 and 4 near 10000. The random agent scores -309 to -242 in greedy evaluation.
  Each seed took about 3.2 hours on the GPU with three runs at once ([the HalfCheetah
  report](../../benchmarks/halfcheetah_results.md)).

## See it

![HalfCheetah-v5, trained SAC: the cheetah runs forward on its feet](../../images/halfcheetah_sac.gif)

SAC of `configs/halfcheetah_sac.yaml`, seed 1, retrained 2026-12-18 with `train.py`; it repeats the benchmark's seed 1
run (final 100-episode training average 9628.26). Its final checkpoint plays one greedy episode from reset seed 3, the
middle of 20 such episodes (reset seeds 0 to 19, returns 10038.58 to 10413.93, every one 1000 steps). The clip is the
episode's first 10 s at real speed, every other step shown twice, through the model's `track` camera. The
checkerboard ends where MuJoCo stops drawing the floor, 40 m out; the ground goes on, as a plane does for collisions
(CHANGELOG.md, 2026-12-18).

## Try it

```bash
.venv-gpu/bin/python train.py --config configs/halfcheetah_sac.yaml   # or halfcheetah_td3.yaml
python record.py --config configs/halfcheetah_sac.yaml --checkpoint checkpoints/halfcheetah/sac/agent_episode_<n>.pt --episodes 3
python train.py --config configs/halfcheetah_default.yaml             # the random baseline
```

The SAC and TD3 configs train on the PyTorch backend, so they need `.venv-gpu` (`./setup.sh --profile gpu`, which
installs MuJoCo too); `record.py` and the random baseline run in `.venv`. Every command is in
[usage.md](../../usage.md).

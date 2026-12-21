# Reacher-v5

Bring the fingertip of a two-joint arm to a target in MuJoCo. After the MuJoCo balance and locomotion tasks it is the
first arm: every episode puts the target somewhere new, so the policy must learn to reach any point, not one gait or
one balance. [SAC](../algorithms/sac.md) and [TD3](../algorithms/ddpg-td3.md) are
measured on it, in NumPy.

## The task

An arm of two links lies flat on a table, its base fixed at the centre; a hinge at the base and one at the elbow turn
it. A target is drawn within 0.2 of the base at every reset and stays put until the episode ends (TESTING.md `ENV-9`).
This repository runs Gymnasium's [`Reacher-v5`](https://gymnasium.farama.org/environments/mujoco/reacher/) through
`rl_reacher.environments.reacher_env.ReacherEnv`, built by `rl_reacher.environments.make_env.make_env_from_config`. It
needs MuJoCo, `rl-challenges`' `mujoco` extra, the same one the pendulums, Hopper and HalfCheetah use; see
[usage.md](../../usage.md#mujoco-tasks).

## Observation, action and reward

- **Observation**: `Box(10,)`: the cosines of the two joint angles, then their sines, the target's x and y, the two
  joint speeds, and the fingertip's x and y from the target. The angles come as a cosine and a sine so that a full
  turn reads the same as no turn. `mask_velocity: true` hides the two joint speeds, entries 6 and 7 (TESTING.md
  `ENV-9`).
- **Action**: two torques, one per hinge, `Box(2,)` in `[-1, 1]`. The agents get these bounds from the environment
  (`rl_core.challenges.with_box_action_bounds`), as on every MuJoCo task (TESTING.md `ENV-9`).
- **Reward**: minus the fingertip's distance to the target, minus the sum of the squared torques, on every step
  (TESTING.md `ENV-9`). No step earns anything, so every return is negative; the best an arm can do is reach the
  target fast and then hold it there with little torque.

## How an episode ends and the solve threshold

Nothing **terminates** an episode: touching the target does not end it, and nothing can fail. Every episode is
**truncated** at `50` steps ([terminated and truncated](../foundations.md#terminated-and-truncated)), so a run of
150,000 steps is exactly 3,000 episodes and every transition is stored as non-terminal (TESTING.md `ENV-9`, `TR-46`).

A run solves it when its 100-episode training average reaches -5
(`rl_reacher.benchmark.ReacherChallenge.solve_threshold`), not Gymnasium's `reward_threshold` of -3.75. The maintainer
fixed -5 on 2026-12-20, before any run (TESTING.md `TR-46`): the reward charges for torque, and the training average
includes exploration, whose noise spends torque and pushes the fingertip off the target. TD3's Gaussian noise of 0.1
alone costs about 1.0 an episode (two torques, 0.01 each, for 50 steps). For scale, measured on 300 start states: an arm
given no torque scores -11.52, random torques -42.59, and a scripted arm (inverse kinematics to the target, then a PD
controller; a reference, not an optimum) -3.58, or -5.00 with TD3's noise added to its torques ([the Reacher
report](../../benchmarks/reacher_results.md)).

## Who solves it

Neither SAC nor TD3 reaches -5 in training within 150,000 steps, on any of seeds 3 to 7; their final 100-episode
training averages lie between -6.08 and -5.40. Both learn to reach: in greedy evaluation every one of the 10 runs
scores -5 or better, -4.85 to -3.94 for SAC and -4.96 to -3.79 for TD3. The table is in
[results.md](../../results.md#which-agents-solve-which-challenge), and the runs, with the random floor, in [the Reacher
report](../../benchmarks/reacher_results.md).

## What was hard

- **The training average pays for exploring.** Each run's final training average lies 0.9 to 1.9 below its greedy score,
  and that gap, most likely exploration's noise, is the difference between solving and not: every greedy score is at -5
  or better, every final training average below it ([the Reacher report](../../benchmarks/reacher_results.md)). Read the
  greedy evaluation beside the solve rate here.
- **Doing nothing beats acting at random.** Random torques score about -43 and a still arm about -11.5, so the random
  baseline is no floor for a learner to clear: compare a run with both ([the Reacher
  report](../../benchmarks/reacher_results.md)).
- **A small budget in NumPy.** rl-zoo has no Reacher entry for SAC or TD3, so the configs take its MuJoCo defaults
  (10,000 warm-up steps, an update after every step) at 64×64, the size of the inverted pendulums' configs, with
  150,000 steps instead of 1,000,000, as the maintainer decided on 2026-12-20. A seed took about 28 minutes for SAC
  and 20 for TD3 on the Jetson's CPU, two or three runs at once (TESTING.md `TR-46`).
- **Not measured: a longer run.** Whether more steps would lift the training average to -5 is open: the runs kept no
  learning curve, so it is not known whether they were still improving at the end ([the Reacher
  report](../../benchmarks/reacher_results.md)).

## See it

![Reacher-v5, trained SAC: the arm brings its fingertip to the target](../../images/reacher_sac.gif)

SAC of `configs/reacher_sac.yaml`, seed 1, retrained 2026-12-20 with `train.py`; it repeats the pilot's seed 1 run
(greedy evaluation -4.19 in both; [the Reacher report](../../benchmarks/reacher_results.md)). Its final checkpoint plays
one greedy episode from reset seed 0, return -4.56, the fingertip 0.06 from the target at the end. The clip is the whole
50-step episode at 20 frames a second, two and a half times slower than the simulation's 50 steps a second, cropped to
the arm; the command that made it is in `scripts/doc_media.json`.

## Try it

```bash
python train.py --config configs/reacher_sac.yaml   # or reacher_td3.yaml
python record.py --config configs/reacher_sac.yaml --checkpoint checkpoints/reacher/sac/agent_episode_<n>.pt --episodes 3
python train.py --config configs/reacher_default.yaml   # the random baseline
```

All three run in `.venv`, which `./setup.sh` builds with MuJoCo; no PyTorch is needed. Every command is in
[usage.md](../../usage.md).

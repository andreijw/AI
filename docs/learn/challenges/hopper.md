# Hopper-v5

Make a one-legged robot hop forward in MuJoCo without falling over. It is the first locomotion task here after
BipedalWalker, and the first MuJoCo task whose return has no ceiling: the pendulums pay for staying up, the hopper also
for going fast. [SAC](../algorithms/sac.md) and [TD3](../algorithms/ddpg-td3.md) are measured on it, on the PyTorch
backend.

## The task

A torso sits on a thigh, a leg and a foot, joined by three hinges, and moves in a vertical plane: it can tip forward or
back and travel along the ground, but not sideways. Torques on the three hinges make it hop. This repository runs
Gymnasium's [`Hopper-v5`](https://gymnasium.farama.org/environments/mujoco/hopper/) through
`rl_hopper.environments.hopper_env.HopperEnv`, built by `rl_hopper.environments.make_env.make_env_from_config`. It
needs MuJoCo, `rl-challenges`' `mujoco` extra, the same one the pendulums use; see
[usage.md](../../usage.md#mujoco-tasks).

## Observation, action and reward

- **Observation**: `Box(11,)`: the torso's height and angle, the thigh, leg and foot hinge angles, then six velocities
  (the torso's forward and vertical speeds, its angular speed, and the three hinges'). The torso's forward position is
  left out, so the policy cannot see how far it has come (TESTING.md `ENV-9`).
- **Action**: three torques, one per hinge, `Box(3,)` in `[-1, 1]`. The agents get these bounds from the environment
  (`rl_core.challenges.with_box_action_bounds`), as on every MuJoCo task (TESTING.md `ENV-9`).
- **Reward**: `+1` for every healthy step, plus the torso's forward speed, less `0.001` times the squared torques
  (TESTING.md `ENV-9`). Standing still earns the `+1` alone; hopping forward earns more on every step.

## How an episode ends and the solve threshold

An episode is **terminated** when the hopper is unhealthy: the torso's height below `0.7`, its angle more than `0.2`
rad from upright, or any other value of the state beyond `±100`; that step earns no healthy reward. It is
**truncated** at `1000` steps ([terminated and truncated](../foundations.md#terminated-and-truncated)). Left alone, with
reset seed 0 and no torque, the hopper tips over on step 141 (TESTING.md `ENV-9`).

The return has no cap, since forward speed has none. A run solves it when its 100-episode training average reaches
3800, Gymnasium's `reward_threshold` (`rl_hopper.benchmark.HopperChallenge.solve_threshold`), as the maintainer
decided on 2026-12-17 (TESTING.md `TR-44`): an episode that lasts all 1000 steps earns 1000 for staying healthy, so the
other 2800 or so must come from moving forward, with the exploration of training included.

## Who solves it

Neither SAC nor TD3 reaches 3800 within the 1,000,000 steps of rl-zoo's budget, on any of 5 seeds; both learn to hop
forward, ending at 100-episode training averages of 2443 to 3487. The table is in
[results.md](../../results.md#which-agents-solve-which-challenge), and the runs, with the random floor, in [the Hopper
report](../../benchmarks/hopper_results.md).

## What was hard

- **The networks need a GPU.** The configs take rl-zoo's settings for Hopper (1,000,000 steps, 10,000 warm-up steps; SAC
  at 256×256, TD3 at 400×300). In NumPy one SAC gradient step at that size takes about 92 ms on the Jetson's CPU
  (measured single-threaded, 2026-12-17), about 26 h a seed, so both run on the PyTorch backend, as BipedalWalker's do;
  the maintainer decided so on 2026-12-17 (TESTING.md `TR-44`). Their checkpoints are the NumPy agent's format, so
  `record.py` replays them without PyTorch.
- **Checkpoints that hold the buffer.** The replay buffer keeps the whole run, 1,000,000 transitions, and every
  checkpoint saves it: about 209 MB once full. The configs save every 500 episodes instead of 100 so a run does not
  fill the disk, as the maintainer decided on 2026-12-17 (TESTING.md `TR-44`).
- **Speed is the hard part.** Staying up is learned: the random agent averages about 18 a run, and every SAC and TD3
  seed ends far above it (final 100-episode training averages 2443 to 3313 for SAC, 2501 to 3487 for TD3). None reaches
  3800, which asks for about 2.8 a step of forward reward on top of 1000 healthy steps. TD3's best seed comes within
  about 313 of it. Each seed took about 3 hours on the GPU with three runs at once ([the Hopper
  report](../../benchmarks/hopper_results.md)).
- **One greedy evaluation is a noisy reading.** The final evaluation plays 10 episodes from fixed start states, and on
  two seeds it lands far below the run's own training average: SAC seed 2 at 1180.9 against 2847.3, TD3 seed 5 at
  826.3 against 2794.0. On the other eight it scores 2277 to 3621 ([the Hopper
  report](../../benchmarks/hopper_results.md)).

## See it

![Hopper-v5, trained SAC: the hopper hops forward for the whole 1000 steps](../../images/hopper_sac.gif)

SAC of `configs/hopper_sac.yaml`, seed 1, retrained 2026-12-18 with `train.py`; it repeats the benchmark's seed 1 run
(final 100-episode training average 3313.09). Its final checkpoint plays one greedy episode from reset seed 4, the
middle of 20 such episodes (reset seeds 0 to 19, returns 3390.68 to 3428.92, every one 1000 steps). The clip shows the
whole episode at every 16th step, about twice real speed, through the model's `track` camera, which follows the hopper
(CHANGELOG.md, 2026-12-18).

## Try it

```bash
.venv-gpu/bin/python train.py --config configs/hopper_sac.yaml   # or hopper_td3.yaml
python record.py --config configs/hopper_sac.yaml --checkpoint checkpoints/hopper/sac/agent_episode_<n>.pt --episodes 3
python train.py --config configs/hopper_default.yaml             # the random baseline
```

The SAC and TD3 configs train on the PyTorch backend, so they need `.venv-gpu` (`./setup.sh --profile gpu`, which
installs MuJoCo too); `record.py` and the random baseline run in `.venv`. Every command is in
[usage.md](../../usage.md).

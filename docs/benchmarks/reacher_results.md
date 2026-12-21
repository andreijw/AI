# Reacher-v5 Multi-Agent Benchmark Results

Comparative benchmark evaluation across reinforcement learning algorithms.

## Benchmark Configuration

- **Challenge / Environment**: `Reacher-v5` (Solved criteria: average reward >= -5)
- **Budget per Run**: each agent's own config (`training.total_steps` or `num_episodes`), shown per agent
- **Seeds Evaluated**: `[3, 4, 5, 6, 7]`
- **Algorithms**: `['sac', 'td3', 'random']`

## How a Run Counts as Solved

A run is solved when its average training reward over 100 consecutive
episodes reaches -5. **Avg Solve Episode** is the last episode of
the first such window, and **Avg Steps to Solve** the training steps up to it,
averaged over the solved runs. **Held** is the share of runs with at least
100 episodes whose last 100 average at least -5.
**Eval ≥ Threshold** is the share of runs whose final evaluation
(10 greedy episodes) averaged at least -5; it does not count as a solve.
Evaluation runs on a separate environment and plays the same start states
every time for a seed, so it does not change the training episodes.
A step budget finishes the episode that crosses it, so a run can overshoot its budget by up to one episode.

## Performance Summary

| Algorithm | Budget | Episodes | Mean Eval Reward | Reward Std | Solve Rate | Avg Solve Episode | Avg Steps to Solve | Held | Eval ≥ Threshold | Mean Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **sac** | 150000 steps | 3000 | -4.4 | ±0.3 | 0% | N/A | N/A | 0% | 100% | 1708.91s |
| **td3** | 150000 steps | 3000 | -4.3 | ±0.4 | 0% | N/A | N/A | 0% | 100% | 1195.15s |
| **random** | 5000 steps | 100 | -42.6 | ±1.2 | 0% | N/A | N/A | 0% | 0% | 1.25s |

## How These Runs Were Made

Measured 2026-12-20 on the Jetson's CPU (NumPy) with `configs/reacher_sac.yaml`, `configs/reacher_td3.yaml` and
`configs/reacher_default.yaml` (random). Each SAC and TD3 seed ran as its own `benchmark.py --challenge reacher --agents
<agent> --seeds <seed>` process, two or three at a time beside other jobs, and the random agent's five seeds as one; the
per-seed metrics were merged into this table with `benchmark.summarise_runs`. **Mean Time** is therefore the time per
seed with the CPU shared: about 28 minutes for SAC and 20 for TD3. Every episode runs the full 50 steps, so a run of
150,000 steps is 3,000 episodes and the random agent's 5,000 steps one 100-episode window. Seeds 1 and 2 were a pilot of
the same settings, run first to check them; they are not pooled here (greedy -4.19 and -5.21 for SAC, -4.22 and -4.34
for TD3; none solved).

The threshold, -5 and not Gymnasium's -3.75, was fixed before any run (the maintainer's decision, 2026-12-20): the
reward charges for torque, and the solve rule's training average includes exploration. For scale, on 300 start states
an arm given no torque scores -11.52, random torques -42.59, and a scripted arm (inverse kinematics to the target, then
a PD controller; a reference, not an optimum, measured outside the repository) -3.58, or -5.00 with Gaussian noise of
0.1 on its torques, TD3's exploration noise.

Per seed (final 100-episode training average; greedy evaluation over 10 episodes):

| Seed | SAC final | SAC greedy | TD3 final | TD3 greedy | Random final | Random greedy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | -5.40 | -4.52 | -5.72 | -4.42 | -44.01 | -44.74 |
| 4 | -6.02 | -4.44 | -5.80 | -4.13 | -43.33 | -42.82 |
| 5 | -5.70 | -3.94 | -5.89 | -4.02 | -42.78 | -42.15 |
| 6 | -6.08 | -4.85 | -6.08 | -4.96 | -42.96 | -41.98 |
| 7 | -5.68 | -4.19 | -5.41 | -3.79 | -42.76 | -41.37 |

No run reached a 100-episode training average of -5 within 150,000 steps, so none solved or held. Final training
averages lie between -6.08 and -5.40 for SAC and between -6.08 and -5.41 for TD3; the random agent's lie between
-44.01 and -42.76. Greedy evaluation ranges from -4.85 to -3.94 for SAC and from -4.96 to -3.79 for TD3, every one at
-5 or better, against -44.74 to -41.37 for random. An arm given no torque scores -11.71, -11.76, -9.73, -13.39 and
-10.18 on seeds 3 to 7's ten evaluation start states (`eval_seed_for(seed) + i`, the start states the greedy scores
were measured on), so every greedy score beats it by more than 5. Each run's final training average lies 0.9 to 1.9
below its greedy score. Most of that gap is likely exploration, whose noise wastes torque and moves the fingertip off
the target (the scripted arm loses 1.4 to the same noise), but the two are measured on different episodes, 100 in
training against 10 greedy, so the gap is not exploration's cost alone. The prediction written before the runs held
in part: all 10 greedy scores lie in its range of -3.5 to -5, but it put the training average between -4.5 and -6, and
three runs end just below it (SAC seeds 4 and 6 at -6.02 and -6.08, TD3 seed 6 at -6.08). Whether a longer budget
would lift the training average to -5 was not measured: the runs keep no learning curve.

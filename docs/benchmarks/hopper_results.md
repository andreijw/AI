# Hopper-v5 Multi-Agent Benchmark Results

Comparative benchmark evaluation across reinforcement learning algorithms.

## Benchmark Configuration

- **Challenge / Environment**: `Hopper-v5` (Solved criteria: average reward >= 3800)
- **Budget per Run**: each agent's own config (`training.total_steps` or `num_episodes`), shown per agent
- **Seeds Evaluated**: `[1, 2, 3, 4, 5]`
- **Algorithms**: `['sac', 'td3', 'random']`

## How a Run Counts as Solved

A run is solved when its average training reward over 100 consecutive
episodes reaches 3800. **Avg Solve Episode** is the last episode of
the first such window, and **Avg Steps to Solve** the training steps up to it,
averaged over the solved runs. **Held** is the share of runs with at least
100 episodes whose last 100 average at least 3800.
**Eval ≥ Threshold** is the share of runs whose final evaluation
(10 greedy episodes) averaged at least 3800; it does not count as a solve.
Evaluation runs on a separate environment and plays the same start states
every time for a seed, so it does not change the training episodes.
A step budget finishes the episode that crosses it, so a run can overshoot its budget by up to one episode.

## Performance Summary

| Algorithm | Budget | Episodes | Mean Eval Reward | Reward Std | Solve Rate | Avg Solve Episode | Avg Steps to Solve | Held | Eval ≥ Threshold | Mean Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **sac** | 1000000 steps | 2380 | 2518.4 | ±818.1 | 0% | N/A | N/A | 0% | 0% | 10018.71s |
| **td3** | 1000000 steps | 2619 | 2931.1 | ±1064.1 | 0% | N/A | N/A | 0% | 0% | 10121.90s |
| **random** | 50000 steps | 2254 | 20.2 | ±4.3 | 0% | N/A | N/A | 0% | 0% | 29.37s |

## How These Runs Were Made

Measured 2026-12-17 and 2026-12-18 on the Jetson's GPU (PyTorch backend) with `configs/hopper_sac.yaml`,
`configs/hopper_td3.yaml` and `configs/hopper_default.yaml` (random, on the CPU). Each SAC and TD3 seed ran as its own
`benchmark.py --challenge hopper --agents <agent> --seeds <seed>` process, three at a time, and the random agent's five
seeds as one; the per-seed metrics were merged into this table with `benchmark.summarise_runs`. **Mean Time** is
therefore the time per seed with three runs sharing the GPU: 2.6 to 3.3 hours.

Per seed (final 100-episode training average; greedy evaluation over 10 episodes):

| Seed | SAC final | SAC greedy | TD3 final | TD3 greedy | Random final | Random greedy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 3313.1 | 3408.9 | 3487.0 | 3620.8 | 17.6 | 14.9 |
| 2 | 2847.3 | 1180.9 | 2861.6 | 3176.2 | 18.7 | 17.6 |
| 3 | 2473.5 | 2277.4 | 3304.2 | 3588.5 | 15.9 | 19.5 |
| 4 | 2953.6 | 3347.0 | 2501.4 | 3443.7 | 18.7 | 21.5 |
| 5 | 2443.2 | 2377.5 | 2794.0 | 826.3 | 17.7 | 27.7 |

No run reached a 100-episode training average of 3800 within 1,000,000 steps, so none solved or held. Final training
averages lie between 2443.2 and 3313.1 for SAC and between 2501.4 and 3487.0 for TD3; the random agent's lie between
15.9 and 18.7. Greedy evaluation ranges from 1180.9 to 3408.9 for SAC and from 826.3 to 3620.8 for TD3, against 14.9
to 27.7 for random. The evaluation plays 10 episodes from fixed start states once, at the end, and on two seeds it sits
far below that run's training average (SAC seed 2: 1180.9 against 2847.3; TD3 seed 5: 826.3 against 2794.0), so a
single final evaluation is a noisy measure of these policies. The prediction written before the runs, a greedy
evaluation above 1000 on every SAC and TD3 seed, held on 9 of 10: TD3's seed 5 fell short.

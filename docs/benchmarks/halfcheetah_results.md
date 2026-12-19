# HalfCheetah-v5 Multi-Agent Benchmark Results

Comparative benchmark evaluation across reinforcement learning algorithms.

## Benchmark Configuration

- **Challenge / Environment**: `HalfCheetah-v5` (Solved criteria: average reward >= 4800)
- **Budget per Run**: each agent's own config (`training.total_steps` or `num_episodes`), shown per agent
- **Seeds Evaluated**: `[1, 2, 3, 4, 5]`
- **Algorithms**: `['sac', 'td3', 'random']`

## How a Run Counts as Solved

A run is solved when its average training reward over 100 consecutive
episodes reaches 4800. **Avg Solve Episode** is the last episode of
the first such window, and **Avg Steps to Solve** the training steps up to it,
averaged over the solved runs. **Held** is the share of runs with at least
100 episodes whose last 100 average at least 4800.
**Eval ≥ Threshold** is the share of runs whose final evaluation
(10 greedy episodes) averaged at least 4800; it does not count as a solve.
Evaluation runs on a separate environment and plays the same start states
every time for a seed, so it does not change the training episodes.
A step budget finishes the episode that crosses it, so a run can overshoot its budget by up to one episode.

## Performance Summary

| Algorithm | Budget | Episodes | Mean Eval Reward | Reward Std | Solve Rate | Avg Solve Episode | Avg Steps to Solve | Held | Eval ≥ Threshold | Mean Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **sac** | 1000000 steps | 1000 | 10405.9 | ±819.3 | 100% | 154.2 | 154,200 | 100% | 100% | 11729.35s |
| **td3** | 1000000 steps | 1000 | 9211.6 | ±1517.5 | 100% | 153.2 | 153,200 | 100% | 100% | 11645.93s |
| **random** | 100000 steps | 100 | -287.9 | ±24.4 | 0% | N/A | N/A | 0% | 0% | 25.31s |

## How These Runs Were Made

Measured 2026-12-18 on the Jetson's GPU (PyTorch backend) with `configs/halfcheetah_sac.yaml`,
`configs/halfcheetah_td3.yaml` and `configs/halfcheetah_default.yaml` (random). Each SAC and TD3 seed ran as its own
`benchmark.py --challenge halfcheetah --agents <agent> --seeds <seed>` process, three at a time, and the random agent's
five seeds as one; the per-seed metrics were merged into this table with `benchmark.summarise_runs`. **Mean Time** is
therefore the time per seed with three runs sharing the GPU: about 3.2 to 3.3 hours. Every episode runs the full 1,000
steps, so a run of 1,000,000 steps is 1,000 episodes and the random agent's 100,000 steps one 100-episode window.

Per seed (training steps to the first 100-episode average of 4800; final 100-episode training average; greedy
evaluation over 10 episodes):

| Seed | SAC solved at | SAC final | SAC greedy | TD3 solved at | TD3 final | TD3 greedy | Random final | Random greedy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 152,000 | 9628.3 | 10204.5 | 141,000 | 7278.5 | 7955.0 | -286.8 | -308.4 |
| 2 | 171,000 | 8281.7 | 8888.9 | 167,000 | 8663.1 | 9492.7 | -302.6 | -242.3 |
| 3 | 152,000 | 10582.5 | 11099.6 | 135,000 | 10013.0 | 10960.8 | -285.9 | -308.9 |
| 4 | 154,000 | 10309.5 | 10980.7 | 174,000 | 9954.4 | 10627.1 | -282.1 | -285.5 |
| 5 | 142,000 | 11282.5 | 10855.7 | 149,000 | 6571.4 | 7022.5 | -294.3 | -294.3 |

SAC and TD3 solved and held on all 5 seeds each, reaching 4800 between 142,000 and 171,000 steps (SAC) and between
135,000 and 174,000 (TD3). Final training averages lie between 8281.7 and 11282.5 for SAC and between 6571.4 and
10013.0 for TD3; greedy evaluation between 8888.9 and 11099.6 for SAC and between 7022.5 and 10960.8 for TD3, against
-308.9 to -242.3 for the random agent. The prediction written before the runs, SAC and TD3 well above the random agent
in greedy evaluation on every seed, held on all 10.

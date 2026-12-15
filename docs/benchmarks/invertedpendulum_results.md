# InvertedPendulum-v5 Multi-Agent Benchmark Results

Comparative benchmark evaluation across reinforcement learning algorithms.

## Benchmark Configuration

- **Challenge / Environment**: `InvertedPendulum-v5` (Solved criteria: average reward >= 950)
- **Budget per Run**: each agent's own config (`training.total_steps` or `num_episodes`), shown per agent
- **Seeds Evaluated**: `[1, 2, 3, 4, 5]`
- **Algorithms**: `['sac', 'td3', 'random']`

## How a Run Counts as Solved

A run is solved when its average training reward over 100 consecutive
episodes reaches 950. **Avg Solve Episode** is the last episode of
the first such window, and **Avg Steps to Solve** the training steps up to it,
averaged over the solved runs. **Held** is the share of runs with at least
100 episodes whose last 100 average at least 950.
**Eval ≥ Threshold** is the share of runs whose final evaluation
(10 greedy episodes) averaged at least 950; it does not count as a solve.
Evaluation runs on a separate environment and plays the same start states
every time for a seed, so it does not change the training episodes.
A step budget finishes the episode that crosses it, so a run can overshoot its budget by up to one episode.

## Performance Summary

| Algorithm | Budget | Episodes | Mean Eval Reward | Reward Std | Solve Rate | Avg Solve Episode | Avg Steps to Solve | Held | Eval ≥ Threshold | Mean Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **sac** | 150000 steps | 2089 | 1000.0 | ±0.0 | 100% | 2061.0 | 122,885 | 100% | 100% | 1692.47s |
| **td3** | 150000 steps | 2154 | 1000.0 | ±0.0 | 80% | 2123.2 | 122,408 | 80% | 100% | 1122.35s |
| **random** | 50000 steps | 8265 | 5.0 | ±0.8 | 0% | N/A | N/A | 0% | 0% | 10.42s |

## How These Runs Were Made

Measured 2026-12-14 on the Jetson's CPU (NumPy agents, 64x64 networks) with `configs/invertedpendulum_sac.yaml`,
`configs/invertedpendulum_td3.yaml` and `configs/invertedpendulum_default.yaml` (random). Each seed ran as its own
`benchmark.py --challenge invertedpendulum --agents <agent> --seeds <seed>` process, three at a time, and the
per-seed metrics were merged into this table with `benchmark.summarise_runs`. **Mean Time** is therefore the time per
seed with three runs sharing the six CPU cores.

Per seed (training steps to the first 100-episode average of 950; final 100-episode training average; greedy
evaluation over 10 episodes):

| Seed | SAC solved at | SAC final | SAC greedy | TD3 solved at | TD3 final | TD3 greedy | Random greedy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 121,307 | 1000.0 | 1000.0 | 124,801 | 1000.0 | 1000.0 | 6.1 |
| 2 | 122,483 | 1000.0 | 1000.0 | 120,521 | 1000.0 | 1000.0 | 4.5 |
| 3 | 120,859 | 1000.0 | 1000.0 | 123,211 | 992.0 | 1000.0 | 4.0 |
| 4 | 121,749 | 1000.0 | 1000.0 | 121,101 | 1000.0 | 1000.0 | 4.6 |
| 5 | 128,026 | 1000.0 | 1000.0 | not solved | 900.4 | 1000.0 | 5.6 |

TD3 on seed 5 reached a best 100-episode training average of 915.6 (at step 138,512) and did not solve, while its
greedy evaluation scored 1000: a rerun of the same seed that kept every episode became competent at 27,437 steps,
then still fell now and then in episodes of 3 to 5 steps, which only training (with its exploration noise) shows.

The budget is set by the window, not by learning. In the runs that kept every episode (seed 1 of SAC and of TD3, and
TD3's seed 5), the policy first ran 10 full episodes in a row at 27,437 to 30,801 steps; a 100-episode average of 950
over 1000-step episodes then needs about 95 more full episodes, about 95,000 more steps. So the solves cluster at
120,521 to 128,026 steps of the 150,000, about 22,000 to 29,000 steps from the end of the budget.

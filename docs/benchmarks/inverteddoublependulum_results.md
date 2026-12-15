# InvertedDoublePendulum-v5 Multi-Agent Benchmark Results

Comparative benchmark evaluation across reinforcement learning algorithms.

## Benchmark Configuration

- **Challenge / Environment**: `InvertedDoublePendulum-v5` (Solved criteria: average reward >= 9100)
- **Budget per Run**: each agent's own config (`training.total_steps` or `num_episodes`), shown per agent
- **Seeds Evaluated**: `[1, 2, 3, 4, 5]`
- **Algorithms**: `['sac', 'td3', 'random']`

## How a Run Counts as Solved

A run is solved when its average training reward over 100 consecutive
episodes reaches 9100. **Avg Solve Episode** is the last episode of
the first such window, and **Avg Steps to Solve** the training steps up to it,
averaged over the solved runs. **Held** is the share of runs with at least
100 episodes whose last 100 average at least 9100.
**Eval ≥ Threshold** is the share of runs whose final evaluation
(10 greedy episodes) averaged at least 9100; it does not count as a solve.
Evaluation runs on a separate environment and plays the same start states
every time for a seed, so it does not change the training episodes.
A step budget finishes the episode that crosses it, so a run can overshoot its budget by up to one episode.

## Performance Summary

| Algorithm | Budget | Episodes | Mean Eval Reward | Reward Std | Solve Rate | Avg Solve Episode | Avg Steps to Solve | Held | Eval ≥ Threshold | Mean Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **sac** | 300000 steps | 2540 | 9356.9 | ±3.3 | 100% | 2367.2 | 128,087 | 100% | 100% | 3503.46s |
| **td3** | 300000 steps | 2632 | 9356.7 | ±2.6 | 100% | 2476.4 | 156,385 | 80% | 100% | 2394.61s |
| **random** | 50000 steps | 7921 | 50.3 | ±5.5 | 0% | N/A | N/A | 0% | 0% | 17.90s |

## How These Runs Were Made

Measured 2026-12-15 on the Jetson's CPU (NumPy agents, 64x64 networks) with `configs/inverteddoublependulum_sac.yaml`,
`configs/inverteddoublependulum_td3.yaml` and `configs/inverteddoublependulum_default.yaml` (random). Each seed ran as
its own `benchmark.py --challenge inverteddoublependulum --agents <agent> --seeds <seed>` process, three at a time, and
the per-seed metrics were merged into this table with `benchmark.summarise_runs`. **Mean Time** is therefore the time
per seed with three runs sharing the six CPU cores.

Per seed (training steps to the first 100-episode average of 9100; final 100-episode training average; greedy
evaluation over 10 episodes):

| Seed | SAC solved at | SAC final | SAC greedy | TD3 solved at | TD3 final | TD3 greedy | Random greedy |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 125,598 | 9350.3 | 9358.4 | 127,643 | 8482.8 | 9356.2 | 57.5 |
| 2 | 122,606 | 9352.0 | 9358.5 | 285,684 | 9158.2 | 9353.9 | 54.8 |
| 3 | 125,667 | 9348.3 | 9350.5 | 126,599 | 9106.8 | 9354.0 | 51.0 |
| 4 | 140,905 | 9352.7 | 9359.8 | 121,097 | 9346.6 | 9359.7 | 44.5 |
| 5 | 125,658 | 9351.9 | 9357.2 | 120,904 | 9140.5 | 9359.8 | 43.8 |

SAC solved and held on all 5 seeds. TD3 solved on all 5 and held on 4: seed 1 reached 9100 at 127,643 steps, then fell
back, ending at a 100-episode training average of 8482.8, while its greedy evaluation scored 9356.2. TD3's seed 2
solved only at 285,684 steps, near the end of the budget, and seed 3 held with a final average of 9106.8, just above
the threshold. Every SAC and TD3 run's greedy evaluation lies between 9350.5 and 9359.8, near the best return of about
9,350 to 9,360 (about 9.35 a step for 1000 steps).
SAC and TD3 tie in greedy evaluation on every paired seed (within 0.1% of each other), so the prediction written
before the runs, SAC more than 1% ahead on at least 3 of 5 seeds, did not hold.

TD3 smooths its target actions with noise of 0.1 here, not SB3's 0.2: a training-doctor diagnosis on seeds 1 to 3
(2026-12-15) found that with 0.2 its critic learned the value of a policy that falls and held on 0 of 3 seeds, against
2 of 3 with 0.1 (the header of `configs/inverteddoublependulum_td3.yaml`).

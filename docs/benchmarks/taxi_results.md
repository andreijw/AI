# Taxi-v4 Multi-Agent Benchmark Results

Comparative benchmark evaluation across reinforcement learning algorithms.

With the action mask: `configs/taxi_dqn.yaml`, `taxi_ppo.yaml` and `taxi_default.yaml`. PPO with `anneal_steps`
1,000,000 (2026-12-16). Each agent and seed ran as its own `benchmark.py --seeds <seed>` run, three at once; this report
gathers them through benchmark.py's own summary, so it holds no learning-curve plot and **Mean Time** is of those
separate runs. One run should give the same results:

```bash
python benchmark.py --challenge taxi --agents dqn ppo random --seeds 1 2 3 4 5 --no-plot
```

Without the mask: [taxi_unmasked_results.md](taxi_unmasked_results.md).

## Benchmark Configuration

- **Challenge / Environment**: `Taxi-v4` (Solved criteria: average reward >= 7)
- **Budget per Run**: each agent's own config (`training.total_steps` or `num_episodes`), shown per agent
- **Seeds Evaluated**: `[1, 2, 3, 4, 5]`
- **Algorithms**: `['dqn', 'ppo', 'random']`

## How a Run Counts as Solved

A run is solved when its average training reward over 100 consecutive
episodes reaches 7. **Avg Solve Episode** is the last episode of
the first such window, and **Avg Steps to Solve** the training steps up to it,
averaged over the solved runs. **Held** is the share of runs with at least
100 episodes whose last 100 average at least 7.
**Eval ≥ Threshold** is the share of runs whose final evaluation
(10 greedy episodes) averaged at least 7; it does not count as a solve.
Evaluation runs on a separate environment and plays the same start states
every time for a seed, so it does not change the training episodes.
A step budget finishes the episode that crosses it, so a run can overshoot its budget by up to one episode.

## Performance Summary

| Algorithm | Budget | Episodes | Mean Eval Reward | Reward Std | Solve Rate | Avg Solve Episode | Avg Steps to Solve | Held | Eval ≥ Threshold | Mean Time (s) | Eval Success |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **dqn** | 200000 steps | 12456 | 8.0 | ±1.1 | 100% | 589.8 | 37,174 | 100% | 80% | 713.61s | 100% |
| **ppo** | 500000 steps | 25618 | 8.0 | ±1.1 | 100% | 4373.8 | 217,030 | 100% | 80% | 705.04s | 100% |
| **random** | 40000 steps | 211 | -187.7 | ±8.3 | 0% | N/A | N/A | 0% | 0% | 8.89s | 16% |

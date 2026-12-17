# Taxi-v4

Drive a taxi across a small walled grid, pick a passenger up at one stand and drop them at another. The first
challenge here whose environment says which actions are legal: with that **action mask** the agent never tries a move
into a wall or a pickup with nobody there, and the question this page answers is what that buys.

## The task

A 5x5 grid with interior walls and four stands, R, G, Y and B. The passenger waits at one stand and wants to go to
another; the taxi starts anywhere. This repository runs Gymnasium's
[`Taxi-v4`](https://gymnasium.farama.org/environments/toy_text/taxi/) through
`rl_taxi.environments.taxi_env.TaxiEnv`, built by `rl_taxi.environments.make_env.make_env_from_config`. It needs
a Gymnasium recent enough to register Taxi-v4 ([usage.md](../../usage.md#taxi-rendering)).

## Observation, action and reward

- **Observation**: Gymnasium gives one integer, the state: the taxi's row and column, where the passenger is (one of
  the stands, or in the taxi) and the destination. The agents here are networks that read a vector, so `TaxiEnv`
  hands them the state's **one-hot**: a vector with one entry per state, all zero but a one at the current state. It
  is the vector `gym.spaces.flatdim` already sizes the agent for, and it lets the network learn each state's value on
  its own, so a result is about the mask, not about how the state was encoded.
- **Action**: `Discrete(6)`: south, north, east, west, pickup, drop-off.
- **Reward**: `-1` for every step, `+20` for the drop-off at the destination, which ends the episode, and `-10` for
  an illegal pickup (nobody there) or drop-off (nobody aboard). A drop-off at another stand with the passenger aboard
  is legal: it costs the usual `-1` and leaves the passenger there.
- **Action mask**: on every reset and step Gymnasium reports `info["action_mask"]`, one entry per action, true where
  it is legal ([Action mask](../README.md#glossary)). It rules out moves into a wall or the edge, a pickup without the
  passenger at the taxi, and a drop-off without the passenger aboard at a stand. With `environment.action_mask:
  false` the wrapper hides it, and the agent learns without it, paying `-10` when it guesses wrong.

## How an episode ends and the solve threshold

The episode is **terminated** by the delivery and **truncated** by the time limit of `200` steps
([terminated and truncated](../foundations.md#terminated-and-truncated)); `info["is_success"]` says which. A run solves
Taxi when its 100-episode training average reaches **7** and holds it when its last 100 episodes still do
(`rl_taxi.benchmark.TaxiChallenge.solve_threshold`) (CHANGELOG.md, 2026-12-16).

Gymnasium registers Taxi-v4 with a threshold of 8 and a comment giving the optimum as 8.46. That figure is for gym's
Taxi-v2 map, before the 2019 map correction added a wall: recomputed on the v2 map, the best possible average over the
300 start states is 8.46; on today's map it is 7.93, so a perfect agent's 100-episode average falls below 8 in 60% of
windows and never below 7 (CHANGELOG.md, 2026-12-16). The start states, discounting and the penalty for a wrong-stand
drop-off do not explain the gap; the wall does.

Exploration counts in the training average the rule judges, and it costs more without the mask: an optimal policy
that takes a random action 1% of the time averages 7.83 with the mask and 7.54 without it, since a random legal
action is never a `-10` (CHANGELOG.md, 2026-12-16). DQN's exploration ends at 1% for that reason.

## Who solves it

With the mask, DQN and PPO solve and hold Taxi on every seed; without it, neither solves it on any seed.
The table is in [results.md](../../results.md#which-agents-solve-which-challenge), and the runs, with the random
floor, in [the Taxi report](../../benchmarks/taxi_results.md) and [the report without the
mask](../../benchmarks/taxi_unmasked_results.md). The committed configs are `configs/taxi_dqn.yaml` and
`configs/taxi_ppo.yaml` with the mask, and their twins `configs/taxi_dqn_unmasked.yaml` and
`configs/taxi_ppo_unmasked.yaml`, which differ in `action_mask: false` and in their output directories only.

## What was hard

- **The registered threshold is out of reach.** See above: Gymnasium's threshold is above the best possible average
  on today's map.
- **What the mask removes.** More than the `-10` actions: moves into walls are masked too, so a masked agent has
  2.78 legal actions per state on average instead of 6 (CHANGELOG.md, 2026-12-16).
- **The mask is the difference.** Seeds 1 to 5 with the committed configs. With the mask, DQN solved and held on all 5
  within its 200,000 steps, at 20,985 to 52,673 steps, its final 100-episode averages 7.30 to 8.11 against the optimum's
  7.93, an average over start states that a 100-episode sample of easy starts can beat ([the Taxi
  report](../../benchmarks/taxi_results.md)). Without it, the same DQN solved on none: its final averages were -205.85
  to -62.10, and one seed never delivered the passenger at all ([the report without the
  mask](../../benchmarks/taxi_unmasked_results.md)). The random agent shows the size of the gap: about -188 with the
  mask, about -765 without ([the Taxi report](../../benchmarks/taxi_results.md)).
- **PPO without the mask learns to do almost nothing wrong, and nothing else.** No seed delivered in its last 100
  training episodes. Greedy evaluation scored exactly -200 on every seed, 200 steps of `-1` with no illegal pickup or
  drop-off; the training averages, -243.47 to -200.18, still held some, each costing 9 more than a step: about 5 an
  episode on the worst seed ([the report without the
  mask](../../benchmarks/taxi_unmasked_results.md)). A likely reading: the pickup that costs `-10` almost everywhere is
  also the only way to the `+20`, and a policy that learns to stop trying it never finds the delivery.
- **PPO with the mask needed its learning rate for longer.** With the learning rate and clip decaying to 0 over its
  500,000 steps, as in every other committed PPO config, it solved and held on 3 of 5 seeds; seeds 1 and 2 ended at
  -113.19 and -7.05 (CHANGELOG.md, 2026-12-16). Decaying over 1,000,000 steps instead, so the run ends with them at
  half their start, it solves and holds on all 5, at 200,129 to 235,573 steps, its final averages 7.58 to 8.36 ([the
  Taxi report](../../benchmarks/taxi_results.md)). It is still slower than DQN, whose seeds needed 37,174 steps on
  average against PPO's 217,030: a likely reason is that DQN's replay buffer reuses each transition for many updates,
  where PPO learns from a rollout for 10 epochs and discards it.

## See it

![Taxi-v4, trained DQN with the action mask: to the passenger at Y, then to R in 13 steps](../../images/taxi_dqn.gif)

DQN of `configs/taxi_dqn.yaml`, seed 1, trained 2026-12-16, not a reported run (final 100-episode training average
8.11). Its final checkpoint delivered the passenger in each of 20 greedy episodes (reset seeds 0 to 19, returns 5 to
14), every one by the shortest route; the clip is the one from reset seed 4, whose return of 8 is nearest their median
(CHANGELOG.md, 2026-12-16). The taxi turns green while the passenger is aboard.

![Taxi-v4, the random agent with the action mask: no illegal move, and no plan](../../images/taxi_random.gif)

The random agent of `configs/taxi_default.yaml`, with the mask: the start of a long episode that it finishes only by
chance. It never drives into a wall or tries a pickup with nobody there, and still wanders.

To record a checkpoint of your own:

```bash
python record.py --config configs/taxi_dqn.yaml --checkpoint checkpoints/taxi/dqn/agent_episode_<n>.pt
```

Frames need pygame-ce, from `rl-challenges`' `toy-text` extra (usage.md, "Taxi (rendering)"); `render_mode: ansi`
prints the grid as text without it.

## Try it

```bash
python train.py --config configs/taxi_dqn.yaml       # or taxi_ppo.yaml; the random baseline is taxi_default.yaml
python train.py --config configs/taxi_dqn_unmasked.yaml   # the same run without the action mask
python benchmark.py --challenge taxi --agents random dqn ppo --seeds 1 --output-dir <scratch> --report <scratch>/report.md
```

Every command is in [usage.md](../../usage.md); [DQN](../algorithms/dqn.md) and [PPO](../algorithms/ppo.md) explain the
agents, and [How each agent works](../../agents.md#action-masks) how each one uses a mask.

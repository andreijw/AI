# InvertedPendulum-v5

Balance a pole on a cart in MuJoCo, the physics engine the robotics tasks use. The task is easy to learn; what makes it
interesting here is the solve rule. [SAC](../algorithms/sac.md) and [TD3](../algorithms/ddpg-td3.md) are measured on
it, in NumPy.

## The task

A pole is hinged on a cart that slides along a rail; the cart is pushed left or right to keep the pole upright. This
repository runs Gymnasium's [`InvertedPendulum-v5`](https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/)
through `rl_invertedpendulum.environments.invertedpendulum_env.InvertedPendulumEnv`, built by
`rl_invertedpendulum.environments.make_env.make_env_from_config`. It needs MuJoCo, `rl-challenges`' `mujoco` extra;
see [usage.md](../../usage.md#mujoco-tasks).

## Observation, action and reward

- **Observation**: `Box(4,)`: the cart's position, the pole's angle, then their velocities.
- **Action**: one force on the cart in `[-3, 3]`, `Box(1,)`. The agents get these bounds from the environment
  (`rl_core.challenges.with_box_action_bounds`), not their default `[-1, 1]`.
- **Reward**: `+1` for every step the pole stays upright, and nothing for the step it falls.

## How an episode ends and the solve threshold

An episode is **terminated** when the pole leans more than `0.2` rad from upright, and **truncated** at `1000` steps
([terminated and truncated](../foundations.md#terminated-and-truncated)), so the best return is the step limit. A run
solves it when its 100-episode training average reaches 950, Gymnasium's `reward_threshold`
(`rl_invertedpendulum.benchmark.InvertedPendulumChallenge.solve_threshold`; [the InvertedPendulum
report](../../benchmarks/invertedpendulum_results.md)): nearly every episode of the window balanced to the time limit,
with the exploration noise of training included.

## Who solves it

Both solve it; SAC on every seed, TD3 on most. The table is in
[results.md](../../results.md#which-agents-solve-which-challenge), and the runs, with the random floor, in [the
InvertedPendulum report](../../benchmarks/invertedpendulum_results.md).

## What was hard

- **The window, not the learning.** Seeds 1 to 5 with the committed configs, 150,000 steps each. In the three runs
  that kept every episode, the policy first ran 10 full episodes in a row at 27,437 to 30,801 steps, but a 100-episode
  average of 950 over 1000-step episodes needs about 95 full episodes more, about 95,000 steps. So every solve landed
  at 120,521 to 128,026 steps of the 150,000
  ([the InvertedPendulum report](../../benchmarks/invertedpendulum_results.md)).
- **Training against greedy play.** SAC solved and held on 5 of 5 seeds and TD3 on 4 of 5. TD3's seed 5 reached a best
  100-episode training average of 915.6 and did not solve, yet its greedy evaluation over 10 episodes scored 1000, as
  every SAC and TD3 seed's did: it kept falling now and then in episodes of 3 to 5 steps, which only training, with its
  exploration noise, shows ([the InvertedPendulum report](../../benchmarks/invertedpendulum_results.md)). The random
  agent's greedy evaluation is about 5.
- **Departures from rl-zoo.** rl-zoo has no entry for this environment, so the configs take its MuJoCo defaults with
  64×64 networks in NumPy and 150,000 steps instead of 1,000,000; the configs' headers list every departure. A seed took
  about 1,690 s for SAC and 1,120 s for TD3 with three runs sharing the CPU ([the InvertedPendulum
  report](../../benchmarks/invertedpendulum_results.md)).

## Try it

```bash
python train.py --config configs/invertedpendulum_sac.yaml   # or invertedpendulum_td3.yaml
python record.py --config configs/invertedpendulum_sac.yaml --checkpoint checkpoints/invertedpendulum/sac/agent_episode_<n>.pt --episodes 3
python train.py --config configs/invertedpendulum_default.yaml   # the random baseline
```

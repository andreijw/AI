# InvertedPendulum-v5 and InvertedDoublePendulum-v5

Balance a pole, then two stacked poles, on a cart in MuJoCo, the physics engine the robotics tasks use. The single
pole is easy to learn; what makes it interesting here is the solve rule. The double pole is harder to keep up and its
threshold leaves almost no room for a fall. [SAC](../algorithms/sac.md) and [TD3](../algorithms/ddpg-td3.md) are
measured on both, in NumPy.

## The task

A pole is hinged on a cart that slides along a rail; the cart is pushed left or right to keep the pole upright. In the
double version a second pole is hinged on top of the first. This repository runs Gymnasium's
[`InvertedPendulum-v5`](https://gymnasium.farama.org/environments/mujoco/inverted_pendulum/) and
[`InvertedDoublePendulum-v5`](https://gymnasium.farama.org/environments/mujoco/inverted_double_pendulum/) through one
wrapper, `rl_invertedpendulum.environments.invertedpendulum_env.InvertedPendulumEnv`, built by
`rl_invertedpendulum.environments.make_env.make_env_from_config` and
`rl_invertedpendulum.environments.make_env.make_double_env_from_config`. Both need MuJoCo, `rl-challenges`' `mujoco`
extra; see [usage.md](../../usage.md#mujoco-tasks).

## Observation, action and reward

- **Observation**: `InvertedPendulum-v5` has `Box(4,)`: the cart's position, the pole's angle, then their velocities.
  `InvertedDoublePendulum-v5` has `Box(9,)`: the cart's position, the sines then the cosines of the two hinge angles,
  the cart's and the hinges' velocities, and a constraint force that is always zero in v5.
- **Action**: one force on the cart, `Box(1,)`: in `[-3, 3]` for the single pole, `[-1, 1]` for the double. The agents
  get these bounds from the environment (`rl_core.challenges.with_box_action_bounds`), not their default `[-1, 1]`.
- **Reward**: single pole, `+1` for every step the pole stays upright, and nothing for the step it falls. Double pole,
  `10` a step less penalties for the tip's distance from upright and for the hinges' speeds, so a still, upright pair
  earns a little under `10` a step; the step it falls earns no `10`, only the penalties.

## How an episode ends and the solve threshold

An episode is **terminated** when the pole leans more than `0.2` rad from upright, and **truncated** at `1000` steps
([terminated and truncated](../foundations.md#terminated-and-truncated)), so the best return is the step limit. A run
solves it when its 100-episode training average reaches 950, Gymnasium's `reward_threshold`
(`rl_invertedpendulum.benchmark.InvertedPendulumChallenge.solve_threshold`; [the InvertedPendulum
report](../../benchmarks/invertedpendulum_results.md)): nearly every episode of the window balanced to the time limit,
with the exploration noise of training included.

The double pendulum is **terminated** when the tip of the upper pole drops to a height of `1` or below, and truncated
at the same `1000` steps, so its best return is about 9,350: about 9.35 a step even when perfectly balanced. It solves
at a 100-episode training average of 9100, also Gymnasium's `reward_threshold`
(`rl_invertedpendulum.benchmark.InvertedDoublePendulumChallenge.solve_threshold`; [the InvertedDoublePendulum
report](../../benchmarks/inverteddoublependulum_results.md)). That is about 97% of the best return, so the window
absorbs only a few falls, and the exploration that moves the cart and swings the poles costs reward on every step.

## Who solves it

Both solve the single pendulum; SAC on every seed, TD3 on most. Both solve the double pendulum on every seed; SAC
holds it on every seed, TD3 on most. The table is in
[results.md](../../results.md#which-agents-solve-which-challenge), and the runs, with the random floor, in [the
InvertedPendulum report](../../benchmarks/invertedpendulum_results.md) and [the InvertedDoublePendulum
report](../../benchmarks/inverteddoublependulum_results.md).

## What was hard

- **The window, not the learning.** On the single pendulum, seeds 1 to 5 with the committed configs, 150,000 steps each.
  In the three runs that kept every episode, the policy first ran 10 full episodes in a row at 27,437 to 30,801 steps,
  but a 100-episode average of 950 over 1000-step episodes needs about 95 full episodes more, about 95,000 steps. So
  every solve landed at 120,521 to 128,026 steps of the 150,000 ([the InvertedPendulum
  report](../../benchmarks/invertedpendulum_results.md)).
- **Training against greedy play.** SAC solved and held on 5 of 5 seeds and TD3 on 4 of 5. TD3's seed 5 reached a best
  100-episode training average of 915.6 and did not solve, yet its greedy evaluation over 10 episodes scored 1000, as
  every SAC and TD3 seed's did: it kept falling now and then in episodes of 3 to 5 steps, which only training, with its
  exploration noise, shows ([the InvertedPendulum report](../../benchmarks/invertedpendulum_results.md)). The random
  agent's greedy evaluation is about 5.
- **Departures from rl-zoo.** rl-zoo has no entry for this environment, so the configs take its MuJoCo defaults with
  64×64 networks in NumPy and 150,000 steps instead of 1,000,000; the configs' headers list every departure. A seed took
  about 1,690 s for SAC and 1,120 s for TD3 with three runs sharing the CPU ([the InvertedPendulum
  report](../../benchmarks/invertedpendulum_results.md)).
- **The double pendulum: the same window, almost no slack.** Seeds 1 to 5 with the committed configs, 300,000 steps
  each. SAC solved and held on all 5, at 122,606 to 140,905 steps, its final 100-episode averages 9348 to 9353 against
  a best of about 9,350. TD3 solved on all 5 but held on 4: seed 1 reached 9100 at 127,643 steps and ended at 8482.8,
  a few falls in the window being enough to drop below a threshold at 97% of the best return. Greedy evaluation was
  9350.5 to 9359.8 for every SAC and TD3 run, and about 50 for the random agent; a seed took about 3,500 s for SAC and
  2,400 s for TD3 with three runs sharing the CPU ([the InvertedDoublePendulum
  report](../../benchmarks/inverteddoublependulum_results.md)).
- **TD3's target smoothing.** With SB3's `target_policy_noise` of 0.2, TD3's critic on the double pendulum learned the
  value of a policy that falls, since the pair cannot stay up under actions perturbed that much: it held 9100 on 0 of
  3 seeds, against 2 of 3 with 0.1, which the committed config uses (TESTING.md `TR-41`).

## See it

![InvertedPendulum-v5, trained SAC: the cart keeps the pole upright](../../images/invertedpendulum_sac.gif)

The single pendulum: SAC of `configs/invertedpendulum_sac.yaml`, seed 1, trained 2026-12-15, not a reported run (final
100-episode training average 1000). Its final checkpoint scored 1000 in each of 20 greedy episodes (reset seeds 0 to
19); the clip is the first 10 s of the one from reset seed 0 (CHANGELOG.md, 2026-12-15).

![InvertedDoublePendulum-v5, trained SAC: both poles kept upright](../../images/inverteddoublependulum_sac.gif)

The double pendulum: SAC of `configs/inverteddoublependulum_sac.yaml`, seed 1, trained 2026-12-15, not a reported run
(final 100-episode training average 9350.28). Its final checkpoint plays one greedy episode from reset seed 8, the
middle of 20 such episodes (reset seeds 0 to 19, returns 9357.31 to 9358.74, every one 1000 steps): the clip is its
first 10 s, cropped to the cart and poles (CHANGELOG.md, 2026-12-15).

## Try it

```bash
python train.py --config configs/invertedpendulum_sac.yaml   # or invertedpendulum_td3.yaml
python record.py --config configs/invertedpendulum_sac.yaml --checkpoint checkpoints/invertedpendulum/sac/agent_episode_<n>.pt --episodes 3
python train.py --config configs/invertedpendulum_default.yaml   # the random baseline
python train.py --config configs/inverteddoublependulum_sac.yaml   # or inverteddoublependulum_td3.yaml
```

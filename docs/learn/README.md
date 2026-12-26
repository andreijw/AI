# Learning reinforcement learning and robot navigation with this repository

A learning track through the code, the measurements and the mistakes of this repository: from the loop between an agent
and an environment, through sixteen challenges and the algorithms that solve them, to a robot that estimates where it
is, maps what it sees, plans a path and runs a trained policy on a Jetson, and then to the robot's own software: a
virtual robot that runs the real drivers, one loop that shares the drive between the keys, voice and the tasks, the
ways it stops, and what it does on a map it made. Every page points at the code that does the
thing it teaches, and every number on it comes from a benchmark report or a dated entry of
[CHANGELOG.md](../../CHANGELOG.md).

## Start here

**Who it is for.** Someone who can read Python and NumPy and has met the idea of training a model, but not necessarily
reinforcement learning; and someone who knows reinforcement learning and wants to see what it takes to make each agent
learn, and then to put it on a robot. It is not a replacement for a textbook: it teaches each idea where this code uses
it, with the fixes that were needed to make it work.

**What to install.** Reading needs nothing. Running a command from a page needs the virtual environment, and the
challenges that use Box2D, the PyTorch backend or the video extras need their extras: follow
[usage.md, Installation](../usage.md#installation), which is the one place the install commands live. Each challenge
page ends with one train and one record command that work as written once the environment is set up. The robot pages
need the `rl-hardware` distribution's `virtual` extra (MuJoCo), which [usage.md, The virtual
robot](../usage.md#the-virtual-robot) installs; they need neither a robot, a microphone nor a display.

**What to read, in order.**

1. [Foundations](foundations.md): the episode loop, the two ways an episode ends, returns and bootstrapping, and what
   "solved" and "held" mean. Every other page uses these words as that page defines them.
2. [CartPole](challenges/cartpole.md), with its algorithms, one after another: [Policy
   gradients](algorithms/policy-gradient.md) (REINFORCE, then the Actor-Critic), [PPO](algorithms/ppo.md) and
   [DQN](algorithms/dqn.md). Four ideas on one small problem.
3. [Acrobot](challenges/acrobot.md) and [MountainCar](challenges/mountaincar.md): exploration, when the reward says
   "not yet" for a long time. [Taxi](challenges/taxi.md) beside them: what an action mask buys when the environment
   says which actions are legal.
4. [Pendulum](challenges/pendulum.md), the first continuous action space, with [DDPG and
   TD3](algorithms/ddpg-td3.md) and [SAC](algorithms/sac.md).
5. [LunarLander](challenges/lunarlander.md), then [BipedalWalker](challenges/bipedalwalker.md): the larger problems;
   [InvertedPendulum and InvertedDoublePendulum](challenges/invertedpendulum.md), the first MuJoCo tasks, beside them,
   then the MuJoCo locomotion tasks [Hopper](challenges/hopper.md) and [HalfCheetah](challenges/halfcheetah.md), and
   [Reacher](challenges/reacher.md), an arm that reaches for a target.
6. [Navigation](challenges/navigation.md), then the navigation track from [the simulator and its
   sensors](navigation/sim-and-sensors.md) to [export to the robot](navigation/export-to-robot.md).
7. The robot, after the navigation track: [the virtual robot](robot/virtual-robot.md), [the runtime](robot/runtime.md)
   that shares the drive, [how it stops](robot/stopping.md), [its behaviour on a map](robot/behaviour.md),
   [voice](robot/voice.md), [sound](robot/sound.md) and [following a person](robot/following.md).

A reader short of time can take one path: foundations, CartPole with [PPO](algorithms/ppo.md), and the navigation
challenge. When a result looks wrong, [the fixes that apply to every
agent](foundations.md#fixes-that-apply-to-every-agent) are the first things to check.

## Learning path

- [Foundations](foundations.md)
- Challenges: [CartPole-v1](challenges/cartpole.md), [Acrobot-v1](challenges/acrobot.md),
  [MountainCar-v0](challenges/mountaincar.md), [Pendulum-v1](challenges/pendulum.md),
  [LunarLander-v3](challenges/lunarlander.md), [BipedalWalker-v3](challenges/bipedalwalker.md),
  [InvertedPendulum-v5 and InvertedDoublePendulum-v5](challenges/invertedpendulum.md),
  [Hopper-v5](challenges/hopper.md), [HalfCheetah-v5](challenges/halfcheetah.md), [Reacher-v5](challenges/reacher.md),
  [Taxi-v4](challenges/taxi.md), [Navigation-v0](challenges/navigation.md)
- Algorithms: [Policy gradients](algorithms/policy-gradient.md), [PPO](algorithms/ppo.md),
  [DQN and its variants](algorithms/dqn.md), [DDPG and TD3](algorithms/ddpg-td3.md), [SAC](algorithms/sac.md)
- Navigation track, after the Navigation challenge: [the simulator and its sensors](navigation/sim-and-sensors.md),
  [estimation](navigation/estimation.md), [mapping](navigation/mapping.md), [SLAM](navigation/slam.md),
  [planning and control](navigation/planning.md), [exploration](navigation/exploration.md), where the robot chooses
  its own goals, [export to the robot](navigation/export-to-robot.md), where a trained policy reaches the Jetson, and
  [motors](navigation/motors.md), where a wheel speed becomes a duty and the wheels are calibrated
- The robot, after the navigation track: [the virtual robot](robot/virtual-robot.md), [the runtime and the
  arbiter](robot/runtime.md), [stopping](robot/stopping.md), [behaviour: places, routes and tasks](robot/behaviour.md),
  [voice](robot/voice.md), [sound](robot/sound.md) and [following a person](robot/following.md)

## Challenges and algorithms at a glance

One row per challenge: its action space, what makes it hard, the algorithms with a committed config in
[`configs/`](../../configs/), and who solves and holds it. The last column only points: the measured numbers are in
the row of [results.md](../results.md#which-agents-solve-which-challenge) and in the report linked in the row, and
"solves" and "holds" mean what the [glossary](#glossary) says. Challenges that share a page share its link.

| Challenge | Actions | What makes it hard | Algorithms with a committed config | Solves and holds, as results.md states it |
| :--- | :--- | :--- | :--- | :--- |
| [CartPole-v1](challenges/cartpole.md) | discrete | a time limit that is not a failure | [REINFORCE and Actor-Critic](algorithms/policy-gradient.md), [PPO](algorithms/ppo.md), [DQN](algorithms/dqn.md) | PPO, Actor-Critic and DQN solve and hold; REINFORCE solves on most seeds and holds on fewer; [report](../benchmarks/cartpole_results.md) |
| [Acrobot-v1](challenges/acrobot.md) | discrete | no sign of progress until the first success | [PPO](algorithms/ppo.md), [DQN](algorithms/dqn.md) | both solve and hold; no report, see [results.md](../results.md#which-agents-solve-which-challenge) |
| [MountainCar-v0](challenges/mountaincar.md) | discrete | sparse reward, exploration | [DQN](algorithms/dqn.md) | solves, holds on only some seeds; no report |
| [MountainCarContinuous-v0](challenges/mountaincar.md) | continuous | exploration, a cost for acting, a tempting standstill | [DDPG and TD3](algorithms/ddpg-td3.md) | both solve and hold; no report |
| [Pendulum-v1](challenges/pendulum.md) | continuous | no true end, only a time limit | [Actor-Critic](algorithms/policy-gradient.md), [PPO](algorithms/ppo.md), [DDPG and TD3](algorithms/ddpg-td3.md), [SAC](algorithms/sac.md) | DDPG, TD3 and SAC solve and hold; PPO solves, holds on most seeds; the Actor-Critic solves on some seeds and holds on none; [report](../benchmarks/pendulum_results.md) (no TD3 or SAC row) |
| [LunarLander-v3](challenges/lunarlander.md) | discrete | many-part shaped reward, long episodes | [DQN](algorithms/dqn.md) | solves and holds; no report |
| [LunarLanderContinuous-v3](challenges/lunarlander.md) | continuous | the same, with two engine throttles | [TD3](algorithms/ddpg-td3.md), [SAC](algorithms/sac.md) | both solve and hold; [report](../benchmarks/lunarlander_continuous_results.md) (TD3 only) |
| [BipedalWalker-v3](challenges/bipedalwalker.md) | continuous | four joints, long episodes, falls | [TD3](algorithms/ddpg-td3.md), [SAC](algorithms/sac.md) | SAC solves on most seeds and holds on one; TD3 solves on some and holds on none; [report](../benchmarks/bipedalwalker_results.md) |
| [InvertedPendulum-v5](challenges/invertedpendulum.md) | continuous | a fall ends the episode, and solving asks for nearly every episode to run to the time limit | [TD3](algorithms/ddpg-td3.md), [SAC](algorithms/sac.md) | SAC solves and holds; TD3 solves and holds on most seeds; [report](../benchmarks/invertedpendulum_results.md) |
| [InvertedDoublePendulum-v5](challenges/invertedpendulum.md) | continuous | two stacked poles, and a threshold at 97% of the best return | [TD3](algorithms/ddpg-td3.md), [SAC](algorithms/sac.md) | SAC solves and holds; TD3 solves, holds on most seeds; [report](../benchmarks/inverteddoublependulum_results.md) |
| [Hopper-v5](challenges/hopper.md) | continuous | three joints, falls end the episode, and a return with no cap: the threshold asks for speed, not just balance | [TD3](algorithms/ddpg-td3.md), [SAC](algorithms/sac.md) | neither solves within 1,000,000 steps; both hop forward; [report](../benchmarks/hopper_results.md) |
| [HalfCheetah-v5](challenges/halfcheetah.md) | continuous | six joints, no fall and no early end, and a return with no cap that can go negative: a policy can settle in a gait that runs, but slowly, or on its back | [TD3](algorithms/ddpg-td3.md), [SAC](algorithms/sac.md) | SAC and TD3 both solve and hold, early in the budget; [report](../benchmarks/halfcheetah_results.md) |
| [Reacher-v5](challenges/reacher.md) | continuous | a new target every episode, a reward that charges for torque, and a training average that pays for exploration's noise: greedy play beats the threshold before training does | [TD3](algorithms/ddpg-td3.md), [SAC](algorithms/sac.md) | neither solves within 150,000 steps; both reach the threshold in greedy evaluation; [report](../benchmarks/reacher_results.md) |
| [Taxi-v4](challenges/taxi.md) | discrete | illegal actions, and an action mask that rules them out | [PPO](algorithms/ppo.md), [DQN](algorithms/dqn.md), each with and without the mask | with the mask DQN and PPO solve and hold; without it neither solves; [report](../benchmarks/taxi_results.md) |
| [Navigation-v0](challenges/navigation.md) | discrete | this repository's own simulator; sensors, obstacles | [PPO](algorithms/ppo.md), [DQN](algorithms/dqn.md) | DQN solves and holds; PPO solves, holds on few; [report](../benchmarks/navigation_results.md) |
| [NavigationContinuous-v0](challenges/navigation.md) | continuous | the same, with speed and turn rate | [PPO](algorithms/ppo.md), [TD3](algorithms/ddpg-td3.md) | TD3 solves and holds; PPO solves, does not hold; [report](../benchmarks/navigation_continuous_results.md) |

## Glossary

The one place these words are defined. Where a page uses one differently, this page is wrong or that page is: say so
in a pull request.

**Episode.** One run of the task from `reset` to the step where `terminated` or `truncated` is true.
[Foundations](foundations.md#the-episode-loop).

**Step.** One call of `env.step(action)`: the agent acts, the environment answers with the next observation and a
reward. [Foundations](foundations.md#the-episode-loop).

**Step budget.** The length of a training run in environment steps (`training.total_steps` in a config), counted over
all episodes, the one that finishes the budget included; `training.num_episodes` is used when no step budget is set.
Budgets are set against rl-zoo's, and each challenge's report names them. [Foundations](foundations.md#the-episode-loop)
and [the fixes](foundations.md#fixes-that-apply-to-every-agent) (CHANGELOG.md, 2026-10-16).

**Terminated.** The task reached a state it defines as an end (the pole fell, the lander crashed, the goal was
reached). Nothing follows, so the value after it is zero.
[Foundations](foundations.md#terminated-and-truncated).

**Truncated.** Something outside the task stopped the episode, usually a time limit. The agent was not in trouble and
the state after it still has a value, so an agent with a critic bootstraps from it.
[Foundations](foundations.md#terminated-and-truncated).

**Return.** The sum of the rewards from a step on, each discounted by `gamma` for every step it lies ahead:
`G_t = r_t + gamma * G_{t+1}`. [Foundations](foundations.md#returns-and-bootstrapping).

**Bootstrapping.** Building an estimate from an estimate: a target made of the reward and `gamma` times the critic's
own value of the next state, instead of the whole return. Lower variance, and a bias, since the estimate is part of
its own target. [Foundations](foundations.md#returns-and-bootstrapping).

**Critic.** A network that learns to predict the return from a state (`V(s)`), or from a state and an action (`Q`).
The Actor-Critic and PPO use one as a baseline and to bootstrap; DQN's network is one; DDPG's actor climbs one, and TD3
and SAC use two. [Policy gradients](algorithms/policy-gradient.md#the-idea), [DQN](algorithms/dqn.md#the-idea) and
[DDPG and TD3](algorithms/ddpg-td3.md#the-idea).

**Actor.** The network that chooses the action, the policy. The counterpart of the critic.
[Policy gradients](algorithms/policy-gradient.md#the-idea).

**On-policy.** Learns from data the current policy just collected, which is discarded once the policy has moved:
REINFORCE and the Actor-Critic use each episode once, PPO a rollout for a few passes, corrected by a clipped ratio.
[PPO](algorithms/ppo.md#the-idea).

**Off-policy.** Learns from stored transitions whatever policy produced them, so each is reused: DQN, DDPG, TD3 and
SAC. [DQN](algorithms/dqn.md#the-idea).

**Replay buffer.** The store of past transitions an off-policy agent samples mini-batches from, so that consecutive,
correlated steps are not trained on together. [DQN](algorithms/dqn.md#the-idea).

**Target network.** A slowly moving copy of a critic that builds the targets, so the estimate does not chase itself.
[DQN](algorithms/dqn.md#the-idea) and [DDPG and TD3](algorithms/ddpg-td3.md#the-idea).

**Action mask.** The legal actions of the current state, reported by the environment in `info["action_mask"]` on
every reset and step: one entry per action, true where it is legal. An agent given one chooses among the legal actions
only and learns as if the others did not exist. [How each agent works](../agents.md#action-masks) and
[Taxi](challenges/taxi.md).

**Seed.** The number that fixes a run's random numbers. A run draws the environment's, the weights', the exploration's
and the sampling's from separate streams of it. The published reports use a fixed list of seeds and `train.py` uses
another, so a single `train.py` run can land on either side of a report's solve rate.
[Foundations](foundations.md#fixes-that-apply-to-every-agent) (CHANGELOG.md, 2026-10-19).

**Solved.** A run solves a challenge when its training reward, averaged over a rolling window of consecutive episodes,
first reaches the challenge's threshold. Only full windows count, and the window is 100 episodes (CHANGELOG.md,
2026-10-16). The rewards are those the agent earned while training, exploration included. `classify_run` in
[`benchmark.py`](../../benchmark.py) decides it. [Foundations](foundations.md#solved-and-held).

**Held.** A run holds the challenge when its last window of episodes still averages at or above the threshold: it can
solve and then fall back, which is solving without holding. [Foundations](foundations.md#solved-and-held).

**Greedy evaluation.** Playing the policy's most likely action, with no exploration, on its own environment and from
fixed start states, after training or every `eval_frequency` episodes. It is reported beside the solve rate; reaching
the threshold in it is recorded but is not a solve. [Foundations](foundations.md#solved-and-held).

**Scan matching.** Finding the pose at which a lidar scan's end points fall on a map's occupied cells. Here the map is
the log-odds grid, read through its distance field (how far each cell is from the nearest occupied one), and the pose
minimises the end points' distances from the map plus its distance from the odometry's prediction.
[SLAM](navigation/slam.md#scan-matching).

**Threshold.** The challenge's `solve_threshold`: the score Gymnasium or this repository calls the task done. Each
challenge page states its own. [Foundations](foundations.md#solved-and-held).

**Duty.** The share of the supply's power a motor board sends to a motor, signed for the direction, from full
reverse to full forward. Not a speed: a wheel's speed for a duty is what the drive's calibration measures.
[Motors](navigation/motors.md).

**Dead zone.** The duties too small to turn a wheel: below them the motor's torque does not beat the gearbox's
friction. A wheel at rest needs a little more to start, its breakaway.
[Motors](navigation/motors.md#what-a-motor-does-with-a-duty).

**Frontier.** A known free cell of the map with a never-observed cell beside it: the places a robot can go to learn
more. Cells that touch form a cluster, and the explorer drives to the cluster whose unknown area, discounted by the
distance, is worth most. [Exploration](navigation/exploration.md#what-a-frontier-is).

**Coverage.** The share of the region a robot could see, from the true arena, that its map holds as known free: how
much of the reachable space an exploration has mapped. [Exploration](navigation/exploration.md#how-it-is-evaluated).

**Tick.** One pass of the robot's loop: the runner reads the sensors, calls the robot step and applies its outputs, on
a grid of ticks `rl_hardware.runtime.runner.RunParams.period_ns` apart from the run's start. Not an environment step.
[The runtime](robot/runtime.md).

**Robot step.** The function the loop calls once a tick (`rl_hardware.runtime.contract.RobotStep`): sensors in,
outputs out, the same on the virtual robot and the robot. Not Gymnasium's `env.step`. [The runtime](robot/runtime.md).

**Arbiter.** The part of the loop that decides which source drives (`rl_hardware.runtime.arbiter.Arbiter`): the keys
and voice at user priority outrank the task, a stop outranks any move, and every refusal is recorded with its reason.
[The runtime](robot/runtime.md).

**Lease.** A move that ends on its own: a voice command drives for a while and then lets go, so a phrase the robot
misheard cannot drive it forever, and a lease another source of its own rank took over does not drive again. [The
runtime](robot/runtime.md), [Voice](robot/voice.md).

**Task (the executive's).** One item of the robot's task list (`rl_hardware.runtime.executive.Task`): explore, go to a
place, go home, follow; the executive (`rl_hardware.runtime.executive.Executive`) runs them in order, and a task
given by voice replaces the running one. Not a challenge's task. [Behaviour](robot/behaviour.md).

**Leg.** One go-to of a route: a route to a named place and back is two legs, and a leg that fails halts the drive
rather than let the next one start from the wrong place. [Behaviour](robot/behaviour.md).

**Echo gate.** The voice listener's rule that what it hears while the robot is sounding, or just after, is posted with
no intent, so the robot does not obey its own speaker; it judges by when the words ended, and a stop always counts.
[Voice](robot/voice.md), [Sound](robot/sound.md).

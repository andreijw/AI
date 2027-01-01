# RL and Robot Navigation

[![CI](https://github.com/andreijw/AI/actions/workflows/ci.yml/badge.svg)](
https://github.com/andreijw/AI/actions/workflows/ci.yml)

A pure-NumPy reinforcement-learning framework and a NumPy robot navigation library for embedded boards,
developed and tested on a Jetson Orin.

![A trained TD3 agent driving a disc robot through a random room to its goal in NavigationContinuous-v0](
docs/images/navigation_continuous_td3.gif)

- **499 of 500** fresh layouts reached by the A\* navigator driving on its own lidar SLAM pose and map, with no
  collision ([planning report, SLAM rows](docs/benchmarks/planning_results.md#slam-rows-plan-7))
- **96 %** of evaluation rooms reached by TD3, a learned policy, after 100,000 steps (100 greedy episodes on each of
  5 seeds)
  ([NavigationContinuous report](docs/benchmarks/navigation_continuous_results.md))
- **5 of 5** seeds solve CartPole-v1 with PPO within 200,000 steps, and all 5 hold it
  ([CartPole report](docs/benchmarks/cartpole_results.md))

All three are measured in simulation; nothing has run on a real robot yet ([Status and limits](#status-and-limits)).

New to reinforcement learning or to robot navigation? Start with the
[learning track](docs/learn/README.md): foundations, a page for each challenge and each algorithm, and the
navigation track from sensors to the robot, with a glossary and a one-table overview of every challenge.

## What's inside

Eleven Gymnasium environments and two navigation environments of this project's own, each with a committed config per
agent. Every agent is written in NumPy; only DDPG, TD3 and SAC have an optional PyTorch backend. The table lists
the agents that solve each challenge, measured on seeds 1 to 5 (MountainCar-v0, LunarLander DQN and
LunarLanderContinuous TD3 also on 11 to 15); the full table with every agent, how long each holds its score, and the
caveats is in [docs/results.md](docs/results.md).

| Challenge | Agents and seeds solved ("holds": still at the threshold at the end) | Report |
| :--- | :--- | :--- |
| CartPole-v1 | PPO, DQN and Actor-Critic 5 of 5; REINFORCE 4 of 5 (holds 3) | [report](docs/benchmarks/cartpole_results.md) |
| Pendulum-v1 | SAC, DDPG, TD3 and PPO 5 of 5 (PPO holds 4); continuous Actor-Critic reaches -200 on 2 of 5, holds it on none | [report](docs/benchmarks/pendulum_results.md) (no TD3 or SAC row; see [results](docs/results.md)) |
| Acrobot-v1 | PPO and DQN 5 of 5 (DQN's floor was tuned on seeds 1 to 5, no held-out run) | [results](docs/results.md) |
| MountainCar-v0 | DQN reaches -110 on 10 of 10 seeds but holds it on 3 of 10 | [results](docs/results.md) |
| MountainCarContinuous-v0 | DDPG and TD3 5 of 5 | [results](docs/results.md) |
| LunarLander-v3 | DQN 5 of 5 | [results](docs/results.md) |
| LunarLanderContinuous-v3 | SAC and TD3 5 of 5 | [report](docs/benchmarks/lunarlander_continuous_results.md) (TD3 only; SAC in [results](docs/results.md)) |
| BipedalWalker-v3 | SAC 4 of 5 (holds 1); TD3 2 of 5 (holds 0) | [report](docs/benchmarks/bipedalwalker_results.md) |
| InvertedPendulum-v5 | SAC 5 of 5 (holds 5); TD3 4 of 5 (holds 4; seed 5 peaks at 915.6); greedy evaluation 1000 on all 10 runs | [report](docs/benchmarks/invertedpendulum_results.md) |
| InvertedDoublePendulum-v5 | SAC 5 of 5 (holds 5); TD3 5 of 5 (holds 4; seed 1 falls back to 8482.8); greedy evaluation 9350 to 9360 on all 10 runs | [report](docs/benchmarks/inverteddoublependulum_results.md) |
| Hopper-v5 | SAC 0 of 5, TD3 0 of 5 within 1,000,000 steps (final 100-episode averages 2443 to 3487); greedy evaluation 826 to 3621, random 15 to 28 | [report](docs/benchmarks/hopper_results.md) |
| HalfCheetah-v5 | SAC 5 of 5 (holds 5); TD3 5 of 5 (holds 5), each within 174,000 of its 1,000,000 steps; greedy evaluation 7023 to 11100 | [report](docs/benchmarks/halfcheetah_results.md) |
| Reacher-v5 | SAC 0 of 5, TD3 0 of 5 on seeds 3 to 7 (threshold -5, not Gymnasium's -3.75; final 100-episode averages -6.08 to -5.40); greedy evaluation -4.96 to -3.79, an arm left still -11.5 | [report](docs/benchmarks/reacher_results.md) |
| Taxi-v4 | With the action mask: DQN and PPO 5 of 5 (both hold 5); without it, neither on any seed (threshold 7, not Gymnasium's 8; see [the page](docs/learn/challenges/taxi.md)) | [report](docs/benchmarks/taxi_results.md), [without the mask](docs/benchmarks/taxi_unmasked_results.md) |
| Navigation-v0 | DQN 5 of 5 (threshold: a reward of 7, not a success rate); PPO reaches the threshold on 5 of 5 but holds it on 1 | [report](docs/benchmarks/navigation_results.md) |
| NavigationContinuous-v0 | TD3 5 of 5; PPO reaches it on 5 of 5 but holds it on 0 | [report](docs/benchmarks/navigation_continuous_results.md) |

A run is **solved** when its average training reward over 100 episodes reaches the challenge's threshold, and
**held** when its last 100 episodes still do. The published benchmarks use seeds 1 to 5; `train.py` uses seed
42, so a single run can land on the unlucky side of these numbers.

## Robot navigation

`Navigation-v0` and `NavigationContinuous-v0` put a disc robot in a randomly laid-out room, seeing its range
sensors (five HC-SR04 sonars, or a 64-beam lidar) and told the goal's distance and bearing. The simulator is NumPy
only and `rl_navigation.gym_env` needs neither the training framework nor `rl_core`, so another
project can import it. TD3 reaches the goal in 96% of 100 held-out layouts after 100,000 steps; the random agent in
1%.

`rl_navigation.estimation` finds the robot's pose on a known map from wheel encoders and range readings, with an
extended Kalman filter (EKF) and Monte Carlo localization (MCL, which starts from anywhere and recovers from being
carried elsewhere). In simulation the EKF's position error is a few millimetres while tracking, but it recovers from
a kidnapping in 12 to 28% of runs against MCL's 86 to 98%
([comparison report](docs/benchmarks/localization_results.md)). The video of one trial is written by
`python -m rl_navigation.localization_video`.

`rl_navigation.mapping` builds an occupancy grid from the same scans at known poses: on fresh seeds the lidar map
is 99.96 % accurate with no false occupied cell, while a map built from wheel odometry alone falls to 34 % precision,
which is what SLAM is for.

![One frame of the seed-101 lidar localization video](docs/images/localization_seed101_step381.png)

Details and the measurements are in [the navigation track](docs/learn/navigation/sim-and-sensors.md); installing on a
robot is in [docs/navigation.md](docs/navigation.md).

## The robotics ladder

Where this is going, from the roadmap ([docs/roadmap.md](docs/roadmap.md)):

- **Learning in simulation: done.** Classic control, Box2D and navigation challenges, REINFORCE to SAC.
- **Knowing where it is: current.** Odometry, EKF and MCL work in simulation, and so does mapping with known poses;
  lidar scan-matching SLAM passes its judged gates on fresh seeds (about 1 cm aligned error in 5 m rooms, 2 to 4 cm on a
  10 m arena; CHANGELOG.md, 2026-11-29), and landmark EKF-SLAM runs at 6.4 cm but failed 2 of its 9 judged gates; loop
  closure is open.
- **Planning and driving: done in simulation.** A\* on an occupancy grid, path smoothing and a pure-pursuit follower,
  judged on held-out layouts against TD3 and DQN (the 2026-11-19 [report](docs/benchmarks/planning_results.md)).
  Since the online map's false-wall fix (CHANGELOG.md, 2026-11-22) and edge-cell fix it reaches the goal on 98.8 to
  99.6 % of fresh layouts at nominal sensors with no collision (the discrete planner one layout below its 99 % gate,
  failing the same layouts as before the edge-cell fix), and on about 95 % at heavy range noise, where it collides about
  as often as TD3 (CHANGELOG.md, 2026-11-29). On the robot's 360-beam lidar it reaches 99.8 % at nominal sensors with no
  collision, but stalls under range noise more than on the sonars, the discrete planner most (TESTING.md `PLAN-6`).
  Driving on the scan-matching SLAM's own pose and map instead of the truth, it reaches 99.8 % (continuous) and 100 %
  (discrete) of the layouts with no collision and no divergence, about 1.3 cm from the true pose, but misses two of its
  registered gates: a little slower than on the true pose (continuous), and over its step-time bound on one Jetson core
  since SLAM's finer matching grid (TESTING.md `PLAN-7`). With no goal, the frontier explorer maps an unknown arena on
  its own SLAM: 500 of 500 fresh layouts explored with no collision and a coverage median of 99.5 %, passing nine of ten
  registered gates; it misses the one on time against exploring on the true map, as the same explorer does on the true
  pose ([exploration report](docs/benchmarks/exploration_results.md)). The same explorer and SLAM drive a virtual robot
  in MuJoCo on its own lidar and wheel encoders: 100 of 100 fresh rooms explored with no contact, but coverage reaches
  99 % in 94 against the 95 registered
  ([virtual robot report](docs/benchmarks/virtual_exploration_results.md)). Those reports are of SLAM's 5 cm map;
  its map is now 2.5 cm, to draw thinner walls, and is not yet judged (CHANGELOG.md, 2026-12-31). On the virtual
  robot a behaviour layer runs tasks under one command arbiter: it explores, then goes to poses and named places, the
  keys and voice sharing the drive with it, and a voice task ("robot go to desk", "robot go home", "robot explore")
  replaces the running one (CHANGELOG.md, 2026-12-24). Camera perception in progress: following a simulated person
  on the virtual robot (CHANGELOG.md, 2026-12-25); next, fiducial markers.
- **The real robot: planned, nothing run yet.** Robot components first (GPIO pins and LEDs, the HC-SR04 sonar,
  motor driving, voice commands), then the lidar, ROS 2 nodes and fitting the simulated noise to real readings.
  Beyond it, proposed only: MuJoCo robots and arms, GPU-parallel simulation, Isaac Lab, multi-agent navigation.

## Status and limits

**Works:** ten benchmark challenges with agents from REINFORCE to SAC, and localization (EKF and Monte Carlo) in
simulation, and SLAM on a lidar in simulation (scan matching passes its judged gates, about 1 cm aligned error in 5 m
rooms and 2 to 4 cm on a 10 m arena; landmark EKF-SLAM failed 2 of its 9). **Not yet:** nothing has run on a real robot;
loop closure is open, A\* planning with a path follower passed its judged gates in simulation, and the hardware is open.
Driving on its own SLAM, the navigator misses two of its registered gates (see the planning step of
[the robotics ladder](#the-robotics-ladder)), and the challenge table's caveats are in
[docs/results.md](docs/results.md).

## Quick start

Requirements: Python 3.12. The setup scripts install the five distributions under `packages/` in editable mode
with the dev tools (`requirements-dev.txt`) and the extras: `video` and `onnx` (`rl-core`), `torch` with the gpu
profile, `box2d` and `mujoco` (`rl-challenges`), and `virtual` (`rl-hardware`, MuJoCo for the virtual robot); on
Windows Box2D needs the MSVC C++ build tools, and without them `setup.ps1` goes on without it.

```bash
./setup.sh                  # Linux and macOS: .venv with the CPU profile, then the CI checks
./setup.sh --profile gpu    # adds PyTorch (.venv-gpu), for the DDPG, TD3 and SAC backend
```

```powershell
.\setup.ps1                 # Windows: Python 3.12, .venv, dependencies, then the CI checks
```

### LunarLander (Box2D)

LunarLander and BipedalWalker need Box2D, which both setup scripts build (`box2d-py`, from source with `swig`;
`setup.ps1` only where the MSVC C++ build tools are installed). By hand, and what happens without it, see
[Installation in docs/usage.md](docs/usage.md#lunarlander-box2d).

### InvertedPendulum, InvertedDoublePendulum, Hopper and HalfCheetah (MuJoCo)

InvertedPendulum, InvertedDoublePendulum, Hopper and HalfCheetah need MuJoCo, `rl-challenges`' `mujoco` extra, which
both setup scripts install; Hopper's and HalfCheetah's SAC and TD3 also need the PyTorch backend
(`./setup.sh --profile gpu`). By hand, see [MuJoCo tasks in docs/usage.md](docs/usage.md#mujoco-tasks).

### First run

Train PPO on CartPole (about 45 seconds on the project's Jetson, run alone) and watch the average reward
climb to 500:

```bash
python train.py --config configs/cartpole_ppo.yaml
```

It logs a line every 10 episodes, for example `Episode 670 | steps 197377/200000 | Avg Reward (last 10): 500.00 |
Avg Length (last 10): 500.00`, evaluates every 100 episodes and saves a checkpoint under
`checkpoints/cartpole/ppo/`. More: one command per committed config, recording, export, benchmarks and resuming are
in [docs/usage.md](docs/usage.md).

```bash
python benchmark.py --challenge cartpole --agents ppo dqn --episodes 150 --seeds 42       # compare agents
python record.py --config configs/cartpole_ppo.yaml --checkpoint checkpoints/cartpole/ppo/agent_episode_600.pt
pytest -q                                                                                 # the tests
```

## Using the libraries elsewhere

The code is five distributions, released on GitHub (not PyPI) from tags `<dist>-v<version>`
([docs/releasing.md](docs/releasing.md)):

| Distribution | What it is | Needs |
| :--- | :--- | :--- |
| `rl-core` | the framework: agents, trainer, challenge interface, export | Gymnasium, NumPy, PyYAML (Matplotlib as the extra `plot`) |
| `rl-navigation` | the robot's simulator, localization, mapping and SLAM | NumPy only (Gymnasium and `rl-core` as extras) |
| `rl-hardware` | the robot's parts: a GPIO interface with a fake chip, the HC-SR04 sonar's model, driver and calibration, a motor interface with a fake board, a differential drive and the Pi-Plates MOTORplate's backend over SPI, a speaker interface with a fake and an `aplay` backend (Linux), and a virtual robot to run them on and record to MP4 | `rl-navigation` (NumPy; MuJoCo and imageio-ffmpeg as the extra `virtual`, libgpiod as `gpio`) |
| `rl-ros` | the ROS 2 nodes' logic in plain Python, tested without ROS (message-shaped data and conversions, the navigator over SLAM with its watchdog, and the simulator as a robot), and the rclpy nodes over it in `rl_ros.nodes`: the navigator and the sim bridge, launched by the ament package `ros2/rl_ros_bringup` | `rl-navigation` (NumPy; rclpy from ROS 2's apt packages, never pip) |
| `rl-challenges` | CartPole to BipedalWalker and the inverted pendulums on `rl-core` | `rl-core` |

A robot installs `rl-navigation` alone ([docs/navigation.md](docs/navigation.md#installing-on-the-robot)); another
project, such as a game, trains agents on its own environment by depending on `rl-core` and declaring one entry point
([docs/external-challenges.md](docs/external-challenges.md)).

## Documentation

- [docs/learn/README.md](docs/learn/README.md): **start here to learn**: the learning track, its glossary and a table of
  every challenge and the algorithms that solve it. [Foundations](docs/learn/foundations.md); a page for each
  [challenge](docs/learn/challenges/cartpole.md) and each [algorithm](docs/learn/algorithms/policy-gradient.md); the
  [navigation track](docs/learn/navigation/sim-and-sensors.md); the [robot section](docs/learn/robot/virtual-robot.md)
- [docs/usage.md](docs/usage.md): install, train, record, export, benchmark, configure, develop
- [docs/navigation.md](docs/navigation.md): installing the navigation libraries on a robot, and the index of the
  navigation track
- [docs/external-challenges.md](docs/external-challenges.md): training on another project's environment (a game)
- [docs/json-weights.md](docs/json-weights.md): the JSON weights format, for a reader in another language
- [docs/external-robot-model.md](docs/external-robot-model.md): driving your own robot's MuJoCo model in the virtual
  robot (`--robot-xml`, `--check-model`)
- [docs/releasing.md](docs/releasing.md): the distributions' versions, releases and installing them
- [docs/results.md](docs/results.md): which agents solve which challenge, with the caveats
- [docs/agents.md](docs/agents.md): the agent classes, the replay buffer, the PyTorch backend and policy export
- [docs/roadmap.md](docs/roadmap.md): open work and the robotics ladder
- [docs/pytorch_jetson_timing.md](docs/pytorch_jetson_timing.md): what the Jetson's GPU buys
- [docs/ai-assistants.md](docs/ai-assistants.md): Claude Code setup, MCP servers and skills
- [ARCHITECTURE.md](ARCHITECTURE.md), [TESTING.md](TESTING.md), [CONTRIBUTING.md](CONTRIBUTING.md),
  [CHANGELOG.md](CHANGELOG.md); the folder layout is in [GEMINI.md](GEMINI.md#2-codebase-directory-layout)

## Development

The checks CI runs, from the virtual environment:

```bash
ruff check . && ruff format --check .   # lint and format
mypy                                    # types
pytest -q                               # tests (CI enforces 90% branch coverage)
python scripts/check_doc_links.py       # every Markdown link resolves
python scripts/check_doc_links.py --python-blocks   # the Python blocks in Markdown pass Ruff
python scripts/check_doc_sources.py     # teaching pages cite their numbers; docs images are listed
```

Read [CONTRIBUTING.md](CONTRIBUTING.md) first: it holds the coding standards and the branch-first, test-driven
workflow (§4). AI assistants also follow [CLAUDE.md](CLAUDE.md) or [GEMINI.md](GEMINI.md). The CI workflows are
synchronized from `.github/workflows` by `scripts/sync_workflow_docs.py`; the `Checks` job fails when the list is
stale:

<!-- WORKFLOWS:START -->

- **ci.yml** - CI
- **codeql.yml** - CodeQL Advanced
- **release.yml** - Release
- **weekly-maintenance.yml** - Weekly Maintenance

<!-- WORKFLOWS:END -->

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

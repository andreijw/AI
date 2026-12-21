# rl-challenges

The benchmark challenges of [andreijw/AI](https://github.com/andreijw/AI) on `rl-core`: CartPole-v1,
Pendulum-v1, Acrobot-v1, MountainCar-v0 and MountainCarContinuous-v0, LunarLander-v3 and its continuous version,
BipedalWalker-v3, InvertedPendulum-v5, InvertedDoublePendulum-v5, Hopper-v5, HalfCheetah-v5 and Reacher-v5, and Taxi-v4
(which needs Gymnasium 1.3 or later). Each registers through the `rl_core.challenges` entry-point group. The committed
configs live in the repository's `configs/`, so training runs from a checkout.

It requires `rl-core`, which is not on PyPI: install both release wheels in one command, so pip never looks for
`rl-core` on an index (the repository's `docs/releasing.md`):

```bash
R=https://github.com/andreijw/AI/releases/download
pip install $R/rl-core-v0.3.1/rl_core-0.3.1-py3-none-any.whl $R/rl-challenges-v0.3.1/rl_challenges-0.3.1-py3-none-any.whl
```

The benchmark plots its learning curves unless given `--no-plot`, and `train.py --plot` plots too: both need
`rl-core`'s `plot` extra (matplotlib), so name its wheel with the extra:

```bash
pip install "rl-core[plot] @ $R/rl-core-v0.3.1/rl_core-0.3.1-py3-none-any.whl" \
    $R/rl-challenges-v0.3.1/rl_challenges-0.3.1-py3-none-any.whl
```

Extras: `box2d` (LunarLander and BipedalWalker; build Box2D first as the repository's `./setup.sh` does) and
`mujoco` (both inverted pendulums, Hopper, HalfCheetah and Reacher: MuJoCo, and Gymnasium's own `mujoco` extra for what
its environments import) and `toy-text` (pygame-ce, for Taxi's frames and videos; Taxi trains without it).
Changes: [CHANGELOG.md](CHANGELOG.md).

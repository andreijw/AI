r"""The online planner rows play as they did before ``OnlineMap`` was built on ``OccupancyMap``.

``RECORDED`` holds what :func:`played` returned at develop ``07879b4``, before the change: the
online planner (``PlannerController("online", sensor=...)``, the default 1 m map range) on layouts
10000 to 10004 of ``NavigationGymEnv`` with each sensor preset's settings, for continuous and
discrete actions. Each tuple is the seed, success, collision, steps, path length and least
clearance (rounded to 1e-9 m) and the deepest margin-ladder level. Steps, outcomes and levels must
match exactly; lengths are compared with ``rtol=1e-9``, since another machine may round the last
bit differently.

To record them again, check out ``07879b4`` in a worktree with its own venv
(``scripts/worktree_venv.sh``), copy this file into its ``tests/``, and run from that worktree::

    python -c "from tests.test_online_map_parity import RECORDED, played; \
    print({k: played(*k) for k in RECORDED})"

Not covered: a map range other than the default, the sensor sweeps' noisy and dropout rows, an
episode that ends in ``no_path`` (every recorded layout is reached), and the step times. The unit
tests in ``tests/test_planning_navigator.py`` cover the map's rules; this test only pins that the
refactor changed no episode.
"""

import pytest

from rl_navigation.gym_env import NavigationGymEnv
from rl_navigation.planning_comparison import SENSOR_PRESETS, PlannerController, play

RECORDED = {
    ("hc_sr04", True): [
        (10000, True, False, 55, 2.096720547, 0.263518244, 0),
        (10001, True, False, 78, 3.688530665, 0.385006499, 0),
        (10002, True, False, 90, 4.12095283, 0.226782551, 1),
        (10003, True, False, 57, 2.646200025, 0.453653067, 0),
        (10004, True, False, 245, 10.320157659, 0.212651735, 2),
    ],
    ("hc_sr04", False): [
        (10000, True, False, 57, 2.074458604, 0.276263384, 0),
        (10001, True, False, 79, 3.724875062, 0.384180657, 0),
        (10002, True, False, 126, 4.873708979, 0.222043527, 1),
        (10003, True, False, 60, 2.674625187, 0.44433747, 0),
        (10004, True, False, 267, 10.547417958, 0.201657072, 2),
    ],
    ("lidar360", True): [
        (10000, True, False, 52, 2.025545509, 0.218953638, 0),
        (10001, True, False, 78, 3.688530665, 0.385006499, 0),
        (10002, True, False, 106, 4.620107537, 0.206043691, 1),
        (10003, True, False, 57, 2.646200025, 0.453653067, 0),
        (10004, True, False, 62, 3.099686476, 0.248697411, 0),
    ],
    ("lidar360", False): [
        (10000, True, False, 56, 2.074541896, 0.257036796, 0),
        (10001, True, False, 79, 3.724875062, 0.384180657, 0),
        (10002, True, False, 121, 4.74850075, 0.216605471, 1),
        (10003, True, False, 60, 2.674625187, 0.44433747, 0),
        (10004, True, False, 83, 3.174208729, 0.259566683, 0),
    ],
}


def played(sensor, continuous):
    """The online row of ``sensor`` on each recorded layout, as ``RECORDED`` holds it."""
    env = NavigationGymEnv(continuous=continuous, **SENSOR_PRESETS[sensor].env)
    try:
        rows = []
        for seed in range(10000, 10005):
            r = play(env, PlannerController("online", sensor=sensor), seed)
            rows.append(
                (
                    r.seed,
                    r.success,
                    r.collision,
                    r.steps,
                    round(r.path_length, 9),
                    round(r.min_clearance, 9),
                    r.ladder_level,
                )
            )
        return rows
    finally:
        env.close()


@pytest.mark.parametrize(
    "sensor, continuous",
    list(RECORDED),
    ids=[f"{s}-{'c' if c else 'd'}" for s, c in RECORDED],
)
def test_the_online_rows_play_the_episodes_recorded_before_the_map_refactor(sensor, continuous):
    for now, then in zip(played(sensor, continuous), RECORDED[(sensor, continuous)], strict=True):
        seed, success, collision, steps, length, clearance, level = then
        outcome = (now[1], now[2], now[3], now[6])
        assert now[0] == seed and outcome == (success, collision, steps, level), (
            f"layout {seed}: the online row played {outcome}, recorded "
            f"{(success, collision, steps, level)} at 07879b4"
        )
        assert now[4] == pytest.approx(length, rel=1e-9, abs=1e-9)
        assert now[5] == pytest.approx(clearance, rel=1e-9, abs=1e-9)

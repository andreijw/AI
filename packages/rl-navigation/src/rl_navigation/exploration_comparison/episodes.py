"""One exploration episode: a row's robot on a case, with the world stepped and scored by the
desk.

Per step: the world reads the lidar (with the case's dropout) at the true pose, the row's robot
turns the encoders' travel and the scan into a command (timed: this is the robot's code), the world
executes it, and the encoders read the executed command with ``WheelOdometry`` noise. The world's
noise (the lidar's and the wheels') comes from ``SeedSequence([seed, WORLD_STREAM])`` and the
encoders' from ``SeedSequence([seed, ENCODER_STREAM])``. The episode ends when the explorer stops
(``"complete"``, ``"timeout"`` after ``max_steps``, ``"lost"``) or a move collides. The desk
tracks the true path's length, the least clearance (in a squeeze and outside one), the estimate's
position error and the coverage at every step (for the times to 90, 95 and 99 %), and scores the
final map (:mod:`.metrics`): the robot's own map, in its own cells, on the region at
:data:`~rl_navigation.mapping.evaluation.SCORE_RESOLUTION`.
"""

import math
import time

import numpy as np

from rl_navigation.exploration_comparison.arenas import Case
from rl_navigation.exploration_comparison.metrics import coverage, coverage_region, map_scores
from rl_navigation.exploration_comparison.records import DT, ExplorationRecord
from rl_navigation.exploration_comparison.rows import ExplorerRow, make_runner
from rl_navigation.mapping.evaluation import SCORE_RESOLUTION
from rl_navigation.planning.explorer import EXPLORING, STARTING, ExplorerParams
from rl_navigation.sim.geometry import clearance
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import ROBOT_LIDAR_BEAMS, lidar
from rl_navigation.sim.streams import episode_rngs
from rl_navigation.sim.world import World

#: Coverage levels whose first times an episode records.
COVERAGE_LEVELS = (0.90, 0.95, 0.99)
_RUNNING = (STARTING, EXPLORING)


def run_episode(
    row: ExplorerRow,
    case: Case,
    seed: int,
    *,
    max_steps: int = ExplorerParams.max_steps,
) -> ExplorationRecord:
    """``row``'s robot on ``case`` with the streams of ``seed``; ``max_steps`` is the explorer's."""
    world_rng, encoder_rng = episode_rngs(seed)
    sensor = lidar(num_beams=ROBOT_LIDAR_BEAMS, dropout_prob=case.dropout_prob)
    world = World(case.arena, sensor, case.start, case.start[:2], dt=DT)
    odometry = WheelOdometry()
    runner = make_runner(row, world, sensor, odometry, ExplorerParams(max_steps=max_steps))
    region = coverage_region(case.arena, SCORE_RESOLUTION, row.robot_radius, case.start)
    times = [math.nan] * len(COVERAGE_LEVELS)
    step_ms: list[float] = []
    evaluation_ms: list[float] = []
    errors: list[float] = []
    distance, collided, driven = 0.0, False, 0
    least, squeezed_least, squeezed_steps = math.inf, math.nan, 0
    travel = np.zeros(2)
    while True:
        readings, ranges = world.read_sensors(world_rng)
        evaluations = runner.explorer.evaluations
        started = time.perf_counter()
        command = runner.step(travel, readings, ranges)
        elapsed = (time.perf_counter() - started) * 1e3
        step_ms.append(elapsed)
        if runner.explorer.evaluations > evaluations:
            evaluation_ms.append(elapsed)
        if runner.status not in _RUNNING:
            break
        before = world.pose
        errors.append(math.hypot(*(runner.estimate[:2] - before[:2])))
        motion = world.step(command.v, command.omega, world_rng)
        driven += 1
        if motion.collided:
            collided = True
            break
        after = world.pose
        distance += math.hypot(*(after[:2] - before[:2]))
        near = float(clearance(case.arena, after[None, :2])[0])
        if runner.squeezing:
            squeezed_steps += 1
            squeezed_least = min(near, squeezed_least)  # in this order: a NaN gives way
        else:
            least = min(least, near)
        travel = odometry.read(motion.v, motion.omega, DT, encoder_rng)
        covered = coverage(*runner.window(), region)
        for k, level in enumerate(COVERAGE_LEVELS):
            if math.isnan(times[k]) and covered >= level:
                times[k] = driven * DT
    explorer = runner.explorer
    scores = map_scores(*runner.window(), case.arena, region)
    return ExplorationRecord(
        seed=seed,
        case=case.name,
        status="collision" if collided else runner.status,
        steps=driven,
        distance=distance,
        collided=collided,
        least_clearance=least,
        coverage=scores["coverage"],
        coverage_times=(times[0], times[1], times[2]),
        occupied_precision=scores["occupied_precision"],
        free_precision=scores["free_precision"],
        surface_recall=scores["surface_recall"],
        cell_accuracy=scores["cell_accuracy"],
        switches=explorer.switches,
        blacklisted=explorer.blacklisted,
        evaluations=explorer.evaluations,
        step_ms=tuple(round(t, 3) for t in step_ms),
        evaluation_step_ms=tuple(round(t, 3) for t in evaluation_ms),
        position_rmse=float(np.sqrt(np.mean(np.square(errors)))) if errors else math.nan,
        lost=runner.lost,
        squeezed_steps=squeezed_steps,
        squeezed_clearance=squeezed_least,
        never_seen=scores["never_seen"],
        seen_not_free=scores["seen_not_free"],
    )

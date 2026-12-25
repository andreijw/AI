"""Explore seeded layouts with the virtual robot on its own lidar and wheel encoders, and judge the
runs against the gates registered for it.

Each layout (``exploration_comparison.layout_case``) is explored as ``python -m rl_hardware.virtual
--explore --headless`` explores it: the robot runtime's exploring step on the packaged robot's
hardware (``SimHardware``), told the layout's start pose and size, the drive's default settings, the
robot's noise seeded with the layout's seed, and a sonar read every tick. An episode ends when the exploration does,
or at the first touch of the room (checked every 10 ms of the robot's clock), as ``collision``. It is
scored as ``compare_explorer.py`` scores its rows (``exploration_comparison.ExplorationRecord``): the
coverage of SLAM's map, and the position error of SLAM's estimate against the true pose at each step.

The gates, registered before the judged run on layouts 90000 to 90099: no contact in any layout; at
least 97 of 100 complete; coverage of at least 0.99 in at least 95; the 95th percentile of the
layouts' pose RMSE at most 60 mm. On another number of layouts the counts are the same shares.

A run split into jobs (``--records`` each, on consecutive seeds) is reported together with
``--from-records``, which joins their layouts and refuses records of different or unknown code, a
layout twice, or a gap between the jobs. The report says whether it is the registered run (layouts
90000 to 90099, all of them). Nothing is written but ``--records`` and ``--report``, and an existing
records file is never overwritten.
"""

import argparse
import dataclasses
import math
import os
import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

import run_provenance
from rl_hardware.runtime import ScanReader, run_virtual
from rl_hardware.runtime.explore import ExploreStep, explore_steering
from rl_hardware.runtime.navigation import speed_limits
from rl_hardware.virtual import DEFAULT_PARAMS, VirtualRobot
from rl_hardware.virtual.explore import exploring_params, finished
from rl_hardware.virtual.hardware import SimHardware
from rl_navigation.autonomy import SlamExplorer
from rl_navigation.exploration_comparison import (
    ExplorationRecord,
    Row,
    coverage,
    coverage_region,
    layout_case,
    load_records,
    map_scores,
    render_report,
    save_records,
)
from rl_navigation.exploration_comparison.episodes import COVERAGE_LEVELS
from rl_navigation.exploration_comparison.records import DT
from rl_navigation.planning import Command, ExplorerParams
from rl_navigation.planning.explorer import EXPLORING, STARTING
from rl_navigation.sim.geometry import clearance
from rl_navigation.slam.scan_matching import ScanMatchSettings

ROOT = os.path.dirname(os.path.abspath(__file__))
ROW = "E-virtual"
TITLE = "The virtual robot explores on its own lidar: SLAM and the frontier explorer in MuJoCo"
CONTACT_CHECK_NS = 10_000_000
#: The registered gates, as shares of the layouts played (of 100: 97 and 95).
COMPLETE_SHARE = 0.97
COVERED_SHARE = 0.95
COVERAGE = 0.99
RMSE_P95 = 0.060  # metres
REGISTERED = range(90000, 90100)  # the judged run's layouts
_RUNNING = (STARTING, EXPLORING)


class ScanPoses:
    """The bundle's lidar, keeping the robot's true pose at each scan: the runner reads a sonar between
    the scan and the step, and the robot drives on meanwhile, so a step is scored against the pose its
    scan was taken at (:meth:`true_pose`), not where the robot is by then. It stands in for the robot
    in :class:`ScoredSteering`: :meth:`true_pose` and :attr:`arena`."""

    def __init__(self, lidar: ScanReader, robot: VirtualRobot) -> None:
        self._lidar = lidar
        self._robot = robot
        self.arena = robot.arena
        self._pose: np.ndarray | None = None

    def read(self) -> np.ndarray | None:
        self._pose = self._robot.true_pose()
        return self._lidar.read()

    def true_pose(self) -> np.ndarray:
        """The pose at the last scan; the robot's pose now before the first."""
        return self._robot.true_pose() if self._pose is None else self._pose


class ScoredSteering:
    """The steering, scored at each step against the robot's true pose, as ``run_episode`` scores
    the 2D rows: at a step that drives, the pose error of the estimate the step made against the true
    pose the scan was taken at; at every step after the first, the travel and clearance of the period
    the robot just drove. An episode ended by a touch leaves out the part of a period before it."""

    def __init__(
        self, slam: SlamExplorer, robot: VirtualRobot | ScanPoses, region: np.ndarray
    ) -> None:
        self.slam = slam
        self._robot = robot
        self._region = region
        self.step_ms: list[float] = []
        self.evaluation_ms: list[float] = []
        self.errors: list[float] = []
        self.times = [math.nan] * len(COVERAGE_LEVELS)
        self.driven = 0
        self.distance = 0.0
        self.least = math.inf
        self.squeezed_least = math.nan
        self.squeezed_steps = 0
        self._last_xy = robot.true_pose()[:2]
        self._squeezing = False

    @property
    def status(self) -> str:
        return self.slam.status

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        explorer = self.slam.explorer
        evaluations = explorer.evaluations
        started = time.perf_counter()
        command = self.slam.step(wheel_travel, readings)
        elapsed = (time.perf_counter() - started) * 1e3
        self.step_ms.append(elapsed)
        if explorer.evaluations > evaluations:
            self.evaluation_ms.append(elapsed)
        pose = self._robot.true_pose()
        if self.driven:  # the period driven since the last step
            self.distance += math.hypot(*(pose[:2] - self._last_xy))
            near = float(clearance(self._robot.arena, pose[None, :2])[0])
            if self._squeezing:
                self.squeezed_least = min(near, self.squeezed_least)  # in this order: NaN gives way
            else:
                self.least = min(self.least, near)
        self._last_xy = pose[:2]
        if self.slam.status not in _RUNNING:
            return command
        self.errors.append(math.hypot(*(self.slam.loop.pose[:2] - pose[:2])))
        self._squeezing = self.slam.loop.navigator.squeezing
        self.squeezed_steps += self._squeezing
        self.driven += 1
        covered = coverage(*self.slam.loop.world_map.window_state(), self._region)
        for k, level in enumerate(COVERAGE_LEVELS):
            if math.isnan(self.times[k]) and covered >= level:
                self.times[k] = self.driven * DT
        return command


def run_layout(seed: int, *, max_steps: int = ExplorerParams.max_steps) -> ExplorationRecord:
    """Explore layout ``seed`` with the virtual robot, its noise seeded with ``seed``."""
    case = layout_case(seed)
    with SimHardware.build(case.arena, np.array(case.start), DEFAULT_PARAMS, seed=seed) as sim:
        robot = sim.robot
        region = coverage_region(
            case.arena, ScanMatchSettings().resolution, robot.geometry.footprint_radius, case.start
        )
        params = exploring_params(sim, case.start, case.arena)
        params = dataclasses.replace(params, max_steps=max_steps)
        slam = explore_steering(sim.lidar.sensor, sim.encoders.odometry, params)
        lidar = ScanPoses(sim.lidar, robot)
        scored = ScoredSteering(slam, lidar, region)
        step = ExploreStep(scored, params)
        touches: list[tuple[str, str]] = []

        def check() -> None:
            if not touches:
                touches.extend(robot.room_contacts())

        robot.every(CONTACT_CHECK_NS, check)
        run_virtual(
            step,
            dataclasses.replace(sim.bundle, lidar=lidar),
            robot,
            until=lambda: bool(touches) or finished(step, robot.drive),
        )
    slam = scored.slam
    scores = map_scores(*slam.loop.world_map.window_state(), case.arena, region)
    errors = scored.errors
    return ExplorationRecord(
        seed=seed,
        case=case.name,
        status="collision" if touches else slam.status,
        steps=scored.driven,
        distance=scored.distance,
        collided=bool(touches),
        least_clearance=scored.least,
        coverage=scores["coverage"],
        coverage_times=(scored.times[0], scored.times[1], scored.times[2]),
        occupied_precision=scores["occupied_precision"],
        free_precision=scores["free_precision"],
        surface_recall=scores["surface_recall"],
        cell_accuracy=scores["cell_accuracy"],
        switches=slam.explorer.switches,
        blacklisted=slam.explorer.blacklisted,
        evaluations=slam.explorer.evaluations,
        step_ms=tuple(round(t, 3) for t in scored.step_ms),
        evaluation_step_ms=tuple(round(t, 3) for t in scored.evaluation_ms),
        position_rmse=float(np.sqrt(np.mean(np.square(errors)))) if errors else math.nan,
        lost=slam.loop.halted,
        squeezed_steps=scored.squeezed_steps,
        squeezed_clearance=scored.squeezed_least,
        never_seen=scores["never_seen"],
        seen_not_free=scores["seen_not_free"],
    )


# --- The gates -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gate:
    """One registered gate: its name, the bound (of 100 layouts), what the run measured, the verdict."""

    name: str
    bound: str
    value: str
    passed: bool


def judge(episodes: list[ExplorationRecord]) -> list[Gate]:
    """The registered gates on ``episodes`` (a NaN coverage or pose RMSE fails)."""
    n = len(episodes)
    touched = sum(e.collided for e in episodes)
    complete = sum(e.complete for e in episodes)
    covered = sum(e.coverage >= COVERAGE for e in episodes)
    p95 = float(np.percentile([e.position_rmse for e in episodes], 95))
    return [
        Gate("no contact", "0 of 100", f"{touched} of {n} touched the room", touched == 0),
        Gate(
            "complete", "at least 97 of 100", f"{complete} of {n}", complete >= COMPLETE_SHARE * n
        ),
        Gate(
            "coverage",
            f"at least {COVERAGE:g} in at least 95 of 100",
            f"{covered} of {n}",
            covered >= COVERED_SHARE * n,
        ),
        Gate(
            "pose RMSE p95",
            f"at most {RMSE_P95 * 1e3:g} mm",
            f"{p95 * 1e3:.1f} mm",
            p95 <= RMSE_P95,
        ),
    ]


def render_gates(gates: list[Gate], seeds: list[int]) -> str:
    """The gates on the layouts ``seeds`` as a Markdown section, saying whether it is the registered
    run."""
    if sorted(seeds) == list(REGISTERED):
        played = "This is the registered run: layouts 90000 to 90099, all of them."
    else:
        played = (
            f"**Not the registered run** ({len(seeds)} layouts, {min(seeds, default='-')} to "
            f"{max(seeds, default='-')}): the bounds are applied as shares of the layouts played."
        )
    lines = [
        "## Gates",
        "",
        f"Registered before the judged run on layouts 90000 to 90099. {played}",
        "",
        "| Gate | Bound | Measured | Verdict |",
        "| :--- | :--- | :--- | :--- |",
    ]
    lines += [
        f"| {g.name} | {g.bound} | {g.value} | {'pass' if g.passed else 'FAIL'} |" for g in gates
    ]
    return "\n".join(lines) + "\n"


# --- The command line ----------------------------------------------------------------------------


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--first-seed", type=int, help="The first layout's seed")
    parser.add_argument("--episodes", type=int, help="Layouts to play, from --first-seed on")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=ExplorerParams.max_steps,
        help=f"The explorer's step limit (default {ExplorerParams.max_steps})",
    )
    parser.add_argument("--records", help="JSON file to write the episodes to, after each layout")
    parser.add_argument("--report", help="Markdown file to write the report to (default: print)")
    parser.add_argument(
        "--from-records",
        nargs="+",
        metavar="RECORDS",
        help="Report these records files of one run together, playing nothing",
    )
    args = parser.parse_args()
    if args.from_records:
        if args.first_seed is not None or args.episodes is not None:
            parser.error("--from-records plays nothing: give it only --report")
        return parser, args
    if args.first_seed is None or args.episodes is None:
        parser.error("--first-seed and --episodes are required unless --from-records is given")
    if args.episodes <= 0 or args.max_steps <= 0:
        parser.error("--episodes and --max-steps must be positive integers.")
    if args.records and os.path.exists(args.records):
        parser.error(f"{args.records} exists: give another path")
    return parser, args


def _settings() -> str:
    params = DEFAULT_PARAMS
    v_max, omega_max = speed_limits(params)
    return (
        f"the packaged robot; drive max_wheel_speed {params.max_wheel_speed:g} m/s, max_accel "
        f"{params.max_accel:g} m/s^2, watchdog {params.watchdog_ns / 1e6:g} ms; steering v_max "
        f"{v_max:.3f} m/s, omega_max {omega_max:.3f} rad/s, every {DT:g} s; contact checked every "
        f"{CONTACT_CHECK_NS / 1e6:g} ms"
    )


def _play(args):
    """Play every layout, saving after each; the rows and header."""
    job = os.path.basename(args.records) if args.records else "this run"
    last = args.first_seed + args.episodes - 1
    header = [
        ("Seeds", f"{args.first_seed} to {last} ({args.episodes} layouts)"),
        ("Commit", run_provenance.commit(ROOT)),
        ("Working tree", run_provenance.working_tree(ROOT)),
        (f"Load average at start ({job})", run_provenance.load_average()),
        ("Rows", ROW),
        ("Max steps", str(args.max_steps)),
        ("Settings", _settings()),
    ]
    episodes = []
    for seed in range(args.first_seed, last + 1):
        episode = run_layout(seed, max_steps=args.max_steps)
        episodes.append(episode)
        print(
            f"layout {seed}: {episode.status} at {episode.time:.1f} s, coverage "
            f"{episode.coverage:.3f}, pose RMSE {episode.position_rmse * 1e3:.1f} mm",
            flush=True,
        )
        if args.records:
            save_records(args.records, [Row(ROW, tuple(episodes))], header)
    header.append((f"Load average at end ({job})", run_provenance.load_average()))
    rows = [Row(ROW, tuple(episodes))]
    if args.records:
        save_records(args.records, rows, header)
        print(f"Records saved to '{args.records}'")
    return rows, header


def merge_jobs(paths: list[str]) -> tuple[list[Row], list[tuple[str, str]]]:
    """The one row of these jobs' records, its layouts in seed order, and their header lines, each
    once, with one Seeds line for all the layouts.

    Raises:
        ValueError: A file holding another row or no layout, a layout twice, or a gap between the
            layouts.
    """
    episodes: list[ExplorationRecord] = []
    header: list[tuple[str, str]] = []
    for path in paths:
        rows, lines = load_records(path)
        if [row.name for row in rows] != [ROW]:
            raise ValueError(f"{path}: not {ROW} records: {[row.name for row in rows]}")
        episodes += rows[0].episodes
        header += [line for line in lines if line not in header]
    seeds = sorted(e.seed for e in episodes)
    if not seeds:
        raise ValueError("the records hold no layouts")
    twice = sorted({seed for seed in seeds if seeds.count(seed) > 1})
    if twice:
        raise ValueError(f"a layout is in the records twice: {twice[0]}")
    if seeds != list(range(seeds[0], seeds[-1] + 1)):
        missing = sorted(set(range(seeds[0], seeds[-1] + 1)) - set(seeds))
        raise ValueError(f"the records skip layouts: {missing[0]} first")
    jobs = f", {len(paths)} jobs" if len(paths) > 1 else ""
    seeds_line = ("Seeds", f"{seeds[0]} to {seeds[-1]} ({len(seeds)} layouts{jobs})")
    header = [seeds_line] + [line for line in header if line[0] != "Seeds"]
    return [Row(ROW, tuple(sorted(episodes, key=lambda e: e.seed)))], header


def _merged(parser, paths):
    """The row and header of one run's records files, refusing files of different or unknown
    code."""
    try:
        rows, header = merge_jobs(paths)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    refusal = run_provenance.mixed(header, len(paths))
    if refusal:
        parser.error(refusal)
    limits = [value for name, value in header if name == "Max steps"]
    if len(limits) > 1:
        parser.error(f"the records were played with different 'Max steps': {limits}")
    return rows, header


def main():
    """Play the layouts, or report records already played, and write the judged report."""
    parser, args = _parse_args()
    rows, header = _merged(parser, args.from_records) if args.from_records else _play(args)
    episodes = [episode for row in rows for episode in row.episodes]
    gates = render_gates(judge(episodes), [e.seed for e in episodes])
    report = render_report(rows, title=TITLE, header=header) + "\n" + gates
    if args.report:  # before the print, which a cp1252 pipe on Windows can refuse
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(report)
    print(report)
    if args.report:
        print(f"Report saved to '{args.report}'")


if __name__ == "__main__":
    main()

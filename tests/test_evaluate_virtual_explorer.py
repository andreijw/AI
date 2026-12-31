"""evaluate_virtual_explorer.py: the virtual robot explores seeded layouts on its own lidar and
encoders, and the runs are judged against the gates registered for it.

Every run here plays tuning layouts (10000 to 10047) for a few steps; 90000 to 90099 are the judged
layouts and are played once, by the judged run only.
"""

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from rl_hardware.virtual import VirtualRobot
from rl_navigation.exploration_comparison import ExplorationRecord, Row, load_records, save_records
from rl_navigation.planning import Command
from rl_navigation.sim.geometry import Arena
from tests.helpers import files_under, needs_mujoco, run_main, slam_grid_at

TUNING = 10007  # the tuning layout tests/test_virtual_explore.py explores to the end
QUICK = ["--first-seed", str(TUNING), "--episodes", "1", "--max-steps", "5"]


def evaluate():
    import evaluate_virtual_explorer

    return evaluate_virtual_explorer


def record(**overrides):
    """An episode that passes every gate."""
    values = {
        "seed": 0,
        "case": "layout 0",
        "status": "complete",
        "steps": 300,
        "distance": 20.0,
        "collided": False,
        "least_clearance": 0.2,
        "coverage": 0.995,
        "coverage_times": (10.0, 15.0, 25.0),
        "occupied_precision": 1.0,
        "free_precision": 1.0,
        "surface_recall": 1.0,
        "cell_accuracy": 1.0,
        "switches": 0,
        "blacklisted": 0,
        "evaluations": 10,
        "step_ms": (1.0,),
        "evaluation_step_ms": (),
        "position_rmse": 0.02,
        "lost": False,
    }
    values.update(overrides)
    return ExplorationRecord(**values)


def records(n=100, **changes):
    """``n`` passing episodes, with ``changes[i]`` (a dict of fields) applied to episode i."""
    episodes = [record(seed=i, case=f"layout {i}") for i in range(n)]
    for i, fields in changes.items():
        episodes[int(i)] = dataclasses.replace(episodes[int(i)], **fields)
    return episodes


def verdicts(episodes):
    return {gate.name: gate.passed for gate in evaluate().judge(episodes)}


# --- The gates ---------------------------------------------------------------------------------

GATE_NAMES = ["no contact", "complete", "coverage", "pose RMSE p95"]


def test_a_run_that_meets_every_gate_passes_them_all():
    assert verdicts(records()) == dict.fromkeys(GATE_NAMES, True)


def failing(n, **fields):
    """Changes making episodes 0 to n - 1 differ by ``fields``."""
    return {str(i): fields for i in range(n)}


@pytest.mark.parametrize(
    ("changes", "gate", "passes"),
    [
        (failing(1, collided=True, status="collision"), "no contact", False),
        (failing(3, status="timeout"), "complete", True),  # 97 of 100
        (failing(4, status="timeout"), "complete", False),
        (failing(2, status="lost"), "complete", True),
        (failing(4, status="lost"), "complete", False),
        (failing(5, coverage=0.989), "coverage", True),  # 95 of 100
        (failing(6, coverage=0.989), "coverage", False),
        (failing(95, coverage=0.99), "coverage", True),  # at least 0.99
        (failing(6, coverage=math.nan), "coverage", False),
        (failing(100, position_rmse=0.060), "pose RMSE p95", True),  # at most 60 mm
        (failing(5, position_rmse=0.5), "pose RMSE p95", True),  # p95 between the 95th and 96th
        (failing(6, position_rmse=0.5), "pose RMSE p95", False),
        (failing(1, position_rmse=math.nan), "pose RMSE p95", False),
    ],
)
def test_each_gate_holds_at_its_registered_bound_and_fails_past_it(changes, gate, passes):
    result = verdicts(records(**changes))
    assert result[gate] is passes, f"{gate} should {'pass' if passes else 'fail'}: {result}"
    others = {name: ok for name, ok in result.items() if name != gate}
    assert all(others.values()), f"only {gate} should change: {result}"


def test_the_gates_say_what_they_measured():
    gates = evaluate().judge(records(**failing(4, status="timeout")))
    shown = {gate.name: gate.value for gate in gates}
    assert shown["complete"] == "96 of 100", shown
    assert shown["no contact"] == "0 of 100 touched the room", shown
    report = evaluate().render_gates(gates, list(range(90000, 90100)))
    assert "| complete | at least 97 of 100 | 96 of 100 | FAIL |" in report, report
    assert "This is the registered run" in report and "Not the registered run" not in report


@pytest.mark.parametrize(
    "seeds",
    [list(range(90000, 90099)), list(range(90001, 90101)), list(range(10000, 10100))],
)
def test_a_report_on_other_layouts_says_it_is_not_the_registered_run(seeds):
    report = evaluate().render_gates(evaluate().judge(records(len(seeds))), seeds)
    assert "**Not the registered run**" in report, report
    assert "This is the registered run" not in report


# --- Scoring a step ----------------------------------------------------------------------------


class FakeSlam:
    """A steering whose estimate is ``estimates[k]`` after step k and that runs ``running`` steps."""

    def __init__(self, estimates, running):
        self.estimates, self.running, self.k = estimates, running, -1
        self.explorer = SimpleNamespace(evaluations=0)
        self.loop = SimpleNamespace(
            pose=None,
            navigator=SimpleNamespace(squeezing=False),
            world_map=SimpleNamespace(grid_window_state=self.window),  # the map, not the view
        )

    def window(self):  # every free cell of the region seen from step 2 on
        seen = self.k >= 2
        return np.full((2, 2), -1.0), np.full((2, 2), seen)

    @property
    def status(self):
        return "exploring" if self.k < self.running else "complete"

    def step(self, travel, scan):
        self.k += 1
        self.loop.pose = np.array(self.estimates[self.k], dtype=float)
        return Command(0.1, 0.0)


class FakeRobot:
    """A robot at ``poses[k]`` when step k is taken, in a 5 x 5 m room."""

    def __init__(self, poses):
        self.poses, self.calls = poses, 0
        self.arena = Arena(5.0, 5.0)

    def true_pose(self):
        pose = np.array(self.poses[min(self.calls, len(self.poses) - 1)], dtype=float)
        return pose


def test_each_step_is_scored_against_the_pose_its_scan_was_taken_at():
    # steps 0 to 2 drive, step 3 ends it; the robot moves 0.1, 0.2, then 0.3 m along x
    poses = [(1.0, 1.0, 0.0), (1.1, 1.0, 0.0), (1.3, 1.0, 0.0), (1.6, 1.0, 0.0)]
    estimates = [(1.0, 1.03, 0.0), (1.1, 1.0, 0.0), (1.34, 1.0, 0.0), (9.0, 9.0, 0.0)]
    robot = FakeRobot(poses)
    scored = evaluate().ScoredSteering(FakeSlam(estimates, running=3), robot, np.ones((2, 2), bool))
    for k in range(4):
        robot.calls = k
        scored.step(np.zeros(2), np.zeros(360))
    np.testing.assert_allclose(scored.errors, [0.03, 0.0, 0.04], atol=1e-12)
    assert scored.driven == 3, "the step that ends it drives nothing"
    assert scored.distance == pytest.approx(0.6), "every period driven counts, the last one too"
    assert scored.least == pytest.approx(1.0), "the clearance of the poses driven to (y = 1)"
    assert scored.times == pytest.approx([0.3, 0.3, 0.3]), "covered at the third driven step"
    assert len(scored.step_ms) == 4


def test_a_step_is_scored_against_the_pose_at_its_scan_not_where_the_robot_is_by_the_step():
    # The runner reads a sonar between the scan and the step, and the robot drives on meanwhile.
    robot = FakeRobot([(1.0, 1.0, 0.0), (1.02, 1.0, 0.0)])
    lidar = evaluate().ScanPoses(SimpleNamespace(read=lambda: np.zeros(360)), robot)
    scored = evaluate().ScoredSteering(
        FakeSlam([(1.0, 1.0, 0.0)], running=1), lidar, np.ones((2, 2), bool)
    )
    robot.calls = 0
    scan = lidar.read()  # at (1.0, 1.0)
    robot.calls = 1  # 2 cm on by the step
    scored.step(np.zeros(2), scan)
    assert scored.errors == [0.0], "SLAM's estimate is of the pose the scan was taken at"
    assert lidar.arena is robot.arena, "the clearance is measured in the robot's room"


# --- One layout --------------------------------------------------------------------------------


@needs_mujoco
def test_a_layout_is_explored_and_scored_on_slams_map_and_pose():
    episode = evaluate().run_layout(TUNING, max_steps=40)
    assert episode.status == "timeout", f"40 steps should not finish a room: {episode.status}"
    assert episode.steps == 40, f"every step the robot drove counts: {episode.steps}"
    assert not episode.collided
    assert 0.0 < episode.position_rmse < 0.05, f"SLAM's pose error: {episode.position_rmse}"
    assert 0.2 < episode.coverage < 0.99, f"4 s sees part of the room: {episode.coverage}"
    assert 0.3 < episode.distance < 2.0, f"4 s at up to 0.39 m/s: {episode.distance} m"
    assert 0.13 < episode.least_clearance < 5.0, f"clearance {episode.least_clearance}"
    assert len(episode.step_ms) == 41, "the step that ends it is timed too"
    assert episode.never_seen + episode.seen_not_free == pytest.approx(1.0 - episode.coverage), (
        "what SLAM's map leaves uncovered is split into cells never seen and cells seen not free"
    )
    assert episode.never_seen > 0.0, "4 s leaves part of the room unseen"


@needs_mujoco
def test_a_layout_on_a_finer_slam_grid_is_scored_on_the_5cm_region(monkeypatch):
    from rl_navigation.mapping.evaluation import SCORE_RESOLUTION
    from rl_navigation.planning import OccupancyMap

    slam_grid_at(monkeypatch, 0.025, 1)
    module, regions, reads = evaluate(), [], []
    region_of = module.coverage_region
    grid_window_state = OccupancyMap.grid_window_state

    def spied(arena, resolution, robot_radius, start):
        regions.append(resolution)
        return region_of(arena, resolution, robot_radius, start)

    def spied_window(self):
        reads.append(self.occupancy.resolution)
        return grid_window_state(self)

    monkeypatch.setattr(module, "coverage_region", spied)
    monkeypatch.setattr(OccupancyMap, "grid_window_state", spied_window)
    # the planner's reads do not pass the spy: only a direct read of the grid counts
    monkeypatch.setattr(OccupancyMap, "window_state", grid_window_state)
    episode = module.run_layout(TUNING, max_steps=3)
    assert regions == [SCORE_RESOLUTION]
    assert reads == [0.025] * (episode.steps + 1), "each driven step's coverage and the scores"
    assert 0.0 < episode.coverage < 1.0
    assert episode.never_seen + episode.seen_not_free == pytest.approx(1.0 - episode.coverage)


@needs_mujoco
def test_a_layout_reads_its_scans_through_scan_poses(monkeypatch):
    module = evaluate()
    reads = []
    read = module.ScanPoses.read

    def counted(self):
        reads.append(1)
        return read(self)

    monkeypatch.setattr(module.ScanPoses, "read", counted)
    episode = module.run_layout(TUNING, max_steps=5)
    assert len(reads) >= episode.steps + 1, "every scan a step gets keeps the pose it was taken at"


@needs_mujoco
def test_a_layouts_steps_are_scored_against_the_poses_scan_poses_kept(monkeypatch):
    far = np.array([100.0, 100.0, 0.0])  # a pose no estimate is near: the error must show it
    monkeypatch.setattr(evaluate().ScanPoses, "true_pose", lambda self: far)
    episode = evaluate().run_layout(TUNING, max_steps=5)
    assert episode.position_rmse > 100.0, f"scored against another pose: {episode.position_rmse}"


@needs_mujoco
def test_a_layout_ends_at_the_first_touch_of_the_room(monkeypatch):
    calls = []

    def touching(self):
        calls.append(self.clock.now_ns())
        return [("chassis", "wall_0")] if len(calls) > 100 else []  # after 1 s of checks

    monkeypatch.setattr(VirtualRobot, "room_contacts", touching)
    episode = evaluate().run_layout(TUNING, max_steps=200)
    assert episode.status == "collision" and episode.collided, episode.status
    assert 8 <= episode.steps <= 11, f"it should stop within a step of the touch: {episode.steps}"


# --- The command line ----------------------------------------------------------------------------


@needs_mujoco
def test_it_writes_the_records_and_a_judged_report_where_told(tmp_path, monkeypatch):
    records_path, report = tmp_path / "out" / "records.json", tmp_path / "out" / "report.md"
    run_main([*QUICK, "--records", str(records_path)], monkeypatch, "evaluate_virtual_explorer")
    rows, header = load_records(records_path)
    assert [r.name for r in rows] == ["E-virtual"]
    assert [e.status for e in rows[0].episodes] == ["timeout"]
    names = dict(header)
    assert names["Seeds"] == f"{TUNING} to {TUNING} (1 layouts)" and "Commit" in names
    assert names["Max steps"] == "5" and "max_accel 1" in names["Settings"]
    run_main(
        ["--from-records", str(records_path), "--report", str(report)],
        monkeypatch,
        "evaluate_virtual_explorer",
    )
    assert files_under(tmp_path) == ["out/records.json", "out/report.md"]
    text = report.read_text(encoding="utf-8")
    assert (
        "| E-virtual | 1 |" in text and "| complete | at least 97 of 100 | 0 of 1 | FAIL |" in text
    )
    assert "| Uncovered never seen / seen not free mean |" in text, "the report shows the split"


def _job(path, seeds, commit="abc"):
    header = [
        ("Seeds", f"{seeds[0]} to {seeds[-1]}"),
        ("Commit", commit),
        ("Working tree", "clean"),
    ]
    episodes = tuple(record(seed=s, case=f"layout {s}") for s in seeds)
    save_records(path, [Row("E-virtual", episodes)], header + [("Max steps", "3000")])
    return path


def test_jobs_on_consecutive_layouts_are_reported_as_one_run(tmp_path, monkeypatch, capsys):
    first = _job(tmp_path / "a.json", range(90050, 90100))
    second = _job(tmp_path / "b.json", range(90000, 90050))
    report = tmp_path / "report.md"
    run_main(
        ["--from-records", str(first), str(second), "--report", str(report)],
        monkeypatch,
        "evaluate_virtual_explorer",
    )
    text = report.read_text(encoding="utf-8")
    assert "| E-virtual | 100 |" in text and "This is the registered run" in text, text
    rows, header = evaluate().merge_jobs([first, second])
    assert rows[0].seeds == list(range(90000, 90100)), "the layouts in seed order"
    seeds = [value for name, value in header if name == "Seeds"]
    assert seeds == ["90000 to 90099 (100 layouts, 2 jobs)"], "one Seeds line for the whole run"
    assert header[0][0] == "Seeds", "the Seeds line stays first"
    assert "- Seeds: 90000 to 90099 (100 layouts, 2 jobs)" in text, text
    assert "Rows: ." not in text and "E-oracle" not in text, "no word on rows the run has not got"


@pytest.mark.parametrize(
    ("second", "complaint"),
    [
        (range(90049, 90100), "a layout is in the records twice: 90049"),
        (range(90051, 90100), "the records skip layouts: 90050 first"),
    ],
)
def test_jobs_with_a_layout_twice_or_a_gap_are_refused(
    tmp_path, monkeypatch, capsys, second, complaint
):
    paths = [_job(tmp_path / "a.json", range(90000, 90050)), _job(tmp_path / "b.json", second)]
    with pytest.raises(SystemExit):
        run_main(["--from-records", *map(str, paths)], monkeypatch, "evaluate_virtual_explorer")
    assert complaint in capsys.readouterr().err


def test_records_without_a_layout_are_refused(tmp_path, monkeypatch, capsys):
    path = tmp_path / "a.json"
    save_records(path, [Row("E-virtual", ())], [("Commit", "abc"), ("Working tree", "clean")])
    with pytest.raises(SystemExit):
        run_main(["--from-records", str(path)], monkeypatch, "evaluate_virtual_explorer")
    assert "the records hold no layouts" in capsys.readouterr().err


def test_jobs_of_different_code_are_refused(tmp_path, monkeypatch, capsys):
    paths = [
        _job(tmp_path / "a.json", range(90000, 90050)),
        _job(tmp_path / "b.json", range(90050, 90100), commit="def"),
    ]
    with pytest.raises(SystemExit):
        run_main(["--from-records", *map(str, paths)], monkeypatch, "evaluate_virtual_explorer")
    assert "different or unknown 'Commit'" in capsys.readouterr().err


def test_it_refuses_to_overwrite_records(tmp_path, monkeypatch, capsys):
    existing = tmp_path / "records.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_main([*QUICK, "--records", str(existing)], monkeypatch, "evaluate_virtual_explorer")
    assert "exists" in capsys.readouterr().err
    assert existing.read_text(encoding="utf-8") == "{}"

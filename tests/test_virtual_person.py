"""The virtual robot's simulated person (rl_hardware.virtual.person) and camera
(rl_hardware.virtual.sensors.VirtualPersonSensor), and following it (``--follow``): the person
walks a route as a pure function of the clock, is seen through a camera with a field of view, a
range, occlusion, latency, noise and dropouts drawn from a stream of its own, stands in MuJoCo as
a body nothing touches, and the follow keeps the robot behind it."""

import io
import math
import re
from contextlib import redirect_stdout

import numpy as np
import pytest

from rl_hardware.runtime import Outputs, RunParams, run_virtual
from rl_hardware.runtime.executive import Executive, TaskEnd
from rl_hardware.runtime.follow import (
    TARGET_LOST,
    FollowingStep,
    FollowParams,
    FollowTask,
    IdleBody,
)
from rl_hardware.virtual import cli
from rl_hardware.virtual.person import (
    DEFAULT_SPEED,
    WALK_DELAY_NS,
    PersonWatch,
    StartsTheWalk,
    WalkingPerson,
    band,
    person_stream,
    route_problem,
)
from rl_hardware.virtual.sensors import CameraSettings
from rl_navigation.sim.geometry import Arena
from tests.helpers import needs_mujoco
from tests.virtual_helpers import MS, drive_for, hardware, params

S = 1_000_000_000
# Big enough for a person to walk a leg and turn with a metre to spare (the packaged ROOM is 3 x 3).
FIELD = Arena(6.0, 6.0)
WALL = Arena(6.0, 6.0, boxes=np.array([[2.5, 2.0, 3.0, 4.0]]))  # a box between x = 2.5 and 3
FOLLOW = FollowParams()


def standing(x, y):
    return WalkingPerson([(x, y)])


# --- The person ----------------------------------------------------------------------------------


def test_the_person_stands_then_walks_the_route_at_its_speed_then_stands():
    person = WalkingPerson([(1.0, 1.0), (3.0, 1.0), (3.0, 2.0)], speed=0.5, start_ns=2 * S)
    np.testing.assert_allclose(person.position(0), [1.0, 1.0])
    np.testing.assert_allclose(person.position(2 * S), [1.0, 1.0])
    np.testing.assert_allclose(person.position(3 * S), [1.5, 1.0])  # 0.5 m in 1 s
    np.testing.assert_allclose(person.position(7 * S), [3.0, 1.5])  # 2 m along, then 0.5 m up
    assert person.end_ns == 8 * S  # 3 m at 0.5 m/s from 2 s
    np.testing.assert_allclose(person.position(60 * S), [3.0, 2.0])


def test_by_default_the_person_waits_two_seconds_then_walks_at_a_quarter_metre_a_second():
    person = WalkingPerson([(0.0, 0.0), (10.0, 0.0)])
    assert (person.speed, person.start_ns) == (DEFAULT_SPEED, WALK_DELAY_NS) == (0.25, 2 * S)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        (([],), "waypoint"),
        (([(1.0, math.nan)],), "waypoint"),
        (([(1.0, 2.0, 3.0)],), "waypoint"),
        (([(1.0, 1.0)], 0.0), "speed"),
        (([(1.0, 1.0)], 0.25, -1), "start_ns"),
    ],
)
def test_a_person_refuses_a_route_it_cannot_walk(args, match):
    with pytest.raises(ValueError, match=match):
        WalkingPerson(*args)


def test_a_person_with_no_start_stands_at_the_first_waypoint_until_the_walk_is_started():
    person = WalkingPerson([(1.0, 1.0), (3.0, 1.0)], speed=0.5, start_ns=None)
    assert (person.start_ns, person.end_ns) == (None, None)
    np.testing.assert_allclose(person.position(0), [1.0, 1.0])
    np.testing.assert_allclose(person.position(600 * S), [1.0, 1.0])  # it waits however long
    person.start_walking(30 * S)
    assert (person.start_ns, person.end_ns) == (30 * S, 34 * S)  # 2 m at 0.5 m/s
    np.testing.assert_allclose(person.position(31 * S), [1.5, 1.0])


def test_the_walk_starts_once_so_the_position_stays_a_function_of_the_clock():
    person = WalkingPerson([(1.0, 1.0), (3.0, 1.0)], speed=0.5, start_ns=None)
    person.start_walking(4 * S)
    person.start_walking(9 * S)  # a later start changes nothing
    assert person.start_ns == 4 * S
    np.testing.assert_allclose(person.position(5 * S), [1.5, 1.0])
    timed = WalkingPerson([(1.0, 1.0), (3.0, 1.0)], speed=0.5, start_ns=2 * S)
    timed.start_walking(9 * S)  # nor does one on a person given its start
    assert timed.start_ns == 2 * S


def test_a_walk_cannot_start_before_the_clock():
    person = WalkingPerson([(1.0, 1.0)], start_ns=None)
    with pytest.raises(ValueError, match="start"):
        person.start_walking(-1)
    assert person.start_ns is None


class _Recorded:
    """A task that records its calls, for the wrapper's delegation."""

    name, timeout_ns, halt_on_failure = "follow", 7 * S, False

    def __init__(self):
        self.calls = []

    def start(self, now_ns):
        self.calls.append(("start", now_ns))
        return "started"

    def poll(self):
        self.calls.append(("poll",))
        return "polled"

    def abandon(self):
        self.calls.append(("abandon",))


def test_the_task_that_starts_the_walk_sets_it_going_a_lead_after_its_own_start():
    person = WalkingPerson([(1.0, 1.0), (3.0, 1.0)], start_ns=None)
    task = _Recorded()
    walked = StartsTheWalk(task, person)
    assert (walked.name, walked.timeout_ns, walked.halt_on_failure) == ("follow", 7 * S, False)
    assert person.start_ns is None, "nothing moves before the task starts"
    assert walked.start(31 * S) == "started"
    assert person.start_ns == 31 * S + WALK_DELAY_NS  # the robot sees the person stand first
    assert (walked.poll(), walked.abandon()) == ("polled", None)
    assert task.calls == [("start", 31 * S), ("poll",), ("abandon",)]


def test_a_lead_of_zero_starts_the_walk_with_the_task():
    person = WalkingPerson([(1.0, 1.0), (3.0, 1.0)], start_ns=None)
    StartsTheWalk(_Recorded(), person, lead_ns=0).start(5 * S)
    assert person.start_ns == 5 * S


def test_the_lead_before_the_walk_is_shorter_than_the_follow_waits_for_a_first_sighting():
    assert 0 < WALK_DELAY_NS < FOLLOW.lost_timeout_ns


def test_a_route_through_an_obstacle_or_out_of_the_room_is_named():
    assert route_problem(WalkingPerson([(1.0, 3.0), (2.0, 3.0), (2.0, 5.0)]), WALL) is None
    through = route_problem(WalkingPerson([(1.0, 1.0), (1.0, 3.0), (4.0, 3.0)]), WALL)
    assert through is not None and "leg 2" in through and "(1.00, 3.00)" in through
    outside = route_problem(WalkingPerson([(1.0, 1.0), (7.0, 1.0)]), WALL)
    assert outside is not None and "(7.00, 1.00)" in outside
    # A waypoint 0.1 m from the wall: the person's 0.2 m radius touches it.
    assert route_problem(standing(2.4, 3.0), WALL) is not None


def test_the_persons_stream_is_the_rooms_fourth_and_leaves_the_others_as_they_were():
    children = np.random.SeedSequence(7).spawn(4)
    assert person_stream(7).generate_state(4).tolist() == children[3].generate_state(4).tolist()
    # The room's (spawn(2)) and the saved map's (spawn(3)[2]) streams are its siblings, unchanged.
    for k, earlier in enumerate(np.random.SeedSequence(7).spawn(3)):
        assert earlier.generate_state(4).tolist() == children[k].generate_state(4).tolist()


def test_the_band_is_the_closest_allowed_to_the_trailing_distance_plus_its_margin():
    # r_ss = follow_distance + v_person / k_v = 1.0 + 0.25 / 1.0; the band's top is 0.6 m beyond it
    assert band(FOLLOW, 0.25) == pytest.approx((0.6, 1.85))


# --- The camera ----------------------------------------------------------------------------------


def exact_camera():
    """The camera's settings without noise or dropouts, for exact checks."""
    return CameraSettings(bearing_std=0.0, range_std=0.0, dropout=0.0)


def frame_after(hw, duration_ns):
    hw.robot.advance(duration_ns)
    return hw.camera.read()


@needs_mujoco
def test_the_camera_reports_the_person_about_the_bases_origin():
    person = standing(3.0, 3.5)
    with hardware(FIELD, (1.0, 3.0, 0.0), person=person, camera=exact_camera()) as hw:
        frame = frame_after(hw, 300 * MS)
    (seen,) = frame
    assert seen.label == "person"
    assert seen.bearing == pytest.approx(math.atan2(0.5, 2.0), abs=1e-3)
    assert seen.range == pytest.approx(math.hypot(2.0, 0.5), abs=1e-3)


@needs_mujoco
@pytest.mark.parametrize(
    ("place", "why"),
    [
        ((3.0, 4.6), "outside the field of view"),  # 38.7 degrees off the axis (31 is the edge)
        ((1.0 + 6.5, 3.0), "beyond the camera's range"),
        ((4.0, 3.0), "behind the box"),
    ],
)
def test_the_camera_does_not_see_a_person_out_of_view_out_of_range_or_hidden(place, why):
    arena = WALL if why == "behind the box" else Arena(9.0, 6.0)
    with hardware(arena, (1.0, 3.0, 0.0), person=standing(*place), camera=exact_camera()) as hw:
        assert frame_after(hw, 300 * MS) == (), why


@needs_mujoco
def test_a_frame_is_delivered_its_latency_after_its_capture_stamped_with_the_capture():
    # Frames are taken every 100 ms from 100 ms, and each arrives 100 ms after it was taken.
    with hardware(FIELD, (1.0, 3.0, 0.0), person=standing(3.0, 3.0), camera=exact_camera()) as hw:
        assert frame_after(hw, 150 * MS) is None, "the first frame, taken at 100 ms, is not in yet"
        (seen,) = frame_after(hw, 100 * MS)
        assert seen.time_ns == 100 * MS
        assert hw.camera.read() is None, "no new frame since the last read"
        (seen,) = frame_after(hw, 200 * MS)
        assert seen.time_ns == 300 * MS, "only the newest of the frames delivered since"


def camera_frames(seed, seconds=4):
    person = WalkingPerson([(2.5, 3.0), (5.0, 3.0)], start_ns=0)
    frames = []
    with hardware(FIELD, (1.0, 3.0, 0.0), person=person, person_seed=seed) as hw:
        for _ in range(seconds * 10):
            frames.append(frame_after(hw, 100 * MS))
    return frames


def frames_of_robot_seed(seed, seconds=2):
    """The camera's frames on a robot of ``seed``, its camera's seed left to the build."""
    person = WalkingPerson([(2.5, 3.0), (5.0, 3.0)], start_ns=0)
    with hardware(FIELD, (1.0, 3.0, 0.0), seed=seed, person=person) as hw:
        return [frame_after(hw, 100 * MS) for _ in range(seconds * 10)]


@needs_mujoco
def test_the_robots_seed_reaches_the_camera_when_no_camera_seed_is_given():
    assert frames_of_robot_seed(3) != frames_of_robot_seed(4)
    assert frames_of_robot_seed(3) == frames_of_robot_seed(3)


@needs_mujoco
def test_a_robot_seeded_by_a_seed_sequence_needs_the_cameras_seed_given():
    from rl_hardware.virtual.hardware import SimHardware

    with pytest.raises(ValueError, match="person_seed"):
        SimHardware.build(
            FIELD,
            np.array([1.0, 3.0, 0.0]),
            params(),
            seed=np.random.SeedSequence(3),
            person=standing(3.0, 3.0),
        )


@needs_mujoco
def test_the_same_seed_gives_the_same_frames_and_another_seed_others():
    first = camera_frames(3)
    assert first == camera_frames(3)
    assert first != camera_frames(4)
    seen = [frame for frame in first if frame]
    assert 0 < len(seen) < len([frame for frame in first if frame is not None]), (
        "some frames drop the person (the dropout), most do not"
    )


def readings(seed, person):
    """What the lidar, the encoders and a stream spawned from the robot give over 2 s of driving."""
    with hardware(FIELD, (1.0, 3.0, 0.0), seed=seed, person=person) as hw:
        found = []
        for _ in range(20):
            drive_for(hw.robot, 0.3, 0.4, 100 * MS)
            found.append((hw.lidar.read(), hw.encoders.read()))
        found.append((hw.robot.spawn_rng().random(3), hw.robot.true_pose()))
    return found


@needs_mujoco
def test_adding_the_person_leaves_every_other_stream_and_the_physics_as_they_were():
    alone = readings(5, None)
    beside = readings(5, WalkingPerson([(2.0, 4.0), (4.0, 4.0)], start_ns=0))
    for (scan, travel), (scan_p, travel_p) in zip(alone, beside, strict=True):
        np.testing.assert_array_equal(scan, scan_p)
        np.testing.assert_array_equal(travel, travel_p)


@needs_mujoco
def test_the_robot_drives_through_the_person_and_touches_nothing():
    with hardware(FIELD, (1.0, 3.0, 0.0), person=standing(2.0, 3.0)) as hw:
        touched = []
        for _ in range(50):  # 5 s at 0.4 m/s: about 2 m
            drive_for(hw.robot, 0.4, 0.0, 100 * MS)
            touched.extend(hw.robot.room_contacts())
        assert touched == [], "the person collides with nothing"
        assert hw.robot.true_pose()[0] > 2.5, "the robot went through where the person stands"


@needs_mujoco
def test_the_persons_body_in_mujoco_walks_with_it():
    person = WalkingPerson([(2.0, 3.0), (4.0, 3.0)], start_ns=0)
    with hardware(FIELD, (1.0, 1.0, 0.0), person=person) as hw:
        robot = hw.robot
        robot.advance(4 * S)
        body = robot.model.body("person").id
        held = robot.data.mocap_pos[robot.model.body_mocapid[body]]
        np.testing.assert_allclose(held[:2], person.position(robot.clock.now_ns()), atol=1e-3)


# --- Following it --------------------------------------------------------------------------------


def follow_run(hw, seconds, body=None):
    """Follow the person on ``hw`` for ``seconds``: the executive's one task over a follow step
    over ``body`` (an idle one when None); returns the executive, the follow and the watch."""
    following = FollowingStep(body or IdleBody(), FOLLOW, hw.robot.params.odometry)
    executive = Executive(following, [FollowTask(following)])
    watch = PersonWatch(executive, hw.robot, hw.person, following)
    run_virtual(watch, hw.bundle, hw.robot, RunParams(), max_ns=round(seconds * S))
    return executive, following, watch


# A straight leg, then a quarter turn, at 0.25 m/s, a metre from the walls; the robot starts 1.2 m
# behind the person, facing it.
ROUTE = [(2.2, 1.2), (4.8, 1.2), (4.8, 4.8)]
START = (1.0, 1.2, 0.0)


@needs_mujoco
def test_the_robot_follows_the_person_within_the_band():
    walk = WalkingPerson(ROUTE)
    touched = []
    with hardware(FIELD, START, drive=params(), person=walk) as hw:
        hw.robot.every(10 * MS, lambda: touched.extend(hw.robot.room_contacts()))
        executive, following, watch = follow_run(hw, walk.end_ns / S + 4)
    assert not executive.results, "the follow is still running: the person was never lost"
    low, high = band(FOLLOW, walk.speed)
    assert watch.share(low, high) >= 0.8, watch.closing(FOLLOW, walk.speed)
    assert watch.count > 250  # about 31 s of ticks from the first sighting
    assert touched == [], "no contact on any 10 ms sample of the run"


@needs_mujoco
def test_the_robot_follows_over_slam_and_slam_is_not_lost():
    """The follow overrides the SLAM session's command; SLAM maps on underneath and keeps the
    robot (W1)."""
    from rl_hardware.virtual.explore import exploring_session

    walk = WalkingPerson(ROUTE)
    touched = []
    with hardware(FIELD, START, drive=params(), person=walk) as hw:
        hw.robot.every(10 * MS, lambda: touched.extend(hw.robot.room_contacts()))
        session = exploring_session(hw, START, FIELD)
        executive, _, watch = follow_run(hw, walk.end_ns / S + 4, body=session)
    assert not executive.results
    assert touched == [], "no contact on any 10 ms sample of the run"
    assert not session.lost_once, "following did not lose SLAM"
    assert watch.share(*band(FOLLOW, walk.speed)) >= 0.8, watch.closing(FOLLOW, walk.speed)


@needs_mujoco
def test_a_person_walking_away_faster_than_the_robot_is_lost_and_the_robot_stops():
    hall = Arena(16.0, 3.0)
    walk = WalkingPerson([(2.2, 1.5), (15.5, 1.5)], speed=0.6)
    with hardware(hall, (1.0, 1.5, 0.0), drive=params(), person=walk) as hw:
        executive, following, _ = follow_run(hw, 30)
        speeds = hw.robot.wheel_rim_speeds()
    (report,) = executive.results
    assert (report.result.end, report.result.reason) == (TaskEnd.FAILED, TARGET_LOST)
    assert report.result.goes_on
    assert following.state is None
    np.testing.assert_allclose(speeds, [0.0, 0.0], atol=1e-3)


# --- The command line ----------------------------------------------------------------------------


@needs_mujoco
def test_follow_headless_runs_and_closes_with_the_band():
    out = io.StringIO()
    with redirect_stdout(out):
        status = cli.main(
            ["--headless", "--follow", "--seed", "2", "--seconds", "12"]
            + ["--person", "0.75,4.25", "--person", "3.2,4.3"]
        )
    assert status == 0
    text = out.getvalue()
    assert re.search(
        r"^follow: the person was within 0\.60-1\.85 m on \d+ % of \d+ ticks", text, re.M
    )


@needs_mujoco
def test_exploring_then_following_finds_the_person_who_waited_for_the_follow():
    """``--explore --follow``: the follow is the task after the exploration, over the SLAM session.
    Seed 6's exploration ends at 28.2 s at (2.79, 4.67) heading -3.05 rad, with the person's first
    waypoint 0.9 m ahead: the person stands there until 2 s after the follow starts, so the follow
    finds it, and keeps behind it to the second waypoint, 0.66 rad off the robot's end heading,
    outside the 31 degrees either side a robot that stood would see; the distance changes as the
    person walks (mean 1.01 m, closest 0.87 m; a person who never walked stays 0.87 m off)."""
    out = io.StringIO()
    with redirect_stdout(out):
        status = cli.main(
            ["--headless", "--explore", "--follow", "--seed", "6", "--seconds", "60"]
            + ["--person", "1.9,4.55", "--person", "0.9,2.9"]
        )
    assert status == 0
    text = out.getvalue()
    assert "explore task 1 of 2 (room) succeeded" in text
    assert "explore task 2 of 2 (follow) unfinished: the run ended" in text, "never lost"
    found = re.search(
        r"^follow: the person was within 0\.60-1\.85 m on (\d+) % of (\d+) ticks after it was "
        r"found \(mean ([\d.]+) m, closest ([\d.]+) m\)",
        text,
        re.M,
    )
    assert found, text[-2000:]
    share, ticks, mean, closest = int(found[1]), int(found[2]), float(found[3]), float(found[4])
    assert ticks > 250, "found at once: the 31.8 s from the follow's start are 317 ticks"
    assert share >= 80
    assert mean - closest >= 0.05, "the person walked, and the robot trailed it"


@needs_mujoco
def test_follow_alone_starts_the_walk_with_the_follow_and_loses_the_person_once_it_leaves_view():
    """``--follow`` alone starts the follow on the first tick, and the person's walk 2 s later: at
    1 m/s this route leaves the robot's view, and the follow ends "target lost" no sooner than
    the 2 s stand and the 3 s the follow waits on an unseen target, and soon after them (5.5 s
    on the virtual clock). A walk that never started would be followed to the run's end."""
    out = io.StringIO()
    with redirect_stdout(out):
        status = cli.main(
            ["--headless", "--follow", "--seed", "2", "--seconds", "20", "--person-speed", "1"]
            + ["--person", "0.75,4.25", "--person", "4.6,4.4"]
        )
    assert status == 0
    text = out.getvalue()
    lost = re.search(
        r"^ *([\d.]+) s  follow task 1 of 1 \(follow\) failed: target lost", text, re.M
    )
    assert lost, text[-2000:]
    assert WALK_DELAY_NS + FOLLOW.lost_timeout_ns <= float(lost[1]) * S <= 7 * S, lost[0]


@needs_mujoco
def test_a_person_out_of_view_when_the_follow_starts_is_still_never_seen():
    """A person standing behind the robot, out of the camera's view, is not found: the follow ends
    with no target seen, the robot standing, and the run exits 0."""
    out = io.StringIO()
    with redirect_stdout(out):
        status = cli.main(
            ["--headless", "--follow", "--seed", "2", "--person", "2.5,2.0", "--seconds", "12"]
        )
    assert status == 0
    text = out.getvalue()
    assert "follow task 1 of 1 (follow) failed: no target seen" in text
    assert "follow: the person was never found" in text


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--person", "1,1"], "--person needs --follow"),
        (["--follow"], "--follow needs --person"),
        (["--follow", "--person", "1,1", "--demo"], "--demo"),
        (
            ["--follow", "--person", "1,1", "--map", "missing.npz", "--go-to", "dock"],
            "argument --follow: not allowed with argument --map",
        ),
        (["--follow", "--person", "1"], "X,Y"),
        (["--follow", "--person", "1,1", "--person-speed", "0"], "--person-speed"),
    ],
)
def test_follow_refuses_what_it_cannot_run(argv, message, capsys):
    with pytest.raises(SystemExit) as caught:
        cli.main(["--headless", *argv])
    assert caught.value.code == 2
    assert message in capsys.readouterr().err


@needs_mujoco
def test_a_route_through_an_obstacle_is_refused_before_the_robot_moves(capsys):
    # Seed 2's room has a box over (0.58..1.21, 2.63..3.18); the leg east from (0.3, 2.9) hits it.
    status = cli.main(
        ["--headless", "--follow", "--seed", "2", "--person", "0.3,2.9", "--person", "2.0,2.9"]
    )
    assert status == cli.TASK_FAILED_EXIT
    assert "leg 1" in capsys.readouterr().err


def test_the_watch_counts_from_the_first_sighting():
    """PersonWatch alone: the true range is kept on each tick the follow has a target."""

    class Following:
        state = None

    class Robot:
        def true_pose(self):
            return np.array([0.0, 0.0, 0.0])

    class Step:
        def step(self, now_ns, sensors):
            return Outputs()

    from rl_hardware.runtime import Sensors
    from rl_hardware.runtime.follow import TrackState

    following = Following()
    watch = PersonWatch(Step(), Robot(), standing(1.0, 0.0), following)
    watch.step(0, Sensors())
    following.state = TrackState.SEARCHING
    watch.step(0, Sensors())
    assert watch.count == 0, "nothing counts before the person is found"
    following.state = TrackState.TRACKING
    watch.step(0, Sensors())
    following.state = TrackState.COASTING
    watch.step(0, Sensors())
    following.state = None
    watch.step(0, Sensors())
    assert watch.count == 2
    assert watch.share(0.6, 1.85) == 1.0
    assert "within 0.60-1.85 m on 100 % of 2 ticks" in watch.closing(FOLLOW, 0.25)

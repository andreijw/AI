"""rl_hardware.runtime.follow: following a target seen by a camera. The tracker keeps one target in
an odometry frame of its own (it stays put while unseen, and a late sighting is placed with the
pose of its capture), the controller turns toward it and closes to the follow distance without
reversing, the follow step drives over a body that keeps running, and the follow task ends when
the target is lost, was never seen or the camera stops. Pure: scripted sensors, no simulator."""

import math
from dataclasses import dataclass

import numpy as np
import pytest

from rl_hardware.drive import DriveParams
from rl_hardware.perception import Detection
from rl_hardware.runtime import Outputs, Sensors
from rl_hardware.runtime.events import AtStart
from rl_hardware.runtime.executive import (
    Executive,
    ExecutiveState,
    Replace,
    TaskEnd,
    TaskResult,
)
from rl_hardware.runtime.follow import (
    CAMERA_STOPPED,
    FOLLOW_TIMEOUT_NS,
    NO_TARGET,
    TARGET_LOST,
    FollowingStep,
    FollowParams,
    FollowTask,
    IdleBody,
    TargetTracker,
    TrackState,
    follow_command,
)
from rl_navigation.sim.odometry import WheelOdometry
from tests.runtime_helpers import RecordingStep

MS = 1_000_000
TICK = 100 * MS
PARAMS = FollowParams()
ODOMETRY = WheelOdometry(wheel_base=0.2)
# A turn in place by +pi/2: right - left = (pi/2) * wheel base, the two wheels opposite.
QUARTER_TURN_LEFT = np.array([-0.05 * math.pi, 0.05 * math.pi])
BODY_COMMAND = (0.1, 0.2)


def person(bearing, range_m, time_ns, label="person"):
    return Detection(label, bearing, range_m, time_ns)


def sensors(frame=None, travel=None, events=(), halted=False):
    """A tick's sensors: ``frame`` the camera's detections (None: no new frame this tick)."""
    detections = {} if frame is None else {"camera": tuple(frame)}
    return Sensors(
        wheel_travel=None if travel is None else np.asarray(travel, dtype=np.float64),
        detections=detections,
        events=tuple(events),
        drive_halted=halted,
    )


def bearing_from(pose, target):
    dx, dy = np.asarray(target) - np.asarray(pose[:2])
    return (math.atan2(dy, dx) - pose[2] + math.pi) % (2 * math.pi) - math.pi


# --- The settings --------------------------------------------------------------------------------


def test_the_settings_are_the_ones_the_maintainer_approved():
    assert (PARAMS.follow_distance, PARAMS.min_distance, PARAMS.v_max) == (1.0, 0.6, 0.3)
    assert PARAMS.lost_timeout_ns == 3_000_000_000, "give up after 3 s without a sighting"
    assert FOLLOW_TIMEOUT_NS == 600_000_000_000, "one follow lasts at most 600 s"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"follow_distance": 0.5}, "min_distance"),  # closer than the robot may come
        ({"min_distance": 0.0}, "min_distance"),
        ({"v_max": math.nan}, "v_max"),
        ({"omega_max": -1.0}, "omega_max"),
        ({"k_v": 0.0}, "k_v"),
        ({"k_omega": math.inf}, "k_omega"),
        ({"gate": 0.0}, "gate"),
        ({"bearing_gate": 0.0}, "bearing_gate"),
        ({"lost_timeout_ns": 0}, "lost_timeout_ns"),
        ({"frame_timeout_ns": 1.5}, "frame_timeout_ns"),
        ({"history_ns": -1}, "history_ns"),
        ({"label": ""}, "label"),
        ({"detector": ""}, "detector"),
    ],
)
def test_the_settings_refuse_values_the_follow_cannot_use(kwargs, match):
    with pytest.raises(ValueError, match=match):
        FollowParams(**kwargs)


def drive(max_wheel_speed=0.5, wheel_base=0.2):
    return DriveParams(
        max_wheel_speed=max_wheel_speed,
        max_accel=1.0,
        watchdog_ns=500 * MS,
        period_ns=20 * MS,
        odometry=WheelOdometry(wheel_base=wheel_base),
    )


def test_the_settings_fit_the_virtual_robots_drive():
    PARAMS.check_drive(drive())  # 0.3 <= 0.5 m/s, 1.0 <= 2 * 0.5 / 0.2 = 5 rad/s


@pytest.mark.parametrize(
    ("given", "match"),
    [
        (drive(max_wheel_speed=0.2), "v_max"),  # 0.3 m/s is beyond the wheels' 0.2
        (drive(wheel_base=2.0), "omega_max"),  # a turn in place tops out at 2 * 0.5 / 2 = 0.5 rad/s
    ],
)
def test_the_settings_refuse_a_drive_too_slow_for_them(given, match):
    with pytest.raises(ValueError, match=match):
        PARAMS.check_drive(given)


# --- The controller ------------------------------------------------------------------------------

ORIGIN = np.zeros(3)


def test_a_target_on_the_left_turns_the_robot_left():
    v, omega = follow_command(ORIGIN, np.array([2.0, 0.2]), PARAMS)
    # bearing atan2(0.2, 2.0) = 0.0997 rad; omega = 1.5 * 0.0997, inside the 1 rad/s limit
    assert omega == pytest.approx(PARAMS.k_omega * math.atan2(0.2, 2.0))
    assert omega > 0.0, "a target to the left (positive bearing) turns the robot left"
    # v = min(0.3, 1.0 * (2.01 - 1.0)) * cos(0.0997)
    assert v == pytest.approx(0.3 * math.cos(math.atan2(0.2, 2.0)))


@pytest.mark.parametrize(
    ("target", "expected_v"),
    [
        ((1.0, 0.0), 0.0),  # at the follow distance: stand
        ((1.2, 0.0), 0.2),  # k_v * (1.2 - 1.0) = 1.0 * 0.2
        ((5.0, 0.0), 0.3),  # capped at v_max
        ((0.8, 0.0), 0.0),  # nearer than the follow distance: never reverse
        ((0.5, 0.0), 0.0),  # nearer than min_distance
        ((-2.0, 0.0), 0.0),  # behind: turn first
    ],
)
def test_the_speed_closes_to_the_follow_distance_and_never_reverses(target, expected_v):
    v, _ = follow_command(ORIGIN, np.array(target), PARAMS)
    assert v == pytest.approx(expected_v, abs=1e-12)
    assert v >= 0.0, "the follow never backs up"


def test_the_speed_falls_with_the_cosine_of_the_bearing():
    target = 2.0 * np.array([math.cos(0.5), math.sin(0.5)])
    v, omega = follow_command(ORIGIN, target, PARAMS)
    assert v == pytest.approx(0.3 * math.cos(0.5)), "off-axis it slows down to turn"
    assert omega == pytest.approx(0.75)  # 1.5 * 0.5


def test_a_target_at_the_side_turns_in_place_at_the_turn_limit():
    v, omega = follow_command(ORIGIN, np.array([0.0, -2.0]), PARAMS)
    assert v == pytest.approx(0.0, abs=1e-12), "at -pi/2 it does not drive forward"
    assert omega == -PARAMS.omega_max, "1.5 * (-pi/2) is clipped to -1 rad/s"


def test_the_command_is_relative_to_the_robots_pose():
    v, omega = follow_command(np.array([1.0, 1.0, math.pi / 2]), np.array([1.0, 3.0]), PARAMS)
    assert v == pytest.approx(0.3) and omega == pytest.approx(0.0, abs=1e-12)


def test_a_target_without_a_range_is_turned_to_and_not_driven_to():
    v, omega = follow_command(ORIGIN, np.array([3.0, 0.3]), PARAMS, ranged=False)
    assert v == 0.0, "with no range it cannot tell how far to go"
    assert omega == pytest.approx(PARAMS.k_omega * math.atan2(0.3, 3.0))


# --- The tracker ---------------------------------------------------------------------------------


def tracker():
    return TargetTracker(PARAMS, ODOMETRY)


def test_the_tracker_acquires_the_nearest_detection_of_its_label():
    track = tracker()
    state = track.update(
        0,
        sensors([person(0.5, 2.0, 0), person(-0.2, 1.2, 0), person(0.0, 0.5, 0, label="dog")]),
    )
    assert state is TrackState.TRACKING
    np.testing.assert_allclose(track.target, [1.2 * math.cos(-0.2), 1.2 * math.sin(-0.2)])


def test_the_tracker_keeps_its_target_against_one_outside_the_gate():
    track = tracker()
    track.update(0, sensors([person(0.0, 1.0, 0)]))
    track.update(TICK, sensors([person(0.0, 3.0, TICK), person(0.1, 1.0, TICK)]))
    np.testing.assert_allclose(track.target, [math.cos(0.1), math.sin(0.1)])
    state = track.update(2 * TICK, sensors([person(0.0, 3.0, 2 * TICK)]))
    assert state is TrackState.COASTING, "a person 2 m from the target is someone else"
    np.testing.assert_allclose(track.target, [math.cos(0.1), math.sin(0.1)])


def test_a_sighting_without_a_range_is_gated_by_bearing_and_keeps_the_distance():
    track = tracker()
    track.update(0, sensors([person(0.0, 2.0, 0)]))
    track.update(TICK, sensors([person(0.1, None, TICK)]))
    np.testing.assert_allclose(track.target, [2.0 * math.cos(0.1), 2.0 * math.sin(0.1)])
    assert track.ranged, "the distance is still the one last measured"
    state = track.update(2 * TICK, sensors([person(1.0, None, 2 * TICK)]))
    assert state is TrackState.COASTING, "0.9 rad off the target is outside the bearing gate"


def test_a_ranged_sighting_in_the_gate_wins_over_an_unranged_one_nearer_in_the_bearing_gate():
    """Metres and radians are compared as shares of their gates: a sighting 0.5 m from the target
    (0.71 of the 0.7 m gate) beats one 0.3 rad off its bearing (0.86 of the 0.35 rad gate)."""
    track = tracker()
    track.update(0, sensors([person(0.0, 1.0, 0)]))
    track.update(TICK, sensors([person(0.3, None, TICK), person(0.0, 1.5, TICK)]))
    np.testing.assert_allclose(track.target, [1.5, 0.0], atol=1e-12)


def test_a_target_first_seen_without_a_range_is_placed_at_the_follow_distance_unranged():
    track = tracker()
    track.update(0, sensors([person(0.3, None, 0)]))
    np.testing.assert_allclose(track.target, [math.cos(0.3), math.sin(0.3)])
    assert not track.ranged


def test_while_unseen_the_target_stays_put_as_the_robot_turns():
    track = tracker()
    track.update(0, sensors([person(0.0, 1.5, 0)]))
    state = track.update(TICK, sensors([], travel=QUARTER_TURN_LEFT))
    assert state is TrackState.COASTING
    np.testing.assert_allclose(track.target, [1.5, 0.0], atol=1e-12)
    assert track.pose[2] == pytest.approx(math.pi / 2)
    assert bearing_from(track.pose, track.target) == pytest.approx(-math.pi / 2, abs=1e-9), (
        "after turning left by pi/2 the target is on the right"
    )


def test_a_late_sighting_is_placed_with_the_pose_of_its_capture():
    track = tracker()
    track.update(0, sensors([]))
    # Seen at t=0, straight ahead; delivered at t=100 ms, after a quarter turn left.
    track.update(TICK, sensors([person(0.0, 1.5, 0)], travel=QUARTER_TURN_LEFT))
    np.testing.assert_allclose(track.target, [1.5, 0.0], atol=1e-12)


def test_the_tracker_coasts_then_reacquires_within_the_lost_timeout_then_loses():
    track = tracker()
    track.update(0, sensors([person(0.0, 1.5, 0)]))
    last_unseen = PARAMS.lost_timeout_ns - TICK
    assert track.update(last_unseen, sensors([])) is TrackState.COASTING
    assert track.update(last_unseen, sensors([person(0.0, 1.5, last_unseen)])) is (
        TrackState.TRACKING
    )
    lost_at = last_unseen + PARAMS.lost_timeout_ns
    assert track.update(lost_at - 1, sensors([])) is TrackState.COASTING
    assert track.update(lost_at, sensors([])) is TrackState.ENDED
    assert track.ended == TARGET_LOST
    assert track.update(lost_at + TICK, sensors([person(0.0, 1.5, lost_at)])) is TrackState.ENDED, (
        "a lost target stays lost: the follow has ended"
    )


def test_a_target_never_seen_ends_as_no_target_seen():
    track = tracker()
    assert track.update(0, sensors([])) is TrackState.SEARCHING
    assert track.update(PARAMS.lost_timeout_ns - 1, sensors([])) is TrackState.SEARCHING
    assert track.update(PARAMS.lost_timeout_ns, sensors([])) is TrackState.ENDED
    assert track.ended == NO_TARGET


def test_without_frames_the_camera_is_stale_then_stopped():
    track = tracker()
    track.update(0, sensors([person(0.0, 1.5, 0)]))
    assert track.update(PARAMS.frame_timeout_ns - 1, sensors()) is TrackState.COASTING
    assert track.update(PARAMS.frame_timeout_ns, sensors()) is TrackState.STALE
    assert track.update(PARAMS.frame_timeout_ns + TICK, sensors([])) is TrackState.COASTING, (
        "a frame again ends the stale spell"
    )
    track = tracker()
    track.update(0, sensors([person(0.0, 1.5, 0)]))
    assert track.update(PARAMS.lost_timeout_ns, sensors()) is TrackState.ENDED
    assert track.ended == CAMERA_STOPPED, "no frames for the lost timeout: the camera has stopped"


def test_the_tracker_counts_halted_ticks():
    track = tracker()
    track.update(0, sensors([person(0.0, 1.5, 0)], travel=QUARTER_TURN_LEFT, halted=True))
    assert track.pose[2] == pytest.approx(math.pi / 2), "the robot's own motion counts when halted"
    assert track.target is not None, "and so do its sightings"


def test_a_robot_carried_back_to_its_start_resets_the_tracker():
    track = tracker()
    track.update(0, sensors([person(0.0, 1.5, 0)], travel=QUARTER_TURN_LEFT))
    state = track.update(TICK, sensors([], events=[AtStart(TICK)]))
    assert state is TrackState.SEARCHING
    assert track.target is None
    np.testing.assert_array_equal(track.pose, np.zeros(3))
    reset_plus = TICK + PARAMS.lost_timeout_ns
    assert track.update(reset_plus - 1, sensors([])) is TrackState.SEARCHING, (
        "the search starts again from the reset"
    )


# --- The follow step -----------------------------------------------------------------------------


def body(outputs=None):
    respond = Outputs(command=BODY_COMMAND) if outputs is None else outputs
    return RecordingStep(lambda index, now_ns, s: respond)


def test_the_body_is_stepped_once_a_tick_and_passes_through_when_not_following():
    inner = body(Outputs(command=BODY_COMMAND, lights={"status": True}))
    following = FollowingStep(inner, PARAMS, ODOMETRY)
    outputs = following.step(0, sensors([person(0.0, 2.0, 0)]))
    assert outputs == Outputs(command=BODY_COMMAND, lights={"status": True})
    assert following.state is None
    following.follow()
    following.step(TICK, sensors([person(0.0, 2.0, TICK)]))
    assert inner.times == [0, TICK], "one body step a tick, following or not"


def test_following_replaces_the_command_and_keeps_the_bodys_lights_and_actuators():
    inner = body(Outputs(command=BODY_COMMAND, lights={"status": True}, actuators={"pan": 0.5}))
    following = FollowingStep(inner, PARAMS, ODOMETRY)
    following.follow()
    outputs = following.step(0, sensors([person(0.0, 2.0, 0)]))
    assert outputs.command == pytest.approx((0.3, 0.0))
    assert outputs.lights == {"status": True}, "the body's lights pass through"
    assert outputs.actuators == {"pan": 0.5}, "and so do its actuators"
    assert following.state is TrackState.TRACKING


def test_following_overrides_the_bodys_stop():
    """A lost SLAM, or a lidar's scan timeout, asks for (0, 0); the follow runs on the camera."""
    following = FollowingStep(body(Outputs(command=(0.0, 0.0))), PARAMS, ODOMETRY)
    following.follow()
    assert following.step(0, sensors([person(0.0, 2.0, 0)])).command == pytest.approx((0.3, 0.0))


@pytest.mark.parametrize(
    ("ticks", "state"),
    [
        ([sensors([])], TrackState.SEARCHING),
        ([sensors([person(0.0, 2.0, 0)]), sensors()], TrackState.STALE),
    ],
)
def test_without_a_target_in_hand_the_follow_stands(ticks, state):
    following = FollowingStep(body(), PARAMS, ODOMETRY)
    following.follow()
    times = [0, PARAMS.frame_timeout_ns]
    for now, tick in zip(times, ticks, strict=False):
        outputs = following.step(now, tick)
    assert following.state is state
    assert outputs.command == (0.0, 0.0), f"{state.value}: stand, whatever the body asks"


def test_a_lost_target_stands_the_robot():
    following = FollowingStep(body(), PARAMS, ODOMETRY)
    following.follow()
    following.step(0, sensors([person(0.0, 2.0, 0)]))
    outputs = following.step(PARAMS.lost_timeout_ns, sensors([]))
    assert following.state is TrackState.ENDED
    assert outputs.command == (0.0, 0.0)
    assert following.ended == TARGET_LOST


def test_while_halted_the_follow_sends_no_command_and_a_bodys_halt_passes():
    inner = body(Outputs(command=BODY_COMMAND, lights={"status": True}))
    following = FollowingStep(inner, PARAMS, ODOMETRY)
    following.follow()
    outputs = following.step(0, sensors([person(0.0, 2.0, 0)], halted=True))
    assert outputs.command is None, "a halted drive is sent no command"
    assert outputs.lights == {"status": True}
    halting = FollowingStep(body(Outputs(halt=True)), PARAMS, ODOMETRY)
    halting.follow()
    outputs = halting.step(0, sensors([person(0.0, 2.0, 0)]))
    assert outputs.halt and outputs.command is None, "the body's halt wins"


def test_after_stop_following_the_bodys_command_passes_again():
    following = FollowingStep(body(), PARAMS, ODOMETRY)
    following.follow()
    following.step(0, sensors([person(0.0, 2.0, 0)]))
    following.stop_following()
    assert following.step(TICK, sensors([person(0.0, 2.0, TICK)])).command == BODY_COMMAND
    assert following.state is None and following.ended is None


def test_the_idle_body_asks_for_zero_every_tick():
    assert IdleBody().step(0, Sensors()) == Outputs(command=(0.0, 0.0))


# --- The follow task through the executive -------------------------------------------------------


@dataclass
class Next:
    """A task after the follow: records its start and succeeds at once."""

    started: list

    name: str = "next"
    timeout_ns: int = 10 * TICK
    halt_on_failure: bool = False

    def start(self, now_ns):
        self.started.append(now_ns)

    def poll(self):
        return TaskResult(TaskEnd.SUCCEEDED, "done")

    def abandon(self):
        pass


def run_ticks(executive, frames, start=0):
    """Step ``executive`` every TICK from ``start`` with ``frames``; returns the outputs."""
    return [executive.step(start + k * TICK, frame) for k, frame in enumerate(frames)]


def seen_then(frames_seen, rest, count):
    return [sensors([person(0.0, 2.0, k * TICK)]) for k in range(frames_seen)] + [rest] * (
        count - frames_seen
    )


@pytest.mark.parametrize(
    ("frames", "reason", "ended_ns"),
    [
        (seen_then(0, sensors([]), 35), NO_TARGET, 3_000 * MS),
        (seen_then(6, sensors([]), 40), TARGET_LOST, 3_500 * MS),  # last seen at 0.5 s
        (seen_then(1, sensors(), 35), CAMERA_STOPPED, 3_000 * MS),  # last frame at 0 s
    ],
    ids=["never seen", "lost", "camera stopped"],
)
def test_the_follow_task_ends_and_the_list_goes_on(frames, reason, ended_ns):
    started = []
    following = FollowingStep(body(), PARAMS, ODOMETRY)
    executive = Executive(following, [FollowTask(following), Next(started)])
    outputs = run_ticks(executive, frames)
    report = executive.results[0]
    assert report.result == TaskResult(TaskEnd.FAILED, reason, goes_on=True), (
        "losing the person stops the follow, and the list goes on (the maintainer's decision)"
    )
    assert report.ended_ns == ended_ns
    ending = ended_ns // TICK
    assert outputs[ending].command == (0.0, 0.0), "the tick that ends the follow stands the robot"
    assert started == [ended_ns + TICK], "the next task starts on the next tick"
    assert following.state is None, "the abandoned follow lets the body drive"
    assert executive.state is ExecutiveState.DONE


def test_the_follow_task_is_named_and_does_not_halt_on_failure():
    task = FollowTask(FollowingStep(IdleBody(), PARAMS, ODOMETRY))
    assert (task.name, task.timeout_ns, task.halt_on_failure) == (
        "follow",
        FOLLOW_TIMEOUT_NS,
        False,
    )


@dataclass(frozen=True)
class GoElsewhere:
    pass


def test_a_follow_replaced_lets_go_of_the_drive():
    started = []
    following = FollowingStep(body(), PARAMS, ODOMETRY)
    executive = Executive(
        following,
        [FollowTask(following)],
        event_tasks={GoElsewhere: lambda event, remaining: Replace(Next(started))},
    )
    assert executive.step(0, sensors([person(0.0, 2.0, 0)])).command == pytest.approx((0.3, 0.0))
    outputs = executive.step(TICK, sensors([person(0.0, 2.0, TICK)], events=[GoElsewhere()]))
    assert executive.results[0].result.end is TaskEnd.REPLACED
    assert following.state is None, "the replaced follow was abandoned"
    assert outputs.command == BODY_COMMAND, "the body drives again"


def test_the_follow_times_out_on_running_time_only():
    following = FollowingStep(body(), PARAMS, ODOMETRY)
    executive = Executive(following, [FollowTask(following, timeout_ns=5 * TICK)])
    visible = [sensors([person(0.0, 2.0, k * TICK)]) for k in range(3)]
    halted = [sensors([person(0.0, 2.0, (3 + k) * TICK)], halted=True) for k in range(10)]
    after = [sensors([person(0.0, 2.0, (13 + k) * TICK)]) for k in range(5)]
    run_ticks(executive, visible + halted + after)
    report = executive.results[0]
    assert report.result.end is TaskEnd.TIMED_OUT
    # Running time: 2 periods before the halt (ticks 1 and 2), none on the 10 halted ticks, then a
    # period on each tick from 13 (the executive's rule): 3, 4 and 5 periods at ticks 13, 14, 15.
    assert report.ended_ns == 15 * TICK, "the halted ticks do not count toward the timeout"

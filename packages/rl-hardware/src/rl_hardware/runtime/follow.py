"""Follow a target a camera sees: a person, from the detections of a
:class:`~rl_hardware.perception.detection.DetectionReader` (``Sensors.detections``).

- :class:`TargetTracker` keeps one target in an **odometry frame of its own**: it integrates the
  robot's wheel travel from where following began, places each sighting with the pose the robot had
  at the frame's capture time (a short history of poses: the camera's latency compensated), and
  locks onto one target of its label, the nearest detection within a gate of where the target was.
  While unseen the target point stays put (coasting); a robot that turns sees it move the other way.
- :func:`follow_command` is a reactive proportional law from the robot's pose to the target point:
  turn toward it, and close in to the follow distance, slower off-axis, **never reversing**. With a
  target walking straight away at ``v_p`` the robot trails at ``follow_distance + v_p / k_v``
  (1.25 m at 0.25 m/s with the defaults), more in turns; a target faster than ``v_max`` is lost.
- :class:`FollowingStep` wraps a body (a step that keeps running under it: the SLAM session, the
  go-to session, or :class:`IdleBody` on a robot with only a camera) and, while following, replaces
  the body's command with the follow's. The body must idle when its task is abandoned; an
  :class:`~rl_hardware.runtime.explore.ExploreStep` does not, and is no body for it.
- :class:`FollowTask` is the follow as an executive task: it fails, and the list goes on (the
  maintainer's decision, 2026-12-25), when the target was never seen, is lost, or the camera stops,
  each after ``lost_timeout_ns``.

The follow **overrides the body's own stops** while following: a SLAM session that is lost, or a
lidar whose scans stop, asks for ``(0, 0)``, and the follow drives on regardless, on the camera. It
has its own camera stop: no frame for ``frame_timeout_ns`` stands the robot (STALE), and none for
``lost_timeout_ns`` ends the follow. It does no obstacle avoidance: it drives straight at the target
point, cutting corners.

Its clocks are the ticks' times, halted ticks included: the robot's own motion and the camera's
sightings still count while the drive is halted, and so does the time since the target was last
seen, so a follow can end "target lost" while halted. The executive's timeout counts running time
only (:mod:`~rl_hardware.runtime.executive`).

Imports NumPy, the runtime's contract and :mod:`rl_navigation.sim`'s kinematics and odometry.
"""

from __future__ import annotations

import dataclasses
import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from rl_hardware.runtime.contract import FloatArray, Outputs, RobotStep, Sensors
from rl_hardware.runtime.events import AtStart
from rl_hardware.runtime.executive import TaskEnd, TaskResult
from rl_hardware.values import check_positive, check_positive_int
from rl_navigation.sim.kinematics import unicycle_step, wrap_angle
from rl_navigation.sim.odometry import WheelOdometry

if TYPE_CHECKING:
    from rl_hardware.drive import DriveParams
    from rl_hardware.perception.detection import Detection

NO_TARGET = "no target seen"
TARGET_LOST = "target lost"
CAMERA_STOPPED = "camera stopped"
FOLLOW_TIMEOUT_NS = 600_000_000_000  # one follow's running time at most (the maintainer's)
STAND = (0.0, 0.0)


@dataclass(frozen=True)
class FollowParams:
    """The follow's settings.

    Attributes:
        follow_distance: Metres from the base's origin to the target that the robot closes to.
        min_distance: The nearest the robot drives to the target, in metres: the follow distance may
            not be under it, and the robot never drives forward nearer than the follow distance, so
            it comes closer only when the target does.
        v_max: The top forward speed, m/s.
        omega_max: The top turn rate, rad/s.
        k_v: Forward speed per metre beyond the follow distance, 1/s.
        k_omega: Turn rate per radian of bearing, 1/s.
        lost_timeout_ns: How long the target may go unseen (or the camera give no frame, or a
            target not be found) before the follow ends.
        frame_timeout_ns: How long the camera may give no frame before the robot stands (STALE).
        gate: How far, in metres, a sighting may be from the target point and still be the target.
        bearing_gate: How far, in radians, a sighting without a range may be from the target's
            bearing and still be the target.
        history_ns: How far back the poses are kept for placing a late sighting.
        label: The detections' label that is followed.
        detector: The detector's name in ``Sensors.detections``.

    Raises:
        ValueError: A setting the follow cannot use, naming it.
    """

    follow_distance: float = 1.0  # the maintainer's, 2026-12-25
    min_distance: float = 0.6  # the maintainer's
    v_max: float = 0.3  # the maintainer's
    omega_max: float = 1.0
    k_v: float = 1.0
    k_omega: float = 1.5
    lost_timeout_ns: int = 3_000_000_000  # the maintainer's
    frame_timeout_ns: int = 500_000_000
    gate: float = 0.7
    bearing_gate: float = 0.35
    history_ns: int = 1_000_000_000
    label: str = "person"
    detector: str = "camera"

    def __post_init__(self) -> None:
        for name in ("follow_distance", "min_distance", "v_max", "omega_max", "k_v", "k_omega"):
            check_positive("FollowParams", name, getattr(self, name))
        for name in ("gate", "bearing_gate"):
            check_positive("FollowParams", name, getattr(self, name))
        for name in ("lost_timeout_ns", "frame_timeout_ns", "history_ns"):
            check_positive_int("FollowParams", name, getattr(self, name))
        if self.follow_distance < self.min_distance:
            raise ValueError(
                f"FollowParams follow_distance ({self.follow_distance} m) must not be under "
                f"min_distance ({self.min_distance} m)."
            )
        for name in ("label", "detector"):
            if not getattr(self, name):
                raise ValueError(f"FollowParams {name} must not be empty.")

    def check_drive(self, drive: DriveParams) -> None:
        """Refuse a drive that cannot give the follow's top speeds: ``v_max`` beyond its
        ``max_wheel_speed``, or ``omega_max`` beyond a turn in place's ``2 max_wheel_speed /
        wheel_base``.

        Raises:
            ValueError: Naming the setting the drive cannot give.
        """
        if self.v_max > drive.max_wheel_speed:
            raise ValueError(
                f"The follow's v_max, {self.v_max} m/s, is beyond the drive's max_wheel_speed, "
                f"{drive.max_wheel_speed} m/s."
            )
        turn = 2.0 * drive.max_wheel_speed / drive.odometry.wheel_base
        if self.omega_max > turn:
            raise ValueError(
                f"The follow's omega_max, {self.omega_max} rad/s, is beyond the drive's fastest "
                f"turn in place, {turn:.3g} rad/s."
            )


class TrackState(Enum):
    """Where the tracker is (see :class:`TargetTracker`)."""

    SEARCHING = "searching"  # following, and no target found yet
    TRACKING = "tracking"  # the target seen in this tick's frame
    COASTING = "coasting"  # unseen since, for less than lost_timeout_ns
    ENDED = "ended"  # for good: see TargetTracker.ended (no target seen, lost, camera stopped)
    STALE = "stale"  # no frame for frame_timeout_ns: stand


def follow_command(
    pose: FloatArray, target: FloatArray, params: FollowParams, *, ranged: bool = True
) -> tuple[float, float]:
    """``(v, omega)`` from the robot's ``pose`` ``(x, y, theta)`` toward the ``target`` point
    ``(x, y)``, in one frame: ``omega = clip(k_omega * bearing, +-omega_max)`` and ``v = clip(k_v *
    (range - follow_distance), 0, v_max) * max(0, cos bearing)``; ``v = 0`` when the target's
    distance is a guess (``ranged`` False)."""
    dx, dy = float(target[0] - pose[0]), float(target[1] - pose[1])
    bearing = float(wrap_angle(math.atan2(dy, dx) - float(pose[2])))
    omega = max(-params.omega_max, min(params.omega_max, params.k_omega * bearing))
    if not ranged:
        return 0.0, omega
    closing = min(
        params.v_max, max(0.0, params.k_v * (math.hypot(dx, dy) - params.follow_distance))
    )
    return closing * max(0.0, math.cos(bearing)), omega


class TargetTracker:
    """One target of ``params.label``, in an odometry frame that starts at the robot's pose when
    the tracker is made (or reset), from the wheel travel ``odometry`` turns into motion.

    Each :meth:`update` integrates the tick's wheel travel, then takes the tick's frame from
    ``params.detector``: a target not yet found is the nearest detection of the label (one without a
    range is placed at the follow distance, unranged); a found one is the nearest within ``gate`` of
    the target point (by bearing within ``bearing_gate`` when the sighting, or the target, has no
    range: the distance is then kept), nearness counted as a share of the gate it was taken by, so a
    sighting in the distance gate and one in the bearing gate compare. Each sighting is placed with
    the newest pose at or before its capture time. :class:`~rl_hardware.runtime.events.AtStart` (the
    robot carried back to its start) resets the frame, the history and the target, and the search
    starts again.

    It ends (ENDED, :attr:`ended` saying why, for good) after ``lost_timeout_ns`` of: no frame at
    all (:data:`CAMERA_STOPPED`, first), no target found since it started (:data:`NO_TARGET`), or
    the target unseen since its last sighting's capture (:data:`TARGET_LOST`).
    """

    def __init__(self, params: FollowParams, odometry: WheelOdometry) -> None:
        self._params = params
        self._odometry = odometry
        self._history: deque[tuple[int, FloatArray]] = deque()
        self._started_ns: int | None = None
        self._pose = np.zeros(3)
        self._target: FloatArray | None = None
        self._ranged = False
        self._seen_ns = 0
        self._frame_ns = 0
        self._ended: str | None = None

    @property
    def pose(self) -> FloatArray:
        """The robot's pose ``(x, y, theta)`` in the tracker's frame."""
        return self._pose.copy()

    @property
    def target(self) -> FloatArray | None:
        """The target point ``(x, y)`` in the tracker's frame; None before one is found."""
        return None if self._target is None else self._target.copy()

    @property
    def ranged(self) -> bool:
        """Whether the target's distance was measured (False: placed at the follow distance)."""
        return self._ranged

    @property
    def ended(self) -> str | None:
        """Why the tracker ended (:data:`NO_TARGET`, :data:`TARGET_LOST`, :data:`CAMERA_STOPPED`);
        None while it runs."""
        return self._ended

    def update(self, now_ns: int, sensors: Sensors) -> TrackState:
        """Take the tick's wheel travel, events and frame; the state after them."""
        if self._ended is not None:
            return TrackState.ENDED
        if self._started_ns is None or any(isinstance(e, AtStart) for e in sensors.events):
            self._restart(now_ns)
        if sensors.wheel_travel is not None:
            ds, dtheta = self._odometry.increments(sensors.wheel_travel)
            self._pose = unicycle_step(self._pose, ds, dtheta, 1.0)
        self._remember(now_ns)
        frame = sensors.detections.get(self._params.detector)
        seen = False
        if frame is not None:
            self._frame_ns = now_ns
            seen = self._take(frame)
        return self._state(now_ns, seen)

    def _restart(self, now_ns: int) -> None:
        self._started_ns = self._frame_ns = now_ns
        self._pose = np.zeros(3)
        self._history.clear()
        self._target = None
        self._ranged = False

    def _remember(self, now_ns: int) -> None:
        history = self._history
        history.append((now_ns, self._pose.copy()))
        # Keep the newest pose at or before the window's start, for a sighting captured just then.
        while len(history) > 1 and history[1][0] <= now_ns - self._params.history_ns:
            history.popleft()

    def _pose_at(self, time_ns: int) -> FloatArray:
        """The newest pose at or before ``time_ns`` (the oldest kept, for an older sighting)."""
        chosen = self._history[0][1]
        for when, pose in self._history:
            if when > time_ns:
                break
            chosen = pose
        return chosen

    def _take(self, frame: tuple[Detection, ...]) -> bool:
        """Take the target's sighting from ``frame``, if it holds one; whether it did."""
        params = self._params
        best: tuple[float, FloatArray, bool, int] | None = None
        for seen in frame:
            if seen.label != params.label:
                continue
            pose = self._pose_at(seen.time_ns)
            heading = float(pose[2]) + seen.bearing
            direction = np.array([math.cos(heading), math.sin(heading)])
            if self._target is None:
                distance = params.follow_distance if seen.range is None else seen.range
                score = math.inf if seen.range is None else seen.range
            elif seen.range is None or not self._ranged:
                offset = self._target - pose[:2]
                distance = float(np.hypot(*offset)) if seen.range is None else seen.range
                off = abs(float(wrap_angle(heading - math.atan2(offset[1], offset[0]))))
                score = off / params.bearing_gate  # a share of its gate, comparable with metres'
                if score > 1.0:
                    continue
            else:
                distance = seen.range
                gap = float(np.hypot(*(pose[:2] + distance * direction - self._target)))
                score = gap / params.gate
                if score > 1.0:
                    continue
            if best is None or score < best[0]:
                best = (
                    score,
                    pose[:2] + distance * direction,
                    seen.range is not None,
                    seen.time_ns,
                )
        if best is None:
            return False
        _, self._target, measured, self._seen_ns = best
        self._ranged = self._ranged or measured
        return True

    def _state(self, now_ns: int, seen: bool) -> TrackState:
        params = self._params
        assert self._started_ns is not None  # set by update
        if now_ns - self._frame_ns >= params.lost_timeout_ns:
            return self._end(CAMERA_STOPPED)
        if self._target is None and now_ns - self._started_ns >= params.lost_timeout_ns:
            return self._end(NO_TARGET)
        if self._target is not None and now_ns - self._seen_ns >= params.lost_timeout_ns:
            return self._end(TARGET_LOST)
        if now_ns - self._frame_ns >= params.frame_timeout_ns:
            return TrackState.STALE
        if self._target is None:
            return TrackState.SEARCHING
        return TrackState.TRACKING if seen else TrackState.COASTING

    def _end(self, reason: str) -> TrackState:
        self._ended = reason
        return TrackState.ENDED


class FollowingStep:
    """A robot step that steps ``body`` every tick and, while following, drives toward the target
    instead of the body (see the module docstring for the bodies it may wrap, and the body's stops
    it overrides).

    While following, its outputs are the body's with the command replaced: the follow's
    (:func:`follow_command`) while TRACKING or COASTING, ``(0, 0)`` while SEARCHING, STALE or ENDED.
    The body's lights, actuators, resume and halt pass through; while the body halts, or the drive
    is halted, it sends no command. Not following, the body's outputs pass unchanged.

    Args:
        body: The step under the follow, stepped every tick.
        params: The follow's settings.
        odometry: The drive's wheel model (``DriveParams.odometry``), for the tracker's dead
            reckoning.
    """

    def __init__(self, body: RobotStep, params: FollowParams, odometry: WheelOdometry) -> None:
        self.body = body
        self.params = params
        self._odometry = odometry
        self._tracker: TargetTracker | None = None
        self._state: TrackState | None = None

    def follow(self) -> None:
        """Start following, from a new tracker: a search for the target begins at the next tick."""
        self._tracker = TargetTracker(self.params, self._odometry)
        self._state = None

    def stop_following(self) -> None:
        """Let go: the body's outputs pass unchanged from the next tick."""
        self._tracker = None
        self._state = None

    @property
    def state(self) -> TrackState | None:
        """The tracker's state at the last tick; None when not following (or before its first
        tick)."""
        return self._state

    @property
    def ended(self) -> str | None:
        """Why the follow ended (:attr:`TargetTracker.ended`); None while it runs or when not
        following."""
        return None if self._tracker is None else self._tracker.ended

    @property
    def tracker(self) -> TargetTracker | None:
        """The tracker while following; None otherwise."""
        return self._tracker

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """The body's outputs, with the follow's command while following."""
        outputs = self.body.step(now_ns, sensors)
        tracker = self._tracker
        if tracker is None:
            return outputs
        state = self._state = tracker.update(now_ns, sensors)
        if outputs.halt or sensors.drive_halted:
            return dataclasses.replace(outputs, command=None)
        target = tracker.target
        if state in (TrackState.TRACKING, TrackState.COASTING) and target is not None:
            command = follow_command(tracker.pose, target, self.params, ranged=tracker.ranged)
        else:
            command = STAND
        return dataclasses.replace(outputs, command=command)


class FollowTask:
    """Follow the target, as an executive task over ``following`` (see the module docstring).

    It starts following on its first tick and lets go when it ends. It fails, the list going on,
    when the follow ends (:attr:`FollowingStep.ended`: never seen, lost, camera stopped): the
    ending tick has already stood the robot, the follow's step having run before the task's poll.
    Otherwise it runs until replaced, or until the executive's timeout (a safety cap).

    Args:
        following: The follow step the executive steps (its body).
        timeout_ns: The most running time it may take.
    """

    name = "follow"
    halt_on_failure = False

    def __init__(self, following: FollowingStep, timeout_ns: int = FOLLOW_TIMEOUT_NS) -> None:
        check_positive_int("FollowTask", "timeout_ns", timeout_ns)
        self.following = following
        self.timeout_ns = timeout_ns

    def start(self, now_ns: int) -> TaskResult | None:
        """Start following."""
        self.following.follow()
        return None

    def poll(self) -> TaskResult | None:
        """Failed when the follow has ended, the list going on; None while it runs."""
        ended = self.following.ended
        return None if ended is None else TaskResult(TaskEnd.FAILED, ended, goes_on=True)

    def abandon(self) -> None:
        """Let go of the drive: the body's outputs pass again."""
        self.following.stop_following()


class IdleBody:
    """A body that asks for ``(0, 0)`` every tick: the step under a follow on a robot with only a
    camera, so that the robot stands when the follow lets go."""

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """``(0, 0)``."""
        return Outputs(command=STAND)

"""Showing a virtual robot's run: in MuJoCo's viewer, headless, or recorded to an MP4.

A robot built in its own repository runs its own step and parts here with :func:`launch_robot`,
given a function that puts them together (:class:`Assembly`)::

    def assemble(hardware, layout):
        bundle = replace(hardware.bundle, actuators={"pan": PanHead(hardware.robot)})
        step = MyRobot(start=layout.start)  # its arbiter holds a KeySource for the viewer's keys
        return Assembly(bundle, step, ended=lambda: step.ended)

    sys.exit(launch_robot(assemble, drive_params, seed=1, robot_xml="my_robot.xml"))

What the command line (:mod:`rl_hardware.virtual.cli`) and that share is here too, whatever
drives the robot: the room a seed draws (:func:`room`), the viewer held to the wall clock
(:func:`paced`, :func:`viewer_session`), the keys, key scripts and resets posted to the run's inbox
(:func:`key_poster`, :func:`reset_poster`), the sonar lines (:class:`SonarLines`), the run to a set
time (:func:`run_timed`), and :func:`run_session`, which opens a robot and runs it in one of the
three ways (:class:`Show`).

MuJoCo is imported only when a robot is built, so that a recording can choose its GL backend first.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np

from rl_hardware.cli_args import INTERRUPTED
from rl_hardware.linux_gpio import exit_on_signals
from rl_hardware.range_finder import Reading, Status
from rl_hardware.runtime import (
    Inbox,
    Outputs,
    RobotStep,
    RunParams,
    RunReport,
    Sensors,
    VirtualWorld,
    check_watchdog,
    run_virtual,
)
from rl_hardware.runtime.events import AtStart, ExploreAgain
from rl_hardware.values import check_positive
from rl_hardware.virtual import recording
from rl_hardware.virtual.key_script import EXPLORE_KEY, KeyEvent, play_keys
from rl_hardware.virtual.world import RobotModelError, build_world, robot_geometry
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.layouts import Layout, LayoutParams, generate_layout
from rl_navigation.video import VideoWriter, require_imageio_ffmpeg, taken

if TYPE_CHECKING:
    from rl_hardware.drive import DriveParams
    from rl_hardware.fake_gpio import VirtualClock
    from rl_hardware.runtime.hardware import HardwareBundle
    from rl_hardware.virtual.hardware import SimHardware
    from rl_hardware.virtual.robot import VirtualRobot

FRAME_NS = 16_666_667  # 60 frames a second
MODEL_REFUSED_EXIT = 3  # not 2: argparse exits with 2 on a usage error
#: The runner's settings for every run here: its 100 ms tick, which the drive's
#: watchdog is checked against too.
RUN_PARAMS = RunParams()


CHECK_ROOM = Arena(1.0, 1.0)  # an empty room: a model is checked at the corner, facing along x


def room(seed: int, robot_xml: str | Path | None) -> tuple[Layout, np.random.SeedSequence]:
    """The room drawn by ``seed`` for a robot model, and the seed of the robot's own noise.

    With ``robot_xml`` the start keeps the model's footprint clear (``LayoutParams.robot_radius``);
    without it (the packaged robot) the room is the default one, so a seed draws the room it always
    did. Giving the packaged file's path sizes the room to its footprint like any other model's.

    Raises:
        RobotModelError: ``robot_xml`` does not load, breaks the contract, or is too big for the room.
    """
    layout_seed, robot_seed = np.random.SeedSequence(seed).spawn(2)
    if robot_xml is None:
        return generate_layout(np.random.default_rng(layout_seed)), robot_seed
    footprint = robot_geometry(build_world(CHECK_ROOM, robot_xml)).footprint_radius
    try:
        params = LayoutParams(robot_radius=footprint)
        return generate_layout(np.random.default_rng(layout_seed), params), robot_seed
    except (ValueError, RuntimeError) as error:
        size = LayoutParams()
        raise RobotModelError(
            f"The robot's footprint, {footprint:.2f} m, does not fit the {size.width:g} x "
            f"{size.height:g} m room: check the model's units (metres) and that only the robot "
            f"collides ({error})"
        ) from error


class Lines(Protocol):
    """Where a run's lines go (:class:`SonarLines`): a text stream, or anything ``print`` can write to."""

    def write(self, text: str, /) -> int: ...


def _shown(name: str, reading: Reading) -> str:
    lost = "" if reading.status is Status.OK else f" ({reading.status.value})"
    return f"{name} {reading.range_m:.2f} m{lost}"


def _line(now_ns: int, readings: Sequence[tuple[str, Reading]]) -> str:
    return f"{now_ns / 1e9:7.2f} s  " + ", ".join(_shown(name, value) for name, value in readings)


class SonarLines:
    """A robot step that writes the sonars' ranges to ``out`` around ``step``: the runner reads one
    range finder a tick, in turn, so a line is written at the tick that completes a round, once every
    one of ``names`` has been read since the last line, each with its latest reading.

    Args:
        step: The step that drives.
        out: Where the lines go.
        names: The sonars, in the order a line shows them.
    """

    def __init__(self, step: RobotStep, out: Lines, names: Sequence[str]) -> None:
        self._step = step
        self._out = out
        self._names = tuple(names)
        self._latest: dict[str, Reading] = {}

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """``step``'s outputs, after writing a line if this tick completes a round."""
        self._latest.update(sensors.ranges)
        if self._names and all(name in self._latest for name in self._names):
            print(
                _line(now_ns, [(name, self._latest[name]) for name in self._names]), file=self._out
            )
            self._latest.clear()
        return self._step.step(now_ns, sensors)


def key_poster(inbox: Inbox, clock: VirtualClock) -> Callable[[int], None]:
    """How a key reaches the run, from the viewer or a key script: posted to ``inbox`` as its code,
    Insert as :class:`~rl_hardware.runtime.events.ExploreAgain` at ``clock``'s time."""

    def post(key: int) -> None:
        # Called on the viewer's thread: reading the clock's time there is a plain read, and no
        # task reads an ExploreAgain's time.
        inbox.post(ExploreAgain(clock.now_ns()) if key == EXPLORE_KEY else key)

    return post


def reset_poster(inbox: Inbox, clock: VirtualClock) -> Callable[[], None]:
    """What a reset of the robot tells the run (:attr:`VirtualRobot.on_reset
    <rl_hardware.virtual.robot.VirtualRobot.on_reset>`): :class:`~rl_hardware.runtime.events.AtStart`
    at ``clock``'s time, posted to ``inbox``."""

    def post() -> None:
        inbox.post(AtStart(clock.now_ns()))

    return post


class _Posted:
    """A key script's way into the run's inbox: :func:`play_keys` puts, :func:`key_poster` posts."""

    def __init__(self, inbox: Inbox, clock: VirtualClock) -> None:
        self.put = key_poster(inbox, clock)


def _inbox(robot: VirtualRobot) -> Inbox:
    """The run's inbox, which the robot's resets are posted to (:func:`reset_poster`)."""
    inbox = Inbox()
    robot.on_reset = reset_poster(inbox, robot.clock)
    return inbox


class Viewer(Protocol):
    """What :func:`paced` needs of MuJoCo's passive viewer."""

    def sync(self) -> None: ...


def paced(
    viewer: Viewer,
    robot: VirtualRobot,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[], None]:
    """A frame action: hand the state to the viewer, then sleep until the wall clock catches up with
    the virtual one (never to catch up a wall clock that is ahead)."""
    wall_start = monotonic()
    virtual_start = robot.clock.now_ns()

    def show() -> None:
        viewer.sync()
        ahead = (robot.clock.now_ns() - virtual_start) / 1e9 - (monotonic() - wall_start)
        if ahead > 0:
            sleep(ahead)

    return show


VIEWER_JOIN_S = 5.0  # how long to wait for the viewer's thread to finish after closing it


@contextlib.contextmanager
def viewer_session[Session: contextlib.AbstractContextManager[Any]](
    launch: Callable[[], Session],
) -> Iterator[Session]:
    """Open the viewer with ``launch`` and, after closing it, wait for the threads the launch started.

    MuJoCo's passive viewer renders on a thread of its own, and closing its handle only asks that
    thread to stop. Returning before it has stopped lets the interpreter's exit (``glfw.terminate``)
    race the render loop, which hangs or crashes the process.
    """
    before = set(threading.enumerate())
    handle = launch()
    started = set(threading.enumerate()) - before
    try:
        with handle:
            yield handle
    finally:
        for thread in started:
            thread.join(VIEWER_JOIN_S)


NO_DISPLAY_EXIT = 2
NO_DISPLAY = (
    "no display: the viewer needs a desktop session (DISPLAY or WAYLAND_DISPLAY is not set, as over SSH). "
    "Run it from a terminal on the desktop, use --headless --seconds N, or start a virtual screen "
    "(Xvfb :99 -screen 0 1280x800x24 +extension GLX &) and run with DISPLAY=:99."
)


def has_display() -> bool:
    """Whether a window can open: always on Windows and macOS; on Linux, an X or Wayland display.
    Without one MuJoCo's viewer ends the process from C, with no exception to catch."""
    if not sys.platform.startswith("linux"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


VIRTUAL_EXTRA = 'rl-hardware\'s virtual extra (pip install -e "./packages/rl-hardware[virtual]")'
NO_RENDERER = (
    "cannot render offscreen ({error}). With no GPU driver for EGL, install OSMesa and run with "
    "MUJOCO_GL=osmesa."
)


@dataclass(frozen=True)
class Show:
    """How a run is shown: in MuJoCo's viewer, or without a window.

    Args:
        seconds: Virtual seconds to run; None to run until the robot ends or the viewer is closed.
        headless: No window, as fast as it can.
        record: A new MP4 to render the run to, without a window whatever ``headless`` says; it needs
            ``seconds``.
        fps: The recording's frames per virtual second.
        size: The recording's ``(width, height)`` in pixels
            (:func:`~rl_hardware.virtual.recording.check_frame_size`).

    Raises:
        ValueError: A value out of its range, or a recording without ``seconds``.
    """

    seconds: float | None = None
    headless: bool = False
    record: str | Path | None = None
    fps: float = 30.0
    size: tuple[int, int] = (1280, 720)

    def __post_init__(self) -> None:
        if self.seconds is not None:
            check_positive("Show", "seconds", self.seconds)
        check_positive("Show", "fps", self.fps)
        try:
            recording.check_frame_size(self.size)
        except ValueError as error:
            raise ValueError(f"Show size {self.size}: {error}.") from error
        if self.record is not None and self.seconds is None:
            raise ValueError("Show record needs seconds: how long to record.")

    @property
    def windowed(self) -> bool:
        """Whether it opens the viewer."""
        return self.record is None and not self.headless


class Stage(NamedTuple):
    """A robot ready to run, its keys scheduled, as :func:`run_session` hands it to what drives it.

    Attributes:
        hardware: The robot.
        inbox: The run's inbox, which the keys and the robot's resets are posted to.
        out: Where the sonar lines go: stdout, or a recording's overlay.
        running: Whether the run may go on: until the viewer is closed.
        until_ended: Whether the run ends with its task; the viewer stays open on the ended robot.
        keys_end_ns: When the key script's last event is due, for a run that ends with its task not
            to end before it; None without a script, and in the viewer.
    """

    hardware: SimHardware
    inbox: Inbox
    out: Lines
    running: Callable[[], bool] = lambda: True
    until_ended: bool = True
    keys_end_ns: int | None = None


def run_timed(
    step: RobotStep,
    bundle: HardwareBundle,
    robot: VirtualRobot,
    seconds: float | None,
    *,
    params: RunParams | None = None,
    inbox: Inbox | None = None,
    running: Callable[[], bool] = lambda: True,
    until: Callable[[], bool] | None = None,
    world: VirtualWorld | None = None,
) -> RunReport:
    """Run ``step`` on ``bundle`` with :func:`~rl_hardware.runtime.runner.run_virtual`, for
    ``seconds`` of ``robot``'s time (None: no limit) while ``running()`` and until ``until()``.

    The run ends with the drive halted. One that ends at ``seconds`` (not by ``running()`` or
    ``until()``) runs the world on, halted, to ``seconds``: the runner's last tick is due before it,
    and a recording's frames must reach it. ``world`` is what the runner advances; None for ``robot``.
    """
    ended_early = False

    def over() -> bool:
        nonlocal ended_early
        ended_early = not running() or (until is not None and until())
        return ended_early

    start = robot.clock.now_ns()
    max_ns = None if seconds is None else round(seconds * 1e9)
    report = run_virtual(
        step,
        bundle,
        robot if world is None else world,
        params,
        inbox=inbox,
        until=over,
        max_ns=max_ns,
    )
    if max_ns is not None and not ended_early:  # ended at the time limit, as the runner saw it
        rest = start + max_ns - robot.clock.now_ns()
        if rest > 0:
            robot.advance(rest)
    return report


def run_session[Parts](
    session: Callable[[], contextlib.AbstractContextManager[tuple[SimHardware, Parts]]],
    show: Show,
    keys: Sequence[KeyEvent],
    drive: Callable[[Stage, Parts], int],
    prepare: Callable[[recording.Recorder, Parts], None] | None = None,
) -> int:
    """Open a robot with ``session`` and run ``drive`` on it as ``show`` asks, the signals that end a
    program turned into an exit that stops the robot first.

    Args:
        session: Builds the robot and the parts ``drive`` needs, and closes them.
        show: In the viewer, headless or recorded.
        keys: A key script's events, pressed from the run's start.
        drive: Runs the robot; returns the exit status.
        prepare: Given a recording's recorder before its first frame, after the keys are scheduled.

    Returns:
        ``drive``'s status; :data:`NO_DISPLAY_EXIT` when nothing can render offscreen here and
        :data:`~rl_hardware.cli_args.INTERRUPTED` after a Ctrl-C, each said on stderr.
    """
    try:
        if show.record is not None:
            return _record(session, show, Path(show.record), keys, drive, prepare)
        with exit_on_signals(), session() as (hardware, parts):
            robot = hardware.robot
            inbox = _inbox(robot)
            keys_end = play_keys(robot, keys, _Posted(inbox, robot.clock))
            if show.headless:
                return drive(Stage(hardware, inbox, sys.stdout, keys_end_ns=keys_end), parts)
            import mujoco.viewer

            launch = partial(
                mujoco.viewer.launch_passive,
                robot.model,
                robot.data,
                key_callback=key_poster(inbox, robot.clock),
            )
            with viewer_session(launch) as viewer:
                with viewer.lock():
                    recording.follow(viewer.cam, robot.model)
                robot.every(FRAME_NS, paced(viewer, robot))
                stage = Stage(
                    hardware, inbox, sys.stdout, running=viewer.is_running, until_ended=False
                )
                return drive(stage, parts)
    except KeyboardInterrupt:
        print("interrupted: the motors are stopped and the robot closed.", file=sys.stderr)
        if show.record is not None and taken(Path(show.record)):
            print(f"the recording so far is in {show.record}.", file=sys.stderr)
        return INTERRUPTED


def _record[Parts](
    session: Callable[[], contextlib.AbstractContextManager[tuple[SimHardware, Parts]]],
    show: Show,
    path: Path,
    keys: Sequence[KeyEvent],
    drive: Callable[[Stage, Parts], int],
    prepare: Callable[[recording.Recorder, Parts], None] | None,
) -> int:
    """:func:`run_session` for ``show.seconds``, rendering every frame to ``path``, each key script's
    line a caption from its time."""
    assert show.seconds is not None  # Show's rule
    backend = recording.gl_backend(os.environ, sys.platform)
    if backend is not None:
        os.environ["MUJOCO_GL"] = backend  # before MuJoCo is imported
    with (
        exit_on_signals(),
        session() as (hardware, parts),
        VideoWriter(path, fps=show.fps, extra=VIRTUAL_EXTRA) as writer,
    ):
        robot = hardware.robot
        try:
            recorder = recording.Recorder(
                robot, robot.arena, writer.append, size=show.size, fps=show.fps
            )
        except recording.RenderError as error:
            print(NO_RENDERER.format(error=error), file=sys.stderr)
            return NO_DISPLAY_EXIT
        with recorder:
            inbox = _inbox(robot)
            caption = partial(setattr, recorder, "caption")
            keys_end = play_keys(robot, keys, _Posted(inbox, robot.clock), caption)
            if prepare is not None:
                prepare(recorder, parts)
            recorder.start(show.seconds)
            status = drive(Stage(hardware, inbox, recorder.out, keys_end_ns=keys_end), parts)
    print(f"wrote {writer.count} frames to {path}")
    return status


def model_refused_or(action: Callable[[], int | None]) -> int:
    """Run ``action`` and return its exit status (0 for None), or print why the robot model was
    refused and return :data:`MODEL_REFUSED_EXIT`."""
    try:
        return action() or 0
    except RobotModelError as error:
        print(f"the robot model was refused:\n{error}", file=sys.stderr)
        return MODEL_REFUSED_EXIT


@dataclass(frozen=True)
class Assembly:
    """A robot's own step and parts on the virtual robot, for :func:`launch_robot`.

    Attributes:
        bundle: The robot's parts: the virtual robot's own
            (:attr:`SimHardware.bundle <rl_hardware.virtual.hardware.SimHardware.bundle>`), with the
            robot's extra ones added (``dataclasses.replace(hardware.bundle, actuators=...)``).
        step: The robot's step. The launcher puts no arbiter around it: the viewer's keys and a key
            script's reach it as ``Sensors.events``, for a
            :class:`~rl_hardware.virtual.keys.KeySource` in the robot's own arbiter, with Insert as
            :class:`~rl_hardware.runtime.events.ExploreAgain` and the viewer's Reset as
            :class:`~rl_hardware.runtime.events.AtStart`.
        ended: Whether the robot has done its work and stands still, which ends a run without a
            window; None for a robot that goes on for the run's ``seconds``. Asked before and after
            every tick, so it changes nothing (:func:`~rl_hardware.virtual.explore.finished` is one
            for an executive's list).
    """

    bundle: HardwareBundle
    step: RobotStep
    ended: Callable[[], bool] | None = None


def launch_robot(
    assemble: Callable[[SimHardware, Layout], Assembly],
    params: DriveParams,
    *,
    seed: int = 0,
    robot_xml: str | Path | None = None,
    show: Show | None = None,
    keys: Sequence[KeyEvent] = (),
) -> int:
    """Run a robot's own step and parts on the virtual robot, in the room ``seed`` draws: in MuJoCo's
    viewer, headless or recorded, as ``python -m rl_hardware.virtual`` shows its own modes.

    Without a window the run ends once the robot has (:attr:`Assembly.ended`), but not before the
    tick after the key script's last event; the viewer stays open on the ended robot until it is
    closed. Either ends at ``show.seconds``, the world run on to it with the drive halted. The sonars'
    ranges are shown in a recording's overlay only: what else is printed is the robot's to print. The
    virtual robot's clock, pose and speeds can still be read after the run, for a closing line.

    The launcher takes the virtual robot's ``on_reset`` for itself, whatever ``assemble`` set there: a
    reset reaches the step as :class:`~rl_hardware.runtime.events.AtStart`.

    Call it from the main thread, where Python delivers signals. A recording chooses MuJoCo's GL
    backend (``MUJOCO_GL``) on Linux, so import MuJoCo after calling it, in ``assemble``, not before.

    Args:
        assemble: Given the robot's hardware and its room (the walls and the start pose), returns
            what to run. It may keep both.
        params: The robot's own drive settings.
        seed: Draws the room and the sensors' noise, as the command line's ``--seed`` does.
        robot_xml: The robot's MJCF model; None for the packaged base.
        show: How to show the run; None for the viewer until it is closed.
        keys: A key script's events (:func:`~rl_hardware.virtual.key_script.parse_key_script`).

    Returns:
        The exit status: 0 for a run that ended, or the reason there was none, said on stderr:
        :data:`NO_DISPLAY_EXIT` (no display, or nothing to render a recording with),
        :data:`MODEL_REFUSED_EXIT`, or :data:`~rl_hardware.cli_args.INTERRUPTED` after a Ctrl-C.

    Raises:
        ValueError: A recording that exists already or whose folder does not, a key after ``show.seconds``, a headless run
            with keys but no ``seconds`` (they can leave the robot driving), or a drive watchdog
            under two of the runner's periods, each before the robot is built; or a headless run with
            neither ``seconds`` nor an ``ended``.
        ImportError: A recording without imageio-ffmpeg.
        SystemExit: Another signal that ends a program, the motors stopped first.
        Exception: What ``assemble`` or the robot's step raised, the motors stopped and the robot and
            the recording closed first.
    """
    show = Show() if show is None else show
    _check_run(params, show, keys)
    if show.windowed and not has_display():
        print(NO_DISPLAY, file=sys.stderr)
        return NO_DISPLAY_EXIT

    @contextlib.contextmanager
    def session() -> Iterator[tuple[SimHardware, Assembly]]:
        from rl_hardware.virtual.hardware import SimHardware

        layout, robot_seed = room(seed, robot_xml)
        with SimHardware.build(
            layout.arena, layout.start, params, robot_xml=robot_xml, seed=robot_seed
        ) as hardware:
            robot = assemble(hardware, layout)
            if show.headless and show.seconds is None and robot.ended is None:
                raise ValueError("A headless run needs seconds, or an Assembly that has an ended.")
            yield hardware, robot

    def drive(stage: Stage, robot: Assembly) -> int:
        step = robot.step
        if show.record is not None:
            step = SonarLines(step, stage.out, list(robot.bundle.range_finders))
        clock = stage.hardware.robot.clock
        keys_end_ns = stage.keys_end_ns
        not_before_ns = 0 if keys_end_ns is None else keys_end_ns + RUN_PARAMS.period_ns

        def ended() -> bool:
            if robot.ended is None or not stage.until_ended or clock.now_ns() < not_before_ns:
                return False
            return robot.ended()

        run_timed(
            step,
            robot.bundle,
            stage.hardware.robot,
            show.seconds,
            params=RUN_PARAMS,
            inbox=stage.inbox,
            running=stage.running,
            until=ended,
        )
        return 0

    return model_refused_or(lambda: run_session(session, show, keys, drive))


def _check_run(params: DriveParams, show: Show, keys: Sequence[KeyEvent]) -> None:
    """Refuse, before anything is built, a run :func:`launch_robot` could not carry out."""
    check_watchdog(params.watchdog_ns, RUN_PARAMS)
    last_ns = max((event.time_ns for event in keys), default=0)
    if show.seconds is not None and last_ns > round(show.seconds * 1e9):
        raise ValueError(f"a key at {last_ns / 1e9:g} s, after the {show.seconds:g} s run.")
    if keys and show.seconds is None and not show.windowed:
        raise ValueError("keys without a window needs seconds: they can leave the robot driving.")
    if show.record is not None:
        path = Path(show.record)
        if taken(path):
            raise ValueError(f"{path} already exists; choose a new file.")
        if not path.parent.is_dir():
            raise ValueError(f"no folder {path.parent} to record {path.name} in.")
        require_imageio_ffmpeg(VIRTUAL_EXTRA)

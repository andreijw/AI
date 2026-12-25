"""``python -m rl_hardware.virtual``: drive the virtual robot from the keyboard in MuJoCo's viewer.

The robot is in a room drawn by seed, as the navigation simulator draws them. It runs on the robot
runtime (:mod:`rl_hardware.runtime`), as a robot would: a step on the virtual robot's hardware
(:class:`~rl_hardware.virtual.hardware.SimHardware`), run every 100 ms of virtual time by
:func:`~rl_hardware.runtime.runner.run_virtual` (:func:`run_arbitrated`). The keys are a command
source for the command arbiter (:class:`~rl_hardware.virtual.keys.KeySource` behind
:class:`~rl_hardware.runtime.arbiter.ArbiterStep`), read at the next tick:

- Up / Down: faster / slower (backward below zero);
- Left / Right: turn more to the left / right;
- Enter: halt (zero now; motion keys dropped until resumed); Home: resume, still until a new key;
- End: blink the first LED, while the robot drives on;
- Insert, with ``--explore``: explore again (below).

While the speed or the turn is not zero the keys ask for it every tick, which keeps the drive's
watchdog fed; at zero the arbiter sends ``(0, 0)``. Who has the drive, and every refusal, is printed
as it changes (:class:`ArbiterLines`). These keys are outside the viewer's own shortcuts, but the
viewer still steps a paused simulation on Left and Right. Each tick reads one sonar, in turn, and a
line of their ranges is printed once every sonar has been read (:class:`SonarLines`): every 300 ms
with the packaged robot's three. ``--headless`` runs without a window for ``--seconds`` of virtual
time, as fast as it can. A run ends with the drive halted; one that ends at ``--seconds`` runs the
world on, halted, to ``--seconds``.

``--keys FILE`` presses keys from a key script (:mod:`rl_hardware.virtual.key_script`) at their
times, into the same inbox as the viewer's (:func:`key_poster`); its ``reset`` does what the viewer's
Reset does. ``--record OUT.mp4`` renders the run offscreen to an MP4
instead of opening the viewer (no display needed; :mod:`rl_hardware.virtual.recording`), and
``--demo`` plays the packaged demo script in its room.

``--voice FILE`` speaks a voice script's phrases at their times
(:mod:`rl_hardware.virtual.voice`): voice's listener hears them through the virtual microphone in
the runner's wait, and voice's step is a source at user priority after the keys, so voice wins a
tie in the same tick; a stop halts the drive within its 20 ms frame. What voice did is printed as
the ``listen`` tool prints it. It works with every mode; with ``--explore`` or ``--go-to``,
``--headless`` then needs ``--seconds`` (a script can leave voice's stop holding), and a script that
ends on a stop is noted before the run: only voice's resume lifts it. An error in the wait (the
listener's or the world's, such as a recording that cannot be written) ends the run with it.

``--robot-xml FILE`` drives your robot's model instead of the packaged one, in a room whose start
keeps the model's footprint clear. ``--check-model`` loads the model, prints what the drivers will
find in it (its geometry, each sonar's pins and mount, each LED's pin) and runs nothing. A model that
breaks the contract (:mod:`rl_hardware.virtual.world`) is refused with every problem named and exit
status :data:`MODEL_REFUSED_EXIT`.

``--drive-config ROBOT.toml`` drives with your robot's settings file (:mod:`rl_hardware.drive_config`),
on wheels wired as it says (:func:`~rl_hardware.virtual.robot.believed_wheels`). Its ``[motorplate]``
section is checked but has no effect: the virtual robot has its own motor board. The watchdog is the
file's too, and one under two of the runner's periods (200 ms) is refused
(:func:`~rl_hardware.runtime.runner.check_watchdog`): a tick's sonar reading delays its command.

``--explore`` adds the robot runtime's SLAM session as a second source (:func:`explore`;
:mod:`rl_hardware.virtual.explore`), run by the task executive (:mod:`rl_hardware.runtime.executive`):
SLAM and the frontier explorer map the room from the robot's lidar and wheel encoders and drive to
its frontiers, told the room's start pose and size as a robot is, and SLAM runs on to the run's end,
the keys' driving included. Each task's end is printed as it comes (:class:`ExecutiveLines`); an
exploration that is lost asks for ``(0, 0)`` from then on, as one that completes or times out does.
``--go-to X,Y[,THETA]`` (again for more) adds a leg to that pose on the map SLAM has built, after
exploring, ``--go-to NAME`` one to a ``--place NAME=X,Y[,THETA]``, and ``--go-to start`` one back
to the start pose
(:class:`~rl_hardware.runtime.localize.GoToTask`; :func:`~rl_hardware.runtime.explore.slam_legs`): a
timed-out exploration still runs them, a lost one skips them, and a leg that fails (a place SLAM has
not seen, lost, no path after a rescan turn, out of time) halts the drive and skips the rest, as a
saved map's legs do; the exit status is then :data:`TASK_FAILED_EXIT`. The keys are the user and the explorer
autonomy: the arrows take the drive from the explorer and hand it
back once speed and turn are both back at zero. ``--headless`` and ``--record`` end once the
exploration (with legs, the last leg) has ended and the wheels have stopped (or at ``--seconds``),
and print how it ended; the
viewer stays open on the stopped robot. ``--keys`` presses its keys into the same loop
(``--headless`` then needs ``--seconds``: a script can leave the keys driving; and the run does not
end before the tick after the script's last key); the demo script
(``--demo``) is refused, and so is a drive config whose watchdog is under the explorer's own floor,
200 ms (:data:`~rl_hardware.runtime.navigation.MIN_WATCHDOG_NS`).

**Reset and Insert.** With ``--explore`` the viewer's Reset (or a key script's ``reset``) is posted
to the run as :class:`~rl_hardware.runtime.events.AtStart` (:func:`reset_poster`, from
:attr:`VirtualRobot.on_reset <rl_hardware.virtual.robot.VirtualRobot.on_reset>`): the SLAM session
re-anchors at the start pose and the exploration or leg running goes on from there, and once the
list has ended an exploration is added (:func:`~rl_hardware.runtime.explore.exploring_events`).
Insert (``explore`` in a key script) is posted as
:class:`~rl_hardware.runtime.events.ExploreAgain`: an exploration is added, after the rest; while
one is running or waiting it is refused, and the refusal printed (``explore refused exploring
again: ...``). After the run, how the latest exploration ended is printed.

**Tasks by voice.** With ``--explore`` or ``--map``, ``--voice``'s task phrases are commands
(:mod:`rl_hardware.voice.intents`): "robot go to <place>", "robot go home" (the start pose) and,
with ``--explore``, "robot explore" each replace the running task, the rest of the list following
(:func:`~rl_hardware.virtual.voice.voice_tasks`; :meth:`Executive.replace
<rl_hardware.runtime.executive.Executive.replace>`); "robot explore" while an exploration runs or
waits, and on ``--map``, is refused with its line. The places voice may name are the ``--place``
places given by position, or the saved map's; a ``--place`` voice cannot take ("stop sign",
"kitchen 2", "home") is refused before the robot starts, a saved map's left out with a note
(:func:`_voice_settings`). The run does not end before the tick after the voice script's last
phrase is acted on, as for a key script's last key. The closing line is the last go-to that started,
voice's or the command line's, and the exit status is 0 when every go-to not replaced reached its
place (:func:`route_status`).

``--explore --save-map FILE.npz`` saves the map SLAM built, in the room's box, once the exploration
has stopped (:func:`~rl_hardware.runtime.explore.save_exploration_map`; a later session loads it with
:meth:`rl_navigation.mapping.saved_map.SavedMap.load`). It saves nothing when SLAM lost the robot,
says why and exits with :data:`MAP_NOT_SAVED_EXIT`, and saves nothing when interrupted. An existing
file, a missing folder and a ``.partial`` file left by a save that did not finish are refused
before the robot starts. ``--place NAME=here`` (SLAM's estimate as the map is saved) or ``--place
NAME=X,Y[,THETA]`` saves named places with it (:func:`~rl_hardware.runtime.explore.parse_place`;
``start`` is reserved); a place a later session could not go to is refused at the save, with the
reason, and nothing is written (:data:`MAP_NOT_SAVED_EXIT`). A place given by position needs no
``--save-map``: ``--go-to NAME`` and voice go to it in the run; ``NAME=here`` needs it, and is no
leg (it is known only at the save).

``--map FILE.npz --go-to NAME`` loads a saved map and goes to one of its places, in a session of
its own; ``--go-to`` given again makes a route, visited in order on the one localize session
(:class:`~rl_hardware.runtime.localize.MapSession`; :mod:`rl_hardware.virtual.localize`). The
executive runs one leg a place (:class:`~rl_hardware.runtime.localize.GoToTask`) and is a source at
autonomy's priority after the keys, so the keys outrank it and Enter halts it: a stop pauses the
leg and its timeout, and the resume carries on. It localizes on the map from the room's start pose
(moved by ``--start-error DX,DY,DTHETA``, to see a wrong start refused), then drives to each place.
Each leg's end is printed as it comes (:class:`ExecutiveLines`), and after the run how the last leg
run ended. A run on a map saved with another seed prints a note. A route with a place the map
refuses is refused before the robot moves; a start the filter cannot draw particles around ends it
too. A leg that is lost, finds no path or runs out of time halts the drive, held as the go-to's
stop (Home or voice's resume lifts it), and skips the rest; each of these, and a route the run cut
short, exits with :data:`TASK_FAILED_EXIT`, and a route whose every place was reached with 0.
``--headless`` and ``--record`` end once the route has ended and the wheels have stopped (or at
``--seconds``).

``--follow --person X,Y [--person X,Y ...]`` puts a simulated person in the room, standing at the
first waypoint until 2 s after the follow starts and then walking them in order at
``--person-speed`` (0.25 m/s), and has the robot follow it on a camera (:mod:`rl_hardware.virtual.person`;
:class:`~rl_hardware.virtual.sensors.VirtualPersonSensor`): the executive runs a
:class:`~rl_hardware.runtime.follow.FollowTask` over a
:class:`~rl_hardware.runtime.follow.FollowingStep`, as autonomy after the keys
(:func:`_follow_task`), over a body that stands, or with ``--explore`` as the list's last task over
the SLAM session. A route the person cannot walk in the room is refused before the robot starts,
with :data:`TASK_FAILED_EXIT`, and so is a drive too slow for the follow. The follow ends when the
person is lost, was never seen or the camera stops, the robot standing and the list going on; the
exit status is 0 however it ended. After the run the closing line says how far the person kept from
the robot (:class:`~rl_hardware.virtual.person.PersonWatch`). ``--follow`` is refused with ``--map``
and ``--demo``.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import numpy as np

from rl_hardware.cli_args import INTERRUPTED
from rl_hardware.drive_config import load_drive_config
from rl_hardware.led import Pattern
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
from rl_hardware.runtime.arbiter import Arbiter, ArbiterStep, Priority, decision_line
from rl_hardware.runtime.events import AtStart, ExploreAgain
from rl_hardware.runtime.executive import Executive, Refusal, refusal_line, task_line
from rl_hardware.runtime.follow import FollowParams
from rl_hardware.virtual.hardware import SimHardware
from rl_hardware.virtual.key_script import (
    DEMO_SECONDS,
    DEMO_SEED,
    EXPLORE_KEY,
    KEYS,  # noqa: F401  (the viewer's key codes, as cli.KEYS)
    KeyEvent,
    demo_script,
    parse_key_script,
    play_keys,
)
from rl_hardware.virtual.keys import KeySource, KeyTarget
from rl_hardware.virtual.robot import VirtualRobot, default_params
from rl_hardware.virtual.world import WHEELS, RobotModelError, build_world, robot_geometry
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.layouts import Layout, LayoutParams, generate_layout
from rl_navigation.video import VideoWriter, require_imageio_ffmpeg, taken

if TYPE_CHECKING:
    import mujoco
    from numpy.typing import ArrayLike

    from rl_hardware.fake_gpio import VirtualClock
    from rl_hardware.runtime.executive import EventTask, Order, Task, TaskReport
    from rl_hardware.runtime.explore import Exploration
    from rl_hardware.runtime.follow import FollowingStep
    from rl_hardware.runtime.localize import (  # the go-to step's: mapping stays its own
        GoToTask,
        MapSession,
        SavedMap,
    )
    from rl_hardware.virtual.person import PersonWatch
    from rl_hardware.virtual.voice import Phrase, Speaking  # loads voice: only with --voice
    from rl_hardware.voice.settings import VoiceSettings

FRAME_NS = 16_666_667  # 60 frames a second
MODEL_REFUSED_EXIT = 3  # not 2: argparse exits with 2 on a usage error
MAP_NOT_SAVED_EXIT = 4  # --save-map: the run ended but its map was not saved
TASK_FAILED_EXIT = 5  # --go-to: a place refused, a leg lost, without a path, timed out or cut short
#: Why voice's "robot explore" is refused on a saved map.
NO_SLAM = "no SLAM session: explore needs --explore"
SAVE_MAP_SOURCE = "python -m rl_hardware.virtual --explore"
BLINK = Pattern.blink(5.0, repeat=2)
#: The runner's settings for every run of the command line: its 100 ms tick, which the drive's
#: watchdog is checked against too.
RUN_PARAMS = RunParams()


class Lines(Protocol):
    """Where :func:`run_arbitrated` prints its lines: a text stream, or anything ``print`` can write
    to."""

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


class ArbiterLines:
    """A robot step that writes the arbiter's decisions to ``out`` after ``step``, one line each, as
    they are made (:meth:`~rl_hardware.runtime.arbiter.Arbiter.decisions`).

    Args:
        step: The step that drives.
        arbiter: Whose decisions are written.
        out: Where the lines go.
    """

    def __init__(self, step: RobotStep, arbiter: Arbiter, out: Lines) -> None:
        self._step = step
        self._arbiter = arbiter
        self._out = out

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """``step``'s outputs, after writing the decisions it made."""
        outputs = self._step.step(now_ns, sensors)
        for decision in self._arbiter.decisions():
            print(decision_line(decision), file=self._out)
        return outputs


class ExecutiveLines:
    """A robot step that steps ``executive`` and writes each task's end and each refused task to
    ``out`` as they come (:func:`~rl_hardware.runtime.executive.task_line`,
    :func:`~rl_hardware.runtime.executive.refusal_line`, under the arbiter source's name
    ``source``).

    Args:
        executive: The executive, stepped as this step.
        source: Its name among the arbiter's sources.
        out: Where the lines go.
    """

    def __init__(self, executive: Executive, source: str, out: Lines) -> None:
        self.executive = executive
        self._source = source
        self._out = out

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """The executive's outputs, after writing the ends it reported."""
        outputs = self.executive.step(now_ns, sensors)
        self._write()
        return outputs

    def finish(self, now_ns: int) -> None:
        """The run has ended: report what it cut short (:meth:`Executive.finish`) and write it."""
        self.executive.finish(now_ns)
        self._write()

    def _write(self) -> None:
        for record in self.executive.reports():
            if isinstance(record, Refusal):
                print(refusal_line(self._source, record), file=self._out)
            else:
                print(task_line(self._source, record), file=self._out)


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


Sources = Mapping[str, tuple[Priority, RobotStep]]


def arbitrated_sources(
    keys: RobotStep, voice: RobotStep | None, sources: Sources | None
) -> dict[str, tuple[Priority, RobotStep]]:
    """The arbiter's sources in their order: ``"keys"`` at user priority, then ``"voice"`` at user
    priority when given, then ``sources`` in the order given. At equal priority the later in the
    order takes the drive when both start asking or change on one tick, so voice wins such a tie
    with the keys, and on one light name the later source's request wins the tick.

    Raises:
        ValueError: A source of ``sources`` named ``"keys"`` or ``"voice"``.
    """
    given = _untaken(sources)
    voiced = {} if voice is None else {"voice": (Priority.USER, voice)}
    return {"keys": (Priority.USER, keys), **voiced, **given}


def _untaken(sources: Sources | None) -> dict[str, tuple[Priority, RobotStep]]:
    """``sources`` as a dict, refusing a source named ``"keys"`` or ``"voice"``."""
    given = dict(sources or {})
    for name, whose in (("keys", "the viewer's keys'"), ("voice", "the voice script's")):
        if name in given:
            raise ValueError(f"{name!r} is {whose} name; name the source otherwise.")
    return given


def run_arbitrated(
    hardware: SimHardware,
    seconds: float | None,
    *,
    sources: Mapping[str, tuple[Priority, RobotStep]] | None = None,
    params: RunParams | None = None,
    inbox: Inbox | None = None,
    running: Callable[[], bool] = lambda: True,
    out: Lines | None = None,
    decisions: Lines | None = None,
    until: Callable[[], bool] | None = None,
    voice: Speaking | None = None,
) -> RunReport:
    """Run the keys, voice and ``sources`` on ``hardware`` through the command arbiter, with
    :func:`~rl_hardware.runtime.runner.run_virtual`, for ``seconds`` of virtual time (None: no limit)
    while ``running()`` and until ``until()``.

    The arbiter's sources are ``"keys"`` first, at user priority
    (:class:`~rl_hardware.virtual.keys.KeySource` reading the key codes posted to ``inbox``, its speed
    stopping at the drive's ``max_wheel_speed``, End blinking the robot's first LED with
    :data:`BLINK`), then with ``voice`` (:func:`~rl_hardware.virtual.voice.speaking`) ``"voice"`` at
    user priority, listening in the runner's wait on ``voice``'s inbox, then ``sources``,
    ``{name: (priority, step)}``, in the order given (:func:`arbitrated_sources`). With ``out``, the
    sonar lines (:class:`SonarLines`) are written to it, and voice's lines
    (:class:`~rl_hardware.virtual.voice.VoiceLines`), then the arbiter's decisions
    (:class:`ArbiterLines`), to ``decisions``, or to ``out`` when it is None.

    The run ends with the drive halted. One that ends at ``seconds`` (not by ``running()`` or
    ``until()``) runs the world on, halted, to ``seconds``: the runner's last tick is due before it,
    and a recording's frames must reach it.

    Raises:
        ValueError: A source named ``"keys"`` or ``"voice"``, or an ``inbox`` other than
            ``voice``'s; a source's name is refused before ``hardware`` is used.
    """
    sources = _untaken(sources)
    bundle, robot = hardware.bundle, hardware.robot
    keys = KeySource(
        KeyTarget(max_v=robot.params.max_wheel_speed), BLINK, next(iter(bundle.lights), None)
    )
    arbitrated = ArbiterStep(
        arbitrated_sources(keys, None if voice is None else voice.source, sources)
    )
    step: RobotStep = arbitrated
    decisions = out if decisions is None else decisions
    world: VirtualWorld = robot
    if voice is not None:
        from rl_hardware.virtual.voice import VoiceLines

        if inbox is not None and inbox is not voice.inbox:
            raise ValueError("Voice posts to its own inbox: give that one, or none.")
        inbox, world = voice.inbox, voice.world
        if decisions is not None:
            step = VoiceLines(step, voice.source, decisions)
    if decisions is not None:
        step = ArbiterLines(step, arbitrated.arbiter, decisions)
    if out is not None:
        step = SonarLines(step, out, list(bundle.range_finders))

    ended_early = False

    def over() -> bool:
        nonlocal ended_early
        ended_early = not running() or (until is not None and until())
        return ended_early

    start = robot.clock.now_ns()
    max_ns = None if seconds is None else round(seconds * 1e9)
    report = run_virtual(step, bundle, world, params, inbox=inbox, until=over, max_ns=max_ns)
    if max_ns is not None and not ended_early:  # ended at the time limit, as the runner saw it
        rest = start + max_ns - robot.clock.now_ns()
        if rest > 0:
            robot.advance(rest)
    return report


def explore(
    hardware: SimHardware,
    step: Exploration,
    seconds: float | None,
    *,
    params: RunParams | None = None,
    inbox: Inbox | None = None,
    running: Callable[[], bool] = lambda: True,
    out: Lines | None = None,
    decisions: Lines | None = None,
    until_done: bool = True,
) -> RunReport:
    """Run the exploration ``step`` on ``hardware`` as ``--explore`` does, without voice:
    :func:`run_arbitrated` with the step as autonomy, after the keys, for ``seconds`` of virtual time
    (None: no limit) while ``running()``. ``until_done`` ends the run once the exploration has ended
    and the wheels have stopped (:func:`~rl_hardware.virtual.explore.finished`). The step runs as the
    executive's one task (:func:`_exploring`), whose end is written to ``decisions`` (or ``out``).
    """
    sources, done, _ = _exploring(hardware, step, until_done, decisions or out)
    return run_arbitrated(
        hardware,
        seconds,
        sources=sources,
        params=params,
        inbox=inbox,
        running=running,
        out=out,
        decisions=decisions,
        until=done,
    )


def _exploring(
    hardware: SimHardware,
    step: Exploration,
    until_done: bool,
    out: Lines | None,
    legs: Sequence[Task] = (),
    voice: Mapping[str, ArrayLike] | None = None,
    body: RobotStep | None = None,
) -> tuple[Sources, Callable[[], bool], ExecutiveLines | None]:
    """``--explore``'s sources (the executive running the exploration,
    :class:`~rl_hardware.runtime.explore.ExploreTask`, then ``legs``, as autonomy, with the
    explorations a Reset or Insert adds and, given ``voice``'s places, the tasks voice asks for:
    :func:`_voice_events`), its end (the list ended and the wheels stopped, with ``until_done``)
    and, with ``out``, the lines each task's end is written with. A failed exploration does not
    halt: it asks for ``(0, 0)``, as an ended one does; a failed leg halts. The executive steps
    ``body`` when given (the follow's step over the session, ``--follow``), else the session."""
    from rl_hardware.runtime.explore import (
        ExploreTask,
        SlamSession,
        explore_order,
        exploring_events,
        slam_leg,
    )
    from rl_hardware.virtual.explore import finished

    events: dict[type, EventTask] = {}
    if isinstance(step, SlamSession):
        events.update(exploring_events(step))
        if voice is not None:
            events.update(
                _voice_events(voice, partial(slam_leg, step), partial(explore_order, step))
            )
    elif voice is not None:
        raise TypeError("voice's tasks need the SLAM session")
    executive = Executive(
        step if body is None else body, [ExploreTask(step), *legs], event_tasks=events
    )
    lines = None if out is None else ExecutiveLines(executive, "explore", out)

    def done() -> bool:
        return until_done and finished(executive, hardware.robot.drive)

    source: RobotStep = executive if lines is None else lines
    return {"explore": (Priority.AUTONOMY, source)}, done, lines


def _voice_events(
    places: Mapping[str, ArrayLike],
    leg: Callable[[str, ArrayLike], Task],
    explore: Callable[[tuple[Task, ...]], Order],
) -> dict[type, EventTask]:
    """The executive's function for what voice hears
    (:func:`~rl_hardware.virtual.voice.voice_tasks`): "robot go to <place>" and "robot go home"
    replace the running task with ``leg(name, place)`` to the place in ``places`` (the start pose
    under :data:`~rl_hardware.voice.intents.HOME`), and "robot explore" is ``explore(remaining)``."""
    from rl_hardware.runtime.localize import go_to_order
    from rl_hardware.virtual.voice import voice_tasks
    from rl_hardware.voice.events import Heard

    return {Heard: voice_tasks(partial(go_to_order, places, leg=leg), explore)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m rl_hardware.virtual",
        description="Drive the virtual robot from the keyboard in MuJoCo's viewer.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="draws the room and the sonars' noise (default 0)"
    )
    parser.add_argument(
        "--robot-xml", help="your robot's MJCF model (the contract: rl_hardware.virtual.world)"
    )
    parser.add_argument(
        "--drive-config",
        type=Path,
        metavar="ROBOT.toml",
        help="your robot's drive settings (rl_hardware.drive_config), [motorplate] ignored "
        "(default: built-in settings with the model's wheel base)",
    )
    parser.add_argument(
        "--check-model",
        action="store_true",
        help="print the model's geometry, sonars and LEDs, or every problem with it, and exit",
    )
    parser.add_argument("--headless", action="store_true", help="no window; run --seconds and exit")
    parser.add_argument(
        "--seconds",
        type=_positive,
        default=None,
        help="virtual seconds to run (default: until closed)",
    )
    script = parser.add_mutually_exclusive_group()
    script.add_argument("--keys", type=Path, help="a key script to press keys at set times")
    script.add_argument(
        "--demo",
        action="store_true",
        help=f"play the packaged demo key script (seed {DEMO_SEED}, {DEMO_SECONDS:g} s unless given)",
    )
    parser.add_argument(
        "--voice",
        type=Path,
        metavar="FILE",
        help="a voice script: phrases heard at set times, through voice's listener and step at "
        "user priority after the keys (rl_hardware.virtual.voice); with --explore or --map, "
        '"robot go to NAME", "robot go home" and "robot explore" replace the running task',
    )
    parser.add_argument(
        "--explore",
        action="store_true",
        help="explore the room on the lidar: SLAM and the frontier explorer drive, the arrow keys "
        "take over until both are back at zero, Reset re-anchors SLAM at the start and Insert "
        "explores again; --headless runs until the exploration (or its last --go-to leg) ends "
        "unless --seconds is given (which it needs with --keys)",
    )
    parser.add_argument(
        "--record", type=Path, metavar="OUT.mp4", help="render to a new MP4 instead of the viewer"
    )
    parser.add_argument(
        "--save-map",
        type=Path,
        metavar="FILE.npz",
        help="with --explore: save the map SLAM built to a new file once the exploration stops "
        "(not when SLAM lost the robot)",
    )
    parser.add_argument(
        "--place",
        action="append",
        default=[],
        metavar="NAME=X,Y[,THETA]",
        help="with --explore: a named place at X,Y (metres; THETA radians, default 0), for "
        "--go-to NAME and voice, saved with --save-map; or NAME=here (needs --save-map), where "
        "SLAM has the robot when the map is saved; repeatable",
    )
    parser.add_argument(
        "--map",
        type=Path,
        metavar="FILE.npz",
        help="localize on a map saved by --save-map and drive to a place on it (needs --go-to)",
    )
    parser.add_argument(
        "--go-to",
        action="append",
        metavar="PLACE",
        help="with --map: the place NAME to go to; with --explore: X,Y[,THETA], start or a "
        "--place NAME, gone to after exploring; again for a route, visited in order",
    )
    parser.add_argument(
        "--start-error",
        type=_start_error,
        default=None,
        metavar="DX,DY,DTHETA",
        help="with --map: tell the robot it starts this far (metres, radians) from the room's start",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="follow a simulated person (--person) on the robot's camera, alone or after "
        "--explore's tasks; the run's tasks end when the person is lost",
    )
    parser.add_argument(
        "--person",
        action="append",
        default=[],
        type=_waypoint,
        metavar="X,Y",
        help="with --follow: a waypoint of the person's walk (metres); again for a route, walked "
        "in order from 2 s after the follow starts; one for a person who stands",
    )
    parser.add_argument(
        "--person-speed",
        type=_positive,
        default=None,
        metavar="M/S",
        help="with --follow: the person's walking speed (default 0.25)",
    )
    parser.add_argument("--fps", type=_positive, default=30.0, help="--record's frames per second")
    parser.add_argument(
        "--size", type=_size, default=(1280, 720), metavar="WxH", help="--record's frame size"
    )
    return parser


def _start_error(text: str) -> tuple[float, float, float]:
    """``--start-error``: three finite numbers."""
    parts = text.split(",")
    try:
        numbers = tuple(float(part) for part in parts)
    except ValueError:
        numbers = ()
    if len(numbers) != 3:
        raise argparse.ArgumentTypeError(f"DX,DY,DTHETA: three numbers, got {text!r}")
    if not all(math.isfinite(number) for number in numbers):
        raise argparse.ArgumentTypeError(f"DX,DY,DTHETA must be finite, got {text!r}")
    dx, dy, dtheta = numbers
    return dx, dy, dtheta


def _waypoint(text: str) -> tuple[float, float]:
    """``--person``: two finite numbers."""
    try:
        numbers = tuple(float(part) for part in text.split(","))
    except ValueError:
        numbers = ()
    if len(numbers) != 2 or not all(math.isfinite(number) for number in numbers):
        raise argparse.ArgumentTypeError(
            f"expected X,Y in metres, two finite numbers, not {text!r}"
        )
    x, y = numbers
    return x, y


MIN_FRAME_SIDE = 64  # pixels: room for the map inset (a third of the shorter side) and its margins


def _size(text: str) -> tuple[int, int]:
    """``--size``: even sides (H.264 in yuv420p needs them; an odd one would be padded), each at
    least :data:`MIN_FRAME_SIDE`."""
    width, _, height = text.lower().partition("x")
    if not (width.isdigit() and height.isdigit()):
        raise argparse.ArgumentTypeError(
            f"expected WIDTHxHEIGHT in pixels, such as 1280x720, not {text!r}"
        )
    sides = int(width), int(height)
    if min(sides) < MIN_FRAME_SIDE or any(side % 2 for side in sides):
        raise argparse.ArgumentTypeError(
            f"{text!r}: both sides must be even and at least {MIN_FRAME_SIDE} pixels"
        )
    return sides


def _positive(text: str) -> float:
    """``--seconds`` and ``--fps``: a positive finite number."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"expected a positive finite number, not {text!r}")
    return value


FOLLOW_DISTANCE = 1.2  # metres from the robot
FOLLOW_ELEVATION = -35.0  # degrees: looking down at it


def follow(camera: mujoco.MjvCamera, model: mujoco.MjModel) -> None:
    """Point the viewer's ``camera`` at the robot's base and keep it there as it drives (the mouse
    still orbits and zooms)."""
    import mujoco

    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = model.body("base").id
    camera.distance = FOLLOW_DISTANCE
    camera.elevation = FOLLOW_ELEVATION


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


def _has_display() -> bool:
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


def _events(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[KeyEvent]:
    """The key script's events (none without one), checked against ``--seconds``."""
    if args.demo:
        source, text = "the demo script", demo_script()
    elif args.keys is not None:
        source, text = str(args.keys), _script_text(parser, "--keys", args.keys)
    else:
        return []
    try:
        events = parse_key_script(text)
    except ValueError as error:
        parser.error(f"{source}: {error}")
    if events:
        _in_the_run(parser, f"{source}: a key", events[-1].time_ns, args.seconds)
    return events


def _voice_script(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[Phrase] | None:
    """``--voice``'s phrases (None without it), checked against ``--seconds``: the last must be
    acted on by the run's last tick, which is due before ``--seconds`` (the world runs on to it
    without voice)."""
    if args.voice is None:
        return None
    from rl_hardware.virtual.voice import acting_tick_ns, parse_voice_script

    source = str(args.voice)
    try:
        phrases = parse_voice_script(_script_text(parser, "--voice", args.voice))
    except ValueError as error:
        parser.error(f"{source}: {error}")
    if phrases and args.seconds is not None:
        last_ns = phrases[-1].transcript.timestamp_ns
        _in_the_run(parser, f"{source}: a phrase", last_ns, args.seconds)
        period_ns = RUN_PARAMS.period_ns
        last_tick_ns = (round(args.seconds * 1e9) - 1) // period_ns * period_ns
        acted_ns = acting_tick_ns(last_ns, period_ns)
        if acted_ns > last_tick_ns:
            parser.error(
                f"{source}: a phrase at {last_ns / 1e9:g} s is acted on at {acted_ns / 1e9:g} s, "
                f"after the run's last tick at {last_tick_ns / 1e9:g} s."
            )
    return phrases


def _script_text(parser: argparse.ArgumentParser, flag: str, path: Path) -> str:
    """A script's text, or the reason it cannot be read."""
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        parser.error(f"{flag} {path}: {error.strerror}.")
    except UnicodeDecodeError:
        parser.error(f"{flag} {path}: not UTF-8 text.")


def _in_the_run(
    parser: argparse.ArgumentParser, what: str, time_ns: int, seconds: float | None
) -> None:
    """Refuse a script's last line after ``--seconds``."""
    if seconds is not None and time_ns > round(seconds * 1e9):
        parser.error(f"{what} at {time_ns / 1e9:g} s, after the {seconds:g} s run.")


def _stop_note(phrases: Sequence[Phrase], settings: VoiceSettings | None = None) -> str | None:
    """The note for a voice script that leaves voice's stop holding; None for one that does not."""
    from rl_hardware.virtual.voice import ends_on_a_stop

    held_ns = ends_on_a_stop(phrases, RUN_PARAMS.period_ns, settings)
    if held_ns is None:
        return None
    return (
        f"note: the voice script ends on a stop at {held_ns / 1e9:g} s; only voice's resume lifts "
        "it, so the keys cannot."
    )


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


def _fixed(value: float, digits: int) -> str:
    """``value`` to ``digits`` decimals, never ``-0.000``."""
    return f"{round(value, digits) + 0.0:.{digits}f}"


def check_model(robot_xml: str | Path | None, out: Lines) -> None:
    """Print to ``out`` what the drivers will find in a robot model: the drive's geometry, each
    sonar's trigger and echo offsets and its mount in the base's frame, each LED's offset; and a
    note, not a refusal, on wheel joints without armature, whose wheels slip.

    The model is also given seed 0's room, as a run would be, so a model too big for the room is
    refused here too.

    Raises:
        RobotModelError: The model does not load, breaks the contract, or is too big for the room.
    """
    room(0, robot_xml)
    with VirtualRobot(CHECK_ROOM, (0.0, 0.0, 0.0), robot_xml=robot_xml) as robot:
        geometry = robot.geometry
        left, right = geometry.wheel_scale
        source = "the packaged robot.xml" if robot_xml is None else str(robot_xml)
        print(f"robot model: {source}", file=out)
        print(
            f"wheel radius {geometry.wheel_radius:.4f} m, wheel base {geometry.wheel_base:.4f} m, "
            f"wheel scale left {left:+g}, right {right:+g}",
            file=out,
        )
        print(f"footprint radius {geometry.footprint_radius:.4f} m", file=out)
        print("sonars (fake chip offsets; mount in the base's frame):", file=out)
        for name, (trigger, echo) in robot.sonar_pins.items():
            origin, heading = robot.sonar_pose(name)
            print(
                f"  {name}: trigger {trigger}, echo {echo}, at ({_fixed(origin[0], 3)}, "
                f"{_fixed(origin[1], 3)}) m facing {_fixed(math.degrees(heading), 1)} degrees",
                file=out,
            )
        print("LEDs (fake chip offsets):", file=out)
        for name, pin in robot.led_pins.items():
            print(f"  {name}: pin {pin}", file=out)
        bare = [wheel for wheel in WHEELS if robot.model.joint(wheel).armature[0] == 0.0]
        if bare:
            print(
                f"note: no armature on {' and '.join(bare)}: the wheels may slip on the floor as the "
                "drive ramps or reverses",
                file=out,
            )
        print("the model follows the contract.", file=out)


class _Exploring(NamedTuple):
    """``--explore``'s parts: the exploration, where to save its map (``--save-map``) with which
    places (``--place``), and the poses to go to after it (``--go-to``), by name."""

    exploration: Exploration
    save_map: Path | None = None
    seed: int = 0
    places: Mapping[str, tuple[float, float, float] | str] | None = None
    legs: Sequence[tuple[str, tuple[float, float, float]]] = ()
    follow: bool = False  # --follow: follow the person after the rest


class _Following(NamedTuple):
    """``--follow`` alone: the follow's settings."""

    params: FollowParams


class CannotStartError(Exception):
    """A task that cannot start on the robot as it was built: the command line says why and exits
    with :data:`TASK_FAILED_EXIT`."""


class _GoingTo(NamedTuple):
    """``--map``'s parts: the localize session, a leg for each place, why the map refuses the
    route (None when it does not), and every place voice may ask for, the start pose the robot is
    told under :data:`~rl_hardware.voice.intents.HOME` among them."""

    session: MapSession
    tasks: list[GoToTask]
    refusal: str | None
    places: Mapping[str, ArrayLike]


@contextlib.contextmanager
def _session(
    args: argparse.Namespace,
) -> Iterator[tuple[SimHardware, _Exploring | _GoingTo | _Following | None]]:
    """The robot's hardware the arguments ask for, in the room its seed draws, and with
    ``--explore`` its exploring parts, with ``--map`` its go-to parts (each imported only then:
    SLAM, MCL and the planner), with ``--follow`` alone its follow's, closed together. A session on
    a saved map draws the robot's noise from its own stream
    (:func:`~rl_hardware.virtual.localize.localize_stream`), and a person's camera from another
    (:func:`~rl_hardware.virtual.person.person_stream`).

    Raises:
        CannotStartError: The person's route crosses the room's obstacles, or the drive is too
            slow for the follow; a go-to that cannot start.
    """
    layout, robot_seed = room(args.seed, args.robot_xml)
    if args.drive_config is None:
        params = default_params(robot_geometry(build_world(CHECK_ROOM, args.robot_xml)))
    else:
        params = args.drive_config.params
    if args.map is not None:
        from rl_hardware.virtual import localize

        robot_seed = localize.localize_stream(args.seed)
    person, person_seed = None, None
    if args.follow:
        from rl_hardware.virtual.person import (
            DEFAULT_SPEED,
            WalkingPerson,
            person_stream,
            route_problem,
        )

        speed = DEFAULT_SPEED if args.person_speed is None else args.person_speed
        person = WalkingPerson(args.person, speed, start_ns=None)  # the follow's start sets it
        person_seed = person_stream(args.seed)  # beside the room's streams, not the robot's
        problem = route_problem(person, layout.arena)
        if problem is not None:
            raise CannotStartError(f"cannot follow: {problem} in the room of seed {args.seed}")
        try:
            FollowParams().check_drive(params)
        except ValueError as error:
            raise CannotStartError(f"cannot follow on this drive: {error}") from error
    with SimHardware.build(
        layout.arena,
        layout.start,
        params,
        robot_xml=args.robot_xml,
        seed=robot_seed,
        person=person,
        person_seed=person_seed,
    ) as hardware:
        if args.map is not None:
            places = [(name, args.saved_map.places[name]) for name in args.go_to]
            told = np.asarray(layout.start, dtype=float) + np.asarray(args.start_error or (0, 0, 0))
            try:
                session, tasks = localize.going_to(hardware, args.saved_map, places, told)
            except (
                ValueError
            ) as error:  # the filter's (no room for its particles there), or another
                raise CannotStartError(
                    f"cannot start the go-to to {', '.join(args.go_to)}: {error}"
                ) from error
            refusal = localize.route_refusal(session, places)
            from rl_hardware.voice.intents import HOME

            every = {**args.saved_map.places, HOME: told}
            yield hardware, _GoingTo(session, tasks, refusal, every)
            return
        if not args.explore:
            yield hardware, _Following(FollowParams()) if args.follow else None
            return
        from rl_hardware.virtual import explore as explore_module

        exploration = explore_module.exploring_session(hardware, layout.start, layout.arena)
        x, y, theta = (float(value) for value in layout.start)
        legs = [(name, (x, y, theta) if pose == "start" else pose) for name, pose in args.legs]
        yield (
            hardware,
            _Exploring(exploration, args.save_map, args.seed, args.place, legs, args.follow),
        )


class _Task(NamedTuple):
    """What a mode runs after the keys and voice: its sources, when it ends, whether it runs at
    all, and what it prints after the run, returning the exit status."""

    sources: Sources | None
    until: Callable[[], bool] | None
    after: Callable[[], int]
    runs: bool = True


def _drive(
    hardware: SimHardware,
    exploring: _Exploring | _GoingTo | _Following | None,
    seconds: float | None,
    inbox: Inbox,
    out: Lines,
    *,
    running: Callable[[], bool] = lambda: True,
    until_done: bool = True,
    voice: Sequence[Phrase] | None = None,
    voice_settings: VoiceSettings | None = None,
    scripts_end_ns: int | None = None,
) -> int:
    """Drive from the keys, explore (:func:`_explore_task`) or go to a place
    (:func:`_go_to_task`), with ``voice``'s phrases when given
    (:func:`~rl_hardware.virtual.voice.speaking` with ``voice_settings``, built as the run starts;
    the tasks it asks for go to the executive), in one :func:`run_arbitrated`; print how it ended
    and save its map if asked; returns the exit status. The arbiter's decisions and voice's lines
    go to stdout, not to a recording's sonar caption. ``scripts_end_ns`` is when the key script's
    last event is due or the voice script's last phrase is acted on, the later: a run with a task
    does not end before the tick after it (a Reset, Insert or a task by voice there adds one)."""
    # The places voice may name (_voice_settings); None: no task by voice.
    spoken = None if voice is None or voice_settings is None else voice_settings.places
    if isinstance(exploring, _GoingTo):
        task = _go_to_task(hardware, exploring, until_done, scripts_end_ns, spoken)
    elif isinstance(exploring, _Following):
        task = _follow_task(hardware, exploring.params, until_done, scripts_end_ns)
    elif exploring is None:
        task = _Task(None, None, lambda: 0)
    else:
        task = _explore_task(hardware, exploring, until_done, scripts_end_ns, spoken)
    if task.runs:
        speaking = None
        if voice is not None:
            from rl_hardware.virtual.voice import speaking as speak

            said = [phrase.transcript for phrase in voice]
            light = next(iter(hardware.bundle.lights), None)  # the LED End blinks
            speaking = speak(
                hardware.robot,
                inbox,
                said,
                light=light,
                settings=voice_settings,
                own_sound=hardware.bundle.sound_log.covers,
            )
        run_arbitrated(
            hardware,
            seconds,
            sources=task.sources,
            params=RUN_PARAMS,
            inbox=inbox,
            running=running,
            out=out,
            decisions=sys.stdout,
            until=task.until,
            voice=speaking,
        )
    return task.after()


def _explore_task(
    hardware: SimHardware,
    exploring: _Exploring,
    until_done: bool,
    scripts_end_ns: int | None = None,
    spoken: frozenset[str] | None = None,
) -> _Task:
    """``--explore``: the exploration, then its legs (``--go-to``), as autonomy (:func:`_exploring`),
    with the explorations a Reset or Insert adds and, given the names voice may say (``spoken``,
    ``--place`` places given by position), the tasks voice asks for (to those places, and home);
    after the run, how the latest exploration
    ended and how the last go-to run did (:meth:`_Route.closing`), and its map saved if asked. With
    a go-to the exit status is :func:`route_status` (a map not saved still exits with
    :data:`MAP_NOT_SAVED_EXIT`). The run does not end before the tick after ``scripts_end_ns``
    (when given)."""
    from rl_hardware.runtime.executive import TaskEnd
    from rl_hardware.runtime.explore import ExploreTask, SlamSession, slam_legs

    exploration, save_map, seed, places, poses, follows = exploring
    legs: list[Task] = []
    if poses:
        if not isinstance(exploration, SlamSession):
            raise TypeError("--go-to after exploring needs the SLAM session's map")
        legs = list(slam_legs(exploration, list(poses)))
    voice_places = None
    if spoken is not None:
        from rl_hardware.voice.intents import HOME

        given = {name: (places or {})[name] for name in spoken}
        voice_places = {**given, HOME: exploration.params.start_pose}
    following, watch = None, None
    if follows:
        from rl_hardware.runtime.follow import FollowingStep

        following = FollowingStep(exploration, FollowParams(), hardware.robot.params.odometry)
        legs.append(_follow_and_walk(hardware, following))
    sources, _, lines = _exploring(
        hardware, exploration, until_done, sys.stdout, legs, voice_places, body=following
    )
    assert lines is not None  # written to stdout
    if following is not None:
        sources, watch = _watched(hardware, sources, "explore", following)
    not_before = None if scripts_end_ns is None else scripts_end_ns + RUN_PARAMS.period_ns
    route = _Route(hardware.robot, lines, until_done, not_before)

    def after() -> int:
        now = hardware.robot.clock.now_ns()
        lines.finish(now)
        executive = lines.executive
        ended_as = [(executive.tasks[report.index - 1], report) for report in executive.results]
        explored = [report for task, report in ended_as if isinstance(task, ExploreTask)][-1]
        steps = exploration.steps
        if explored.result.end is TaskEnd.REPLACED:
            print(f"exploration replaced at {explored.ended_ns / 1e9:.1f} s ({steps} steps)")
        elif explored.result.end is TaskEnd.TIMED_OUT and not exploration.ended:  # the backstop
            print(
                f"exploration stopped at {explored.ended_ns / 1e9:.1f} s ({steps} steps): "
                f"{explored.result.reason}"
            )
        else:  # with legs or a script, at its task's end, which can be long before the run's
            ended = explored.ended_ns if legs or scripts_end_ns is not None else now
            print(f"exploration {exploration.status} at {ended / 1e9:.1f} s ({steps} steps)")
        status = route.closing()
        if watch is not None and following is not None:
            print(watch.closing(following.params, _speed(hardware)))
        if save_map is None:
            return status
        return _save_map(exploration, save_map, seed, places) or status

    return _Task(sources, route.done, after)


def _speed(hardware: SimHardware) -> float:
    person = hardware.person
    assert person is not None  # built with --follow
    return person.speed


def _follow_and_walk(hardware: SimHardware, following: FollowingStep) -> Task:
    """The follow task over ``following``, whose start starts ``hardware``'s person walking
    :data:`~rl_hardware.virtual.person.WALK_DELAY_NS` later
    (:class:`~rl_hardware.virtual.person.StartsTheWalk`): the person waits for the follow, however
    long the tasks before it take, and the robot sees it standing first."""
    from rl_hardware.runtime.follow import FollowTask
    from rl_hardware.virtual.person import StartsTheWalk

    person = hardware.person
    assert person is not None  # built with --follow
    return StartsTheWalk(FollowTask(following), person)


def _watched(
    hardware: SimHardware, sources: Sources, name: str, following: FollowingStep
) -> tuple[Sources, PersonWatch]:
    """``sources`` with source ``name`` watched by a
    :class:`~rl_hardware.virtual.person.PersonWatch` of ``hardware``'s person, for the closing
    line."""
    from rl_hardware.virtual.person import PersonWatch

    person = hardware.person
    assert person is not None  # built with --follow
    priority, source = sources[name]
    watch = PersonWatch(source, hardware.robot, person, following)
    return {**sources, name: (priority, watch)}, watch


def _follow_task(
    hardware: SimHardware,
    params: FollowParams,
    until_done: bool,
    scripts_end_ns: int | None = None,
) -> _Task:
    """``--follow`` alone: the executive following the person, as autonomy, over a body that
    stands (:class:`~rl_hardware.runtime.follow.IdleBody`), until the follow has ended and the
    wheels have stopped (with ``until_done``), not before the tick after ``scripts_end_ns`` (when
    given). After the run, how far the person kept from the robot (the simulator's measure,
    :meth:`PersonWatch.closing <rl_hardware.virtual.person.PersonWatch.closing>`). The exit status
    is 0 however the follow ended: losing the person is no failure of the run (the list goes on)."""
    from rl_hardware.runtime.follow import FollowingStep, IdleBody

    robot = hardware.robot
    following = FollowingStep(IdleBody(), params, robot.params.odometry)
    task = _follow_and_walk(hardware, following)
    lines = ExecutiveLines(Executive(following, [task]), "follow", sys.stdout)
    sources, watch = _watched(hardware, {"follow": (Priority.AUTONOMY, lines)}, "follow", following)
    not_before = None if scripts_end_ns is None else scripts_end_ns + RUN_PARAMS.period_ns
    route = _Route(robot, lines, until_done, not_before)

    def after() -> int:
        lines.finish(robot.clock.now_ns())
        print(watch.closing(params, _speed(hardware)))
        return 0

    return _Task(sources, route.done, after)


def route_status(reports: Sequence[TaskReport]) -> int:
    """The exit status of a run whose go-to tasks ended as ``reports``: 0 when every one that was
    not replaced reached its place (a replaced one neither succeeded nor failed: a task asked for
    since took its place), else :data:`TASK_FAILED_EXIT`."""
    from rl_hardware.runtime.executive import TaskEnd

    ends = (TaskEnd.SUCCEEDED, TaskEnd.REPLACED)
    return 0 if all(report.result.end in ends for report in reports) else TASK_FAILED_EXIT


class _Route:
    """When a route's run may end, and its closing line: the executive's list ended and the wheels
    stopped (with ``until_done``), not before ``not_before_ns`` (when given), the robot's true pose
    kept from then for the distance (the keys driving on after it move the robot, not the route's
    end); a list that runs again (a task added) forgets it."""

    def __init__(
        self,
        robot: VirtualRobot,
        lines: ExecutiveLines,
        until_done: bool,
        not_before_ns: int | None = None,
    ) -> None:
        self._robot, self._lines, self._until_done = robot, lines, until_done
        self._not_before_ns = not_before_ns
        self._stopped: list[np.ndarray] = []
        self._at_report: list[np.ndarray] = []  # the true pose on each task report's tick

    def done(self) -> bool:
        from rl_hardware.virtual.explore import finished

        executive = self._lines.executive
        reported = len(executive.results)
        if reported > len(self._at_report):
            pose = self._robot.true_pose()
            self._at_report.extend([pose] * (reported - len(self._at_report)))
        if not executive.ended:
            self._stopped.clear()
        elif not self._stopped and finished(executive, self._robot.drive):
            self._stopped.append(self._robot.true_pose())
        early = self._not_before_ns is not None and self._robot.clock.now_ns() < self._not_before_ns
        return self._until_done and bool(self._stopped) and not early

    def closing(self) -> int:
        """Print how the last go-to task that started ended (a leg of the command line's, or one
        voice asked for), if one did, measured where the robot stood when it ended: where the
        wheels stopped if it was the list's last task, else on its report's tick (a task after it
        moves the robot on); the exit status of every go-to's end (:func:`route_status`), 0 with
        none."""
        from rl_hardware.runtime.localize import GoToTask
        from rl_hardware.virtual.localize import outcome

        executive = self._lines.executive
        results = executive.results
        ran = [(k, executive.tasks[report.index - 1], report) for k, report in enumerate(results)]
        went = [(k, task, report) for k, task, report in ran if isinstance(task, GoToTask)]
        started = [entry for entry in went if entry[2].started_ns is not None]
        if started:
            k, leg, last = started[-1]
            if k == len(results) - 1 and self._stopped:
                true_pose = self._stopped[0]
            elif k < len(self._at_report):
                true_pose = self._at_report[k]
            else:  # reported by the run's end (finish): where the robot is now
                true_pose = self._robot.true_pose()
            line, _ = outcome(leg, last, true_pose)
            print(line)
        return route_status([report for _, _, report in went])


def _go_to_task(
    hardware: SimHardware,
    going: _GoingTo,
    until_done: bool,
    scripts_end_ns: int | None = None,
    spoken: frozenset[str] | None = None,
) -> _Task:
    """``--go-to``: the executive running a leg for each place over the localize session, as
    autonomy, until the route has ended and the wheels have stopped (with ``until_done``), not
    before the tick after ``scripts_end_ns`` (when given); a failed leg halts the drive and skips
    the rest. Given the names voice may say (``spoken``, the map's places it can take), "robot go
    to <place>" and "robot go home" replace the running leg (those places, and the start pose the
    robot was told), and "robot explore" is refused
    (:data:`NO_SLAM`). After the run, how the last go-to run ended (the distance from the place is
    the simulator's, where the wheels stopped). A route with a place the map refuses ends before
    the robot starts: nothing runs. The exit status is :func:`route_status`."""
    from rl_hardware.runtime.executive import Refused
    from rl_hardware.runtime.explore import EXPLORE_AGAIN
    from rl_hardware.runtime.localize import GoToTask
    from rl_hardware.voice.intents import HOME

    session, tasks, refusal, places = going
    if refusal is not None:

        def refused() -> int:
            print(refusal)
            return TASK_FAILED_EXIT

        return _Task(None, None, refused, runs=False)
    robot = hardware.robot
    events = None
    if spoken is not None:
        no_slam = Refused(EXPLORE_AGAIN, NO_SLAM)
        voice_places = {name: place for name, place in places.items() if name in spoken | {HOME}}
        events = _voice_events(voice_places, partial(GoToTask, session), lambda remaining: no_slam)
    lines = ExecutiveLines(Executive(session, tasks, event_tasks=events), "go_to", sys.stdout)
    not_before = None if scripts_end_ns is None else scripts_end_ns + RUN_PARAMS.period_ns
    route = _Route(robot, lines, until_done, not_before)

    def after() -> int:
        lines.finish(robot.clock.now_ns())
        return route.closing()

    return _Task({"go_to": (Priority.AUTONOMY, lines)}, route.done, after)


def _save_map(
    step: Exploration,
    path: Path,
    seed: int,
    places: Mapping[str, tuple[float, float, float] | str] | None = None,
) -> int:
    """``--save-map``: save the exploration's map with its places and say so, or say why not."""
    from rl_hardware.runtime.explore import save_exploration_map

    meta = {
        "source": SAVE_MAP_SOURCE,
        "seed": seed,
        "explorer_status": step.status,
        "steps": step.steps,
    }
    try:
        saved = save_exploration_map(step, path, meta, places)
    except OSError as error:  # FileExistsError among them: made since the start
        saved = str(error)
    if isinstance(saved, str):
        print(f"map not saved to {path}: {saved}", file=sys.stderr)
        return MAP_NOT_SAVED_EXIT
    rows, cols = saved.log_odds.shape
    print(f"map saved to {path} ({rows} x {cols} cells at {saved.resolution:g} m)")
    for name, (x, y, theta) in saved.places.items():
        print(f"place {name} at ({x:.2f}, {y:.2f}) m, heading {theta:.2f} rad")
    return 0


def _record(
    args: argparse.Namespace, events: list[KeyEvent], voice: list[Phrase] | None = None
) -> int:
    """Run ``--seconds`` with the scripted keys and voice, rendering every frame to ``--record``;
    each phrase is a caption from its time, as each key script's line is."""
    from rl_hardware.virtual import recording  # it imports this module's follow

    backend = recording.gl_backend(os.environ, sys.platform)
    if backend is not None:
        os.environ["MUJOCO_GL"] = backend  # before MuJoCo is imported
    with (
        exit_on_signals(),
        _session(args) as (hardware, exploring),
        VideoWriter(args.record, fps=args.fps, extra=VIRTUAL_EXTRA) as writer,
    ):
        robot = hardware.robot
        try:
            recorder = recording.Recorder(
                robot, robot.arena, writer.append, size=args.size, fps=args.fps
            )
        except recording.RenderError as error:
            print(NO_RENDERER.format(error=error), file=sys.stderr)
            return NO_DISPLAY_EXIT
        with recorder:
            inbox = _inbox(robot)
            caption = partial(setattr, recorder, "caption")
            keys_end = play_keys(robot, events, _Posted(inbox, robot.clock), caption)
            scripts_end = _scripts_end(robot.clock.now_ns(), keys_end, voice)
            if voice:
                from rl_hardware.virtual.voice import play_captions

                play_captions(robot.clock, voice, partial(setattr, recorder, "caption"))
            if isinstance(exploring, _Exploring):
                from rl_hardware.runtime.explore import slam_map

                recorder.slam_map = slam_map(exploring.exploration)
            recorder.start(args.seconds)
            status = _drive(
                hardware,
                exploring,
                args.seconds,
                inbox,
                recorder.out,
                voice=voice,
                voice_settings=args.voice_settings,
                scripts_end_ns=scripts_end,
            )
    print(f"wrote {writer.count} frames to {args.record}")
    return status


def main(argv: list[str] | None = None) -> int:
    """Run the virtual robot; returns the exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.check_model:
        given = [
            flag
            for flag, value in (
                ("--headless", args.headless),
                ("--seconds", args.seconds is not None),
                ("--keys", args.keys is not None),
                ("--voice", args.voice is not None),
                ("--demo", args.demo),
                ("--explore", args.explore),
                ("--record", args.record is not None),
                ("--save-map", args.save_map is not None),
                ("--place", bool(args.place)),
                ("--map", args.map is not None),
                ("--go-to", args.go_to is not None),
                ("--start-error", args.start_error is not None),
                ("--seed", args.seed is not None),
                ("--drive-config", args.drive_config is not None),
                ("--follow", args.follow),
                ("--person", bool(args.person)),
                ("--person-speed", args.person_speed is not None),
            )
            if value
        ]
        if given:
            parser.error(f"--check-model runs nothing: drop {', '.join(given)}.")
        return _refused_or(partial(check_model, args.robot_xml, sys.stdout))
    if args.demo:
        args.seed = DEMO_SEED if args.seed is None else args.seed
        args.seconds = DEMO_SECONDS if args.seconds is None else args.seconds
    args.seed = 0 if args.seed is None else args.seed
    if args.explore and args.demo:
        parser.error("argument --demo: not allowed with argument --explore")
    _check_go_to(parser, args)
    _check_follow(parser, args)
    task = (
        "--explore"
        if args.explore
        else "--map"
        if args.map is not None
        else "--follow"
        if args.follow
        else None
    )
    if args.headless and args.seconds is None and task is None:
        parser.error("--headless needs --seconds")
    if args.headless and task is not None and args.keys is not None and args.seconds is None:
        parser.error(
            f"--headless {task} --keys needs --seconds: a key script can leave the keys driving."
        )
    if args.headless and task is not None and args.voice is not None and args.seconds is None:
        parser.error(
            f"--headless {task} --voice needs --seconds: a voice script can leave voice's stop "
            "holding."
        )
    if args.record is not None:
        if args.seconds is None:
            parser.error("--record needs --seconds")
        if taken(args.record):
            parser.error(f"--record {args.record} already exists; choose a new file.")
    if args.save_map is not None:
        if not args.explore:
            parser.error("--save-map needs --explore")
        if args.save_map.suffix.lower() != ".npz":
            parser.error(f"--save-map {args.save_map}: a map file's name must end in .npz")
        if taken(args.save_map):
            parser.error(f"--save-map {args.save_map} already exists; choose a new file.")
        if not args.save_map.parent.is_dir():
            parser.error(f"--save-map {args.save_map}: no folder {args.save_map.parent}.")
        unfinished = args.save_map.with_name(args.save_map.name + ".partial")
        if taken(unfinished):
            parser.error(
                f"--save-map: {unfinished} is left from a save that did not finish; move or delete it."
            )
    events = _events(parser, args)
    voice = _voice_script(parser, args)
    if args.map is not None:
        args.saved_map = _saved_map(parser, args)
    args.voice_settings = None if voice is None else _voice_settings(parser, args)
    if args.drive_config is not None:
        try:
            args.drive_config = load_drive_config(args.drive_config)
        except (ValueError, OSError) as error:
            parser.error(f"--drive-config: {error}")
        if task in ("--explore", "--map"):
            from rl_hardware.runtime import explore as exploring

            try:
                exploring.check_watchdog(args.drive_config.params)
            except ValueError as error:
                parser.error(f"{task} with this --drive-config: {error}")
        try:
            check_watchdog(args.drive_config.params.watchdog_ns, RUN_PARAMS)
        except ValueError as error:
            parser.error(f"--drive-config: {error}")
    if args.record is not None:
        try:
            require_imageio_ffmpeg(VIRTUAL_EXTRA)
        except ImportError as error:
            parser.error(str(error))
    elif not args.headless and not _has_display():
        print(NO_DISPLAY, file=sys.stderr)
        return NO_DISPLAY_EXIT
    note = None if voice is None else _stop_note(voice, args.voice_settings)
    if note is not None:
        print(note)
    return _refused_or(partial(_run, args, events, voice))


def _check_go_to(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """The go-to and place flags' company: ``--map`` with ``--go-to`` and neither ``--explore`` nor
    ``--demo``; ``--place`` with ``--explore``, each well formed (``args.place``), ``NAME=here``
    with ``--save-map``; ``--go-to`` with ``--map`` or ``--explore``, each leg after exploring a
    pose, ``start`` or a ``--place`` given by position (``args.legs``); ``--start-error`` with
    ``--map``."""
    if args.place and not args.explore:
        parser.error("--place needs --explore")
    args.place = _places(parser, args.place)
    for name, place in args.place.items():
        if isinstance(place, str) and args.save_map is None:
            parser.error(
                f"--place {name}={place} needs --save-map: it is where SLAM has the robot when "
                "the map is saved"
            )
    args.legs = []
    if args.map is not None:
        for flag, given in (("--explore", args.explore), ("--demo", args.demo)):
            if given:
                parser.error(f"argument --map: not allowed with argument {flag}")
        if args.go_to is None:
            parser.error("--map needs --go-to: the place to go to")
    elif args.go_to is not None:
        if not args.explore:
            parser.error("--go-to needs --map or --explore")
        from rl_hardware.runtime.explore import parse_leg

        for text in args.go_to:
            place = args.place.get(text)
            if isinstance(place, str):
                parser.error(
                    f"--go-to {text}: place {text!r} is where SLAM is when the map is saved, "
                    "not known while the robot runs"
                )
            if place is not None:
                args.legs.append((text, place))
                continue
            try:
                args.legs.append(parse_leg(text))
            except ValueError as error:
                parser.error(f"--go-to {text}: {error}")
    if args.start_error is not None and args.map is None:
        parser.error("--start-error needs --map")


def _check_follow(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """The follow's flags' company: ``--person`` and ``--person-speed`` with ``--follow``,
    ``--follow`` with a ``--person``, and neither ``--map`` nor ``--demo``."""
    if not args.follow:
        for flag, given in (("--person", args.person), ("--person-speed", args.person_speed)):
            if given:
                parser.error(f"{flag} needs --follow")
        return
    if not args.person:
        parser.error("--follow needs --person X,Y: where the person stands, or walks from")
    for flag, given in (("--map", args.map is not None), ("--demo", args.demo)):
        if given:
            parser.error(f"argument --follow: not allowed with argument {flag}")


def _places(
    parser: argparse.ArgumentParser, given: list[str]
) -> dict[str, tuple[float, float, float] | str]:
    """``--place``'s places by name, each well formed (its form and name; where it is, at save
    time), and no name twice."""
    if not given:
        return {}
    from rl_hardware.runtime.explore import parse_place

    places: dict[str, tuple[float, float, float] | str] = {}
    for text in given:
        try:
            name, place = parse_place(text)
        except ValueError as error:
            parser.error(f"--place {text}: {error}")
        if name in places:
            parser.error(f"--place {name} is given twice")
        places[name] = place
    return places


def _voice_settings(parser: argparse.ArgumentParser, args: argparse.Namespace) -> VoiceSettings:
    """``--voice``'s settings: with ``--explore`` or ``--map`` a task list listens, so the task
    phrases are commands, with the places voice may name: the ``--place`` places given by position
    (one voice cannot take is refused here, before the robot starts), or the saved map's (one voice
    cannot take is left out, with a note: a saved map's names cannot be changed)."""
    from rl_hardware.voice.settings import VoiceSettings, place_problems

    if args.explore:
        names = [name for name, place in args.place.items() if not isinstance(place, str)]
    elif args.map is not None:
        names = list(args.saved_map.places)
    else:
        return VoiceSettings()
    problems = place_problems(names)
    if problems and args.explore:
        name, problem = problems[0]
        parser.error(f"--place {name}: {problem}; voice could not take it")
    for name, problem in problems:
        print(f"note: voice cannot go to the map's place {name!r}: {problem}")
    dropped = {name for name, _ in problems}
    return VoiceSettings(places=frozenset(name for name in names if name not in dropped))


def _saved_map(parser: argparse.ArgumentParser, args: argparse.Namespace) -> SavedMap:
    """``--map``'s map, loaded now, holding every ``--go-to`` place; a note when it was saved in
    another seed's room."""
    from rl_hardware.runtime.localize import load_saved_map

    try:
        saved = load_saved_map(args.map)
    except ValueError as error:
        parser.error(f"--map {args.map}: {error}")
    for name in args.go_to:
        if name not in saved.places:
            names = ", ".join(repr(place) for place in saved.places) or "none"
            parser.error(f"--go-to {name}: the map has no place {name!r}; it has {names}")
    seed = saved.meta.get("seed")
    if seed is not None and seed != args.seed:
        print(f"note: the map was saved in the room of seed {seed}; this is seed {args.seed}")
    return saved


def _scripts_end(
    start_ns: int, keys_end_ns: int | None, voice: Sequence[Phrase] | None
) -> int | None:
    """When the scripts of a run starting at ``start_ns`` are over: the key script's last event
    (``keys_end_ns``, already on the clock) or the tick that acts on the voice script's last phrase
    (:func:`~rl_hardware.virtual.voice.acting_tick_ns`), the later; None with neither."""
    ends = [] if keys_end_ns is None else [keys_end_ns]
    if voice:
        from rl_hardware.virtual.voice import acting_tick_ns

        last_ns = voice[-1].transcript.timestamp_ns
        ends.append(start_ns + acting_tick_ns(last_ns, RUN_PARAMS.period_ns))
    return max(ends, default=None)


def _refused_or(action: Callable[[], int | None]) -> int:
    """Run ``action`` and return its exit status (0 for None), or print why the robot model was
    refused and return :data:`MODEL_REFUSED_EXIT`, or why its task could not start and return
    :data:`TASK_FAILED_EXIT`."""
    try:
        return action() or 0
    except RobotModelError as error:
        print(f"the robot model was refused:\n{error}", file=sys.stderr)
        return MODEL_REFUSED_EXIT
    except CannotStartError as error:
        print(error, file=sys.stderr)
        return TASK_FAILED_EXIT


def _run(
    args: argparse.Namespace, events: list[KeyEvent], voice: list[Phrase] | None = None
) -> int:
    """Record, run headless or open the viewer, as the arguments ask."""
    try:
        if args.record is not None:
            return _record(args, events, voice)
        with exit_on_signals(), _session(args) as (hardware, exploring):
            robot = hardware.robot
            inbox = _inbox(robot)
            keys_end = play_keys(robot, events, _Posted(inbox, robot.clock))
            if args.headless:
                scripts_end = _scripts_end(robot.clock.now_ns(), keys_end, voice)
                return _drive(
                    hardware,
                    exploring,
                    args.seconds,
                    inbox,
                    sys.stdout,
                    voice=voice,
                    voice_settings=args.voice_settings,
                    scripts_end_ns=scripts_end,
                )
            import mujoco.viewer

            launch = partial(
                mujoco.viewer.launch_passive,
                robot.model,
                robot.data,
                key_callback=key_poster(inbox, robot.clock),
            )
            with viewer_session(launch) as viewer:
                with viewer.lock():
                    follow(viewer.cam, robot.model)
                robot.every(FRAME_NS, paced(viewer, robot))
                return _drive(
                    hardware,
                    exploring,
                    args.seconds,
                    inbox,
                    sys.stdout,
                    running=viewer.is_running,
                    until_done=False,  # the window stays open on the stopped robot
                    voice=voice,
                    voice_settings=args.voice_settings,
                )
    except KeyboardInterrupt:
        print("interrupted: the motors are stopped and the robot closed.", file=sys.stderr)
        if args.record is not None and taken(args.record):
            print(f"the recording so far is in {args.record}.", file=sys.stderr)
        return INTERRUPTED

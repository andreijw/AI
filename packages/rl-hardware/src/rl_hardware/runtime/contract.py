"""The step contract: what a robot's loop is given each tick, and what it gives back.

A :class:`RobotStep` turns the tick's time and :class:`Sensors` into :class:`Outputs`. It reads no
clock and touches no hardware, so the same step runs on the virtual robot, on a bundle of fakes and
on the robot, under either runner (:mod:`rl_hardware.runtime.runner`), and its outputs follow from
its times, its sensors and its own past inputs alone.

- **Sensors** carry only what is new this tick: a lidar with no new scan, a range finder not
  read this tick, or a detector with no new frame, gives None or no entry. ``drive_halted`` is the
  drive's halt latch, read as a sensor, so a step knows when its commands are ignored.
- **Outputs are requests for this tick**, not state: a pattern named in ``lights`` starts (and
  replaces the one playing); a light or actuator not named is left as it is. A ``sound`` starts a
  clip (cutting the one playing), :class:`Silence` cuts it and None leaves it. They reach the drive
  in the order halt, resume, command: a halt wins over a resume in the same tick, and a command
  is ignored by a halted drive.
- **Events** (keys, voice intents, commands from another thread) reach a step through an
  :class:`Inbox`, drained once each tick into ``Sensors.events``: the one place another thread
  reaches the loop. A stop that must not wait for a tick (voice's) halts the drive directly, and
  **posts its stop first**: the runners read the latch before they drain the inbox, so a halt a step
  sees always comes with the stop that made it.

Imports NumPy and :mod:`rl_hardware`'s LED, range finder, speaker and detection interfaces.
"""

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from rl_hardware.audio.speaker import Clip
from rl_hardware.led import Pattern
from rl_hardware.perception.detection import Detection
from rl_hardware.range_finder import Reading

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Sensors:
    """What a step is given each tick.

    Attributes:
        scan: ``(N,)`` metres in the lidar's mount order (the range sensor's reading contract), or
            None: no new scan this tick, or no lidar.
        wheel_travel: ``(2,)`` the ``(left, right)`` wheel travel in metres since the last read, or
            None: no encoders.
        ranges: The range finders read this tick, by name (one a tick, in turn); empty when none was.
        drive_halted: Whether the drive's halt latch is set: commands are ignored until a resume.
        events: What was posted to the run's :class:`Inbox` since the last tick, in order.
        detections: Each detector's new frame, by name: its detections, ``()`` when it saw
            nothing; a detector with no new frame this tick has no entry
            (:class:`~rl_hardware.perception.detection.Detection`).
    """

    scan: FloatArray | None = None
    wheel_travel: FloatArray | None = None
    ranges: Mapping[str, Reading] = field(default_factory=dict)
    drive_halted: bool = False
    events: tuple[object, ...] = ()
    detections: Mapping[str, tuple[Detection, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Silence:
    """As :attr:`Outputs.sound`: cut the sound playing."""


@dataclass(frozen=True)
class Outputs:
    """What a step asks for this tick (see the module docstring for the order they are applied in).

    Attributes:
        command: ``(v, omega)``, forward speed in m/s and turn rate in rad/s (a
            :class:`rl_navigation.planning.Command` is one); None sends nothing, and the drive's
            watchdog counts from the last command sent.
        halt: Halt the drive (zero at once; commands ignored until a resume).
        resume: End a halt; ignored when ``halt`` is set too.
        lights: By name: a :class:`~rl_hardware.led.Pattern` to start, or True or False to set the
            light steady (ending a pattern).
        actuators: By name, the value to give an extra actuator.
        sound: A :class:`~rl_hardware.audio.speaker.Clip` to start, cutting the one playing;
            :class:`Silence` to cut it; None to leave it. It asks once: a clip given every tick
            starts again every tick. An :class:`~rl_hardware.runtime.executive.Executive` in its
            safe state replaces its step's outputs, so the sound of that tick is not played.
    """

    command: tuple[float, float] | None = None
    halt: bool = False
    resume: bool = False
    lights: Mapping[str, Pattern | bool] = field(default_factory=dict)
    actuators: Mapping[str, object] = field(default_factory=dict)
    sound: Clip | Silence | None = None


class RobotStep(Protocol):
    """A robot's loop body, run once a tick."""

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's outputs from its time (the tick's start, in nanoseconds on the run's clock)
        and its sensors. It must read no clock and touch no hardware."""
        ...


class Inbox:
    """Events posted from any thread, handed to the loop in the order they were posted.

    One lock covers each post and each drain, so a post is never lost or seen twice.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[object] = []

    def post(self, event: object) -> None:
        """Add ``event``; the step after the next drain sees it (the runners drain last in a tick's
        reads, so a post during a tick's sensor reads is seen on that tick)."""
        with self._lock:
            self._events.append(event)

    def drain(self) -> tuple[object, ...]:
        """Every event posted since the last drain, oldest first."""
        with self._lock:
            events, self._events = self._events, []
        return tuple(events)

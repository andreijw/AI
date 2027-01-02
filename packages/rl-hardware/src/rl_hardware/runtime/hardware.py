"""What a robot's hardware is to the runtime: a :class:`HardwareBundle` of the parts a robot has.

Only the drive is required. A part the robot lacks is None (a sensor) or a name missing from its
mapping (a range finder, a light, an actuator): a sensor it lacks reads None or nothing every tick,
and an output naming a light or actuator it lacks is dropped, counted and warned about once
(:mod:`rl_hardware.runtime.runner`). New parts come as new optional fields, so a robot's own
assembly keeps working.

A robot assembles its bundle from its drivers in its own repository; the virtual robot gets one
from ``rl_hardware.virtual``. Each part is an interface the drivers already meet:

- the drive is a :class:`~rl_hardware.motors.DriveLike` (:class:`~rl_hardware.drive.DifferentialDrive`);
- the encoders are a :class:`Reader` of ``(left, right)`` wheel travel since the last read;
- the lidar is a :class:`ScanReader`, which may say there is no new scan;
- the range finders are :class:`~rl_hardware.range_finder.RangeFinder`\\ s, read one a tick, in turn;
- the lights are :class:`~rl_hardware.led.LightsLike` (an :class:`~rl_hardware.led.Led`), whose
  patterns the runner advances each tick;
- the speaker is a :class:`~rl_hardware.audio.speaker.Speaker`, which the runner plays a step's
  sounds on, recording in :attr:`~HardwareBundle.sound_log` when the robot sounded;
- the microphone is a :class:`~rl_hardware.audio.microphone.Microphone`, which the runner does not
  read: voice's listener does;
- an extra actuator (a pan head, a turret) is an :class:`Actuator`, and one that is also
  :class:`Ticked` (a turret that sweeps) is advanced each tick, one that is also :class:`Stoppable`
  (a pan head driven by speed) is stopped when the run ends;
- a detector (a camera's person detector) is a
  :class:`~rl_hardware.perception.detection.DetectionReader`, read each tick, which may say there is
  no new frame.

The bundle's owner closes its parts: the runner only stops the drive, the actuators that can stop,
the speaker and the lights.

Imports NumPy and :mod:`rl_hardware`'s interfaces, :mod:`rl_hardware.perception`'s among them.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from rl_hardware.audio.microphone import Microphone
from rl_hardware.audio.speaker import SoundLog, Speaker
from rl_hardware.led import LightsLike
from rl_hardware.motors import DriveLike
from rl_hardware.perception.detection import DetectionReader
from rl_hardware.range_finder import RangeFinder


class Reader(Protocol):
    """A sensor read on request: the virtual robot's encoders and lidar are two."""

    def read(self) -> NDArray[np.float64]: ...


class ScanReader(Protocol):
    """A lidar: a :class:`Reader` is one, and a driver may also say there is no new scan."""

    def read(self) -> NDArray[np.float64] | None:
        """The newest scan, ``(N,)`` metres, or None when there has been none since the last read."""
        ...


class Actuator(Protocol):
    """An extra actuator, given a value by name from a step's outputs."""

    def command(self, value: object) -> None: ...


@runtime_checkable
class Ticked(Protocol):
    """A part that advances each tick, without blocking: a turret that sweeps."""

    def tick(self, now_ns: int) -> None: ...


@runtime_checkable
class Stoppable(Protocol):
    """An actuator that stops when the run ends: a pan head driven by speed, which would keep
    turning. A wrapper around one is another only if it defines ``stop`` itself."""

    def stop(self) -> None:
        """Stop now, without blocking, even if never commanded. Called after the last tick and the
        drive's halt; while only the drive is halted, what the actuator does is the step's to
        decide."""
        ...


@dataclass(frozen=True)
class HardwareBundle:
    """A robot's parts, as the runner reaches them (see the module docstring).

    Attributes:
        drive: The drive; required.
        lidar: The lidar, or None.
        encoders: The wheel encoders, or None.
        range_finders: The range finders by name.
        lights: The lights by name.
        actuators: Extra actuators by name.
        speaker: The speaker, or None.
        microphone: The microphone the robot assembled, or None. Once it is handed to
            :func:`~rl_hardware.voice.listener.start_listening`, the listener owns, replaces and
            closes it, so this field may hold a closed or replaced device; nothing else reads it.
        sound_log: When the speaker sounded, for voice to ignore the robot's own sounds.
        detectors: The detectors by name, as their detections reach a step
            (``Sensors.detections``).
    """

    drive: DriveLike
    lidar: ScanReader | None = None
    encoders: Reader | None = None
    range_finders: Mapping[str, RangeFinder] = field(default_factory=dict)
    lights: Mapping[str, LightsLike] = field(default_factory=dict)
    actuators: Mapping[str, Actuator] = field(default_factory=dict)
    speaker: Speaker | None = None
    microphone: Microphone | None = None
    sound_log: SoundLog = field(default_factory=SoundLog)
    detectors: Mapping[str, DetectionReader] = field(default_factory=dict)


if TYPE_CHECKING:  # mypy checks that the drivers meet these interfaces; nothing runs
    from rl_hardware.audio.fake_speaker import FakeSpeaker
    from rl_hardware.drive import DifferentialDrive
    from rl_hardware.hcsr04 import HcSr04
    from rl_hardware.led import Led

    def _drivers_conform(drive: DifferentialDrive, led: Led, sonar: HcSr04, reader: Reader) -> None:
        _drive: DriveLike = drive
        _light: LightsLike = led
        _sonar: RangeFinder = sonar
        _scans: ScanReader = reader  # every Reader is a ScanReader that always has a new scan

    def _speakers_conform(fake: FakeSpeaker) -> None:
        _speaker: Speaker = fake

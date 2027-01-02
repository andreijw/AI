"""Fakes for the robot runtime's tests (:mod:`rl_hardware.runtime`) and the drives other tests spy on.

A world that is only a virtual clock, a real drive on a fake board ticked by that clock (as the virtual
robot ticks its own), a drive that records what it is told, scripted readers, and lights, actuators and
steps that record what reaches them, each with the time it did.
"""

import contextlib
from collections.abc import Callable, Iterator

import numpy as np

from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat
from rl_hardware.audio.speaker import Clip
from rl_hardware.drive import DifferentialDrive, DriveParams
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard
from rl_hardware.motors import MotorError
from rl_hardware.runtime import Outputs, Sensors
from rl_navigation.planning import Command

MS = 1_000_000
S = 1000 * MS
PERIOD_NS = 100 * MS  # the runner's period in these tests
DRIVE_PERIOD_NS = 20 * MS  # the drive's tick, as on the virtual robot


def clip(seconds: float = 1.0, fmt: AudioFormat = DEFAULT_FORMAT) -> Clip:
    """A silent clip ``seconds`` long."""
    return Clip(bytes(fmt.bytes_for(round(seconds * fmt.sample_rate))), fmt)


class ClockWorld:
    """A world that is only a virtual clock: advancing it runs what is scheduled on it."""

    def __init__(self, clock: VirtualClock | None = None) -> None:
        self.clock = VirtualClock() if clock is None else clock

    def advance(self, duration_ns: int) -> None:
        self.clock.sleep_ns(duration_ns)


def every(clock: VirtualClock, period_ns: int, action: Callable[[], None]) -> Callable[[], None]:
    """Run ``action`` every ``period_ns`` on ``clock``; returns a function that stops it."""
    running = [True]

    def run() -> None:
        if running[0]:
            action()
            clock.schedule(clock.now_ns() + period_ns, run)

    clock.schedule(clock.now_ns() + period_ns, run)
    return lambda: running.__setitem__(0, False)


@contextlib.contextmanager
def ticking_drive(clock: VirtualClock, **overrides: object) -> Iterator[DifferentialDrive]:
    """A drive on a fake board, ticked every :data:`DRIVE_PERIOD_NS` by ``clock``, with no ramp."""
    values = {
        "max_wheel_speed": 0.5,
        "max_accel": 1000.0,
        "watchdog_ns": 500 * MS,
        "period_ns": DRIVE_PERIOD_NS,
        **overrides,
    }
    board = FakeMotorBoard(clock, channels=2)
    with DifferentialDrive.on_board(board, 0, 1, clock, DriveParams(**values)) as drive:
        stop = every(clock, DRIVE_PERIOD_NS, drive.tick)
        try:
            yield drive
        finally:
            stop()


class SpyDrive:
    """A drive that records what it is told."""

    def __init__(self):
        self.calls = []
        self.halted = False
        self.speeds = (0.0, 0.0)

    def command(self, v, omega):
        self.calls.append(("command", v, omega))

    def halt(self):
        self.calls.append(("halt",))
        self.halted = True
        return True

    def resume(self):
        self.calls.append(("resume",))
        self.halted = False


class HungDrive(SpyDrive):
    """A drive whose halt finds a motor write hung: the latch is set and it raises, as
    :meth:`DifferentialDrive.halt <rl_hardware.drive.DifferentialDrive.halt>` does."""

    def halt(self):
        super().halt()
        raise MotorError("A motor write has hung.")


class InterruptedDrive(SpyDrive):
    """A drive whose halt is cut short by Ctrl-C: the latch is set, then KeyboardInterrupt."""

    def halt(self):
        super().halt()
        raise KeyboardInterrupt


class ScriptedReader:
    """A sensor that reads a script, one item a read; then None (no new reading) for ever."""

    def __init__(self, items):
        self._items = iter(items)
        self.reads = 0

    def read(self):
        self.reads += 1
        return next(self._items, None)


def travel(left, right):
    return np.array([left, right], dtype=np.float64)


class RecordingLight:
    """A light that records ``(time, lit)`` for every write, on ``clock``."""

    def __init__(self, clock):
        self._clock = clock
        self.writes = []

    def on(self):
        self.writes.append((self._clock.now_ns(), True))

    def off(self):
        self.writes.append((self._clock.now_ns(), False))


class RecordingActuator:
    """An extra actuator (a pan head, say) that records each value it is given."""

    def __init__(self):
        self.values = []

    def command(self, value):
        self.values.append(value)


class TickedActuator(RecordingActuator):
    """An actuator that also advances each tick, as a turret that sweeps would."""

    def __init__(self):
        super().__init__()
        self.ticks = []

    def tick(self, now_ns):
        self.ticks.append(now_ns)


class StoppableActuator(TickedActuator):
    """An actuator that can stop, as a pan head driven by speed would: it writes each value, tick and
    stop to ``log`` under ``name``, a log it may share with the robot's other parts."""

    def __init__(self, log, name="pan"):
        super().__init__()
        self._log, self._name = log, name

    def command(self, value):
        super().command(value)
        self._log.append((self._name, "command", value))

    def tick(self, now_ns):
        super().tick(now_ns)
        self._log.append((self._name, "tick"))

    def stop(self):
        self._log.append((self._name, "stop"))


class RecordingStep:
    """A step that records each ``(now_ns, sensors)`` it is given and answers with ``respond``.

    Args:
        respond: ``(tick index, now_ns, sensors) -> Outputs``; None answers nothing.
    """

    def __init__(self, respond: Callable[[int, int, Sensors], Outputs] | None = None) -> None:
        self._respond = respond
        self.seen: list[tuple[int, Sensors]] = []

    @property
    def times(self) -> list[int]:
        return [now_ns for now_ns, _ in self.seen]

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        index = len(self.seen)
        self.seen.append((now_ns, sensors))
        if self._respond is None:
            return Outputs()
        return self._respond(index, now_ns, sensors)


class EndingSteering:
    """An exploring step's steering that stands still and whose status turns ``status`` after
    ``steps`` steps (at once for 0): an exploration that ended without a SLAM map."""

    def __init__(self, status: str, steps: int = 0) -> None:
        self.ending = status
        self.steps_to_end = steps
        self.steps = 0

    @property
    def status(self) -> str:
        return self.ending if self.steps >= self.steps_to_end else "starting"

    def step(self, wheel_travel: object, readings: object) -> Command:
        self.steps += 1
        return Command(0.0, 0.0)

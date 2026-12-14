"""A differential-drive base on two motor channels: ``(v, omega)`` in, two duties out.

:class:`DifferentialDrive` takes the unicycle command the navigation stack produces (a forward speed
``v`` in m/s and a turn rate ``omega`` in rad/s, counter-clockwise positive) and drives a left and a
right :class:`~rl_hardware.motors.MotorChannel`. Each :meth:`~DifferentialDrive.tick`, in order:

1. **Kinematics.** The wheel speeds are :class:`~rl_navigation.sim.odometry.WheelOdometry`'s
   ``wheel_travel(v, omega, 1 s)``, the same model the simulator and the estimators use, so a
   command means on the robot what it means in simulation (:func:`wheel_speeds`).
2. **Clamping.** A command whose faster wheel would exceed ``max_wheel_speed`` is scaled down as a
   whole: both wheels by one factor, so the turn's curvature (``omega / v``) is kept and the robot
   drives the same arc, slower. Per-wheel saturation would change the path.
3. **Ramping.** The wheel speeds move toward their targets by at most ``max_accel`` per second, both
   by one shared fraction, so they arrive on the same tick (from rest, the arc is kept all the way). A
   wheel that would change direction stops at exactly 0 for a tick first (a reversal at speed is a
   current spike). The tick's time step is capped at two periods, so a tick after a stall does not
   jump.
4. **Duty.** Each side's gain (trim for mismatched motors) scales its speed, then
   :func:`speed_to_duty` lifts a nonzero speed past the side's dead zone and clamps it to [-1, 1], then an
   inverted side (a motor mounted mirrored) flips the sign.

**Safety.** :meth:`~DifferentialDrive.halt` writes 0 to both motors at once, with no ramp, and every
later command is ignored until :meth:`~DifferentialDrive.resume`: a stop always wins. The watchdog
writes 0 at once on the first tick ``watchdog_ns`` or more after the last command, and does not
latch: a new command drives again. One lock covers each computation and its writes, so a halt from
another thread cannot be overwritten by a tick already under way. A motor write that has not returned
after :data:`LOCK_WAIT_S` has hung: ``halt``, ``command``, ``resume`` and ``close`` then raise
:class:`~rl_hardware.motors.MotorError` rather than wait for it, and only the board's own close can stop
the motors (if the write does return, the tick under way finishes, and the next one, or the thread's own
shutdown after a close, writes 0). :meth:`~DifferentialDrive.start`
ticks on a daemon thread, so the watchdog runs when the command source stalls (a dead network link,
a hung planner); :meth:`~DifferentialDrive.close` (also on leaving a ``with`` block, and from an
:mod:`atexit` hook for a drive never closed) writes 0 and releases both channels whatever fails.

**Limit.** The watchdog runs in this process. It cannot stop the motors after ``SIGKILL``, a crash of
the interpreter or a process that hangs holding the lock: that is the board's own failsafe, if it
has one. The MOTORplate has none (:mod:`rl_hardware.motorplate`): after a kill its motors run until
``python -m rl_hardware.motorplate_cli stop``, or until its :mod:`~rl_hardware.motor_guardian` stops them.
"""

import atexit
import contextlib
import functools
import math
import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self

from rl_hardware.closing import Outcome, acquire_within, run_all
from rl_hardware.gpio import Clock
from rl_hardware.motors import MotorBoard, MotorChannel, MotorError
from rl_hardware.values import check_positive, check_positive_int, is_number
from rl_navigation.sim.odometry import WheelOdometry

#: How long :meth:`DifferentialDrive.close` waits for the control thread, in seconds.
STOP_JOIN_S = 2.0

#: How long a command, a halt or a close waits for a motor write under way, in seconds. A write takes
#: milliseconds; one that takes this long has hung, and waiting on would keep the board's own close, the
#: last thing that can stop the motors, from running.
LOCK_WAIT_S = 0.5

THREAD_NAME = "rl-hardware-drive"


@dataclass(frozen=True)
class DriveParams:
    """A differential-drive base's limits and its motors' quirks.

    Args:
        max_wheel_speed: A wheel's speed in m/s at full duty (> 0).
        max_accel: The largest change of a wheel's speed per second, in m/s^2 (> 0).
        watchdog_ns: How long a command lasts; the motors stop on the first tick this long or more
            after the last one (a positive whole number of nanoseconds).
        period_ns: The control thread's tick period; a tick's time step is capped at two of them
            (a positive whole number of nanoseconds).
        odometry: The wheel model, whose ``wheel_base`` the kinematics use: the same object the
            estimators read encoders with, so a fitted wheel base reaches both.
        dead_zone: The duty in [0, 1) below which a wheel does not turn; a nonzero speed is lifted
            past it.
        left_dead_zone: The left wheel's own dead zone, when it differs from ``dead_zone`` (None:
            ``dead_zone``). Two motors rarely share one, and a shared value is exact only when they do.
        right_dead_zone: The same for the right wheel.
        left_inverted: The left motor turns the wheel backward for a positive duty.
        right_inverted: The same for the right motor.
        left_gain: Trim on the left wheel's speed before its duty (> 0), for mismatched motors.
        right_gain: The same for the right wheel.

    Raises:
        ValueError: A value out of its range, not a number, or a bool where a number is due.
    """

    max_wheel_speed: float
    max_accel: float
    watchdog_ns: int
    period_ns: int
    odometry: WheelOdometry = field(default_factory=WheelOdometry)
    dead_zone: float = 0.0
    left_dead_zone: float | None = None
    right_dead_zone: float | None = None
    left_inverted: bool = False
    right_inverted: bool = False
    left_gain: float = 1.0
    right_gain: float = 1.0

    def __post_init__(self) -> None:
        for name in ("max_wheel_speed", "max_accel", "left_gain", "right_gain"):
            check_positive("DriveParams", name, getattr(self, name))
        for name in ("watchdog_ns", "period_ns"):
            check_positive_int("DriveParams", name, getattr(self, name))
        for name in ("dead_zone", "left_dead_zone", "right_dead_zone"):
            value = getattr(self, name)
            if value is None and name != "dead_zone":
                continue
            if not (is_number(value) and 0.0 <= value < 1.0):
                raise ValueError(f"DriveParams {name} must be in [0, 1), got {value!r}.")

    @property
    def dead_zones(self) -> tuple[float, float]:
        """The ``(left, right)`` dead zones: each side's own, or the shared one."""
        left = self.dead_zone if self.left_dead_zone is None else self.left_dead_zone
        right = self.dead_zone if self.right_dead_zone is None else self.right_dead_zone
        return left, right


def wheel_speeds(v: float, omega: float, params: DriveParams) -> tuple[float, float]:
    """The ``(left, right)`` wheel speeds in m/s for ``(v, omega)``, scaled down whole if needed.

    Raises:
        ValueError: ``v`` or ``omega`` is not a finite number.
    """
    if not (math.isfinite(v) and math.isfinite(omega)):
        raise ValueError(f"A drive command must be finite, got v={v!r}, omega={omega!r}.")
    left, right = (float(s) for s in params.odometry.wheel_travel(v, omega, 1.0))
    fastest = max(abs(left), abs(right))
    if fastest > params.max_wheel_speed:
        scale = params.max_wheel_speed / fastest
        left, right = left * scale, right * scale
    return left, right


def speed_to_duty(speed: float, params: DriveParams, dead_zone: float | None = None) -> float:
    """The duty in [-1, 1] for a wheel speed: 0 for 0, a nonzero speed lifted past the dead zone
    (``dead_zone``, a side's own, or the shared one), ``max_wheel_speed`` and faster at full duty."""
    if speed == 0.0:
        return 0.0
    zone = params.dead_zone if dead_zone is None else dead_zone
    size = zone + (1.0 - zone) * abs(speed) / params.max_wheel_speed
    return math.copysign(min(size, 1.0), speed)


def _ramp(
    current: tuple[float, float], target: tuple[float, float], max_step: float
) -> tuple[float, float]:
    """Move ``current`` toward ``target`` by one shared fraction, the larger change at most
    ``max_step``; a wheel that would change direction lands on exactly 0 and the other wheel moves by
    the same fraction."""
    deltas = (target[0] - current[0], target[1] - current[1])
    biggest = max(abs(deltas[0]), abs(deltas[1]))
    if biggest == 0.0:
        return target
    fraction = min(1.0, max_step / biggest)
    crossing = [
        abs(c) / abs(d)
        for c, d in zip(current, deltas, strict=True)
        if c != 0.0 and d != 0.0 and (c > 0.0) != (c + fraction * d > 0.0)
    ]
    if crossing and min(crossing) <= fraction:
        fraction = min(crossing)
        return tuple(  # type: ignore[return-value]
            0.0 if c != 0.0 and d != 0.0 and abs(c) / abs(d) == fraction else c + fraction * d
            for c, d in zip(current, deltas, strict=True)
        )
    if fraction == 1.0:
        return target
    return (current[0] + fraction * deltas[0], current[1] + fraction * deltas[1])


def _hung() -> MotorError:
    return MotorError(
        f"A motor write has not returned in {LOCK_WAIT_S} s: the motors may still be running. Close "
        "the motor board, or cut the motor supply."
    )


def _close_if_alive(ref: Callable[[], "DifferentialDrive | None"]) -> None:
    drive = ref()
    if drive is not None:
        with contextlib.suppress(Exception):
            drive.close()


class DifferentialDrive:
    """Two wheels driven from ``(v, omega)`` commands; see the module docstring for the rules.

    The drive owns its channels (it releases them on close), not their board.

    Args:
        left: The left wheel's motor channel.
        right: The right wheel's motor channel.
        clock: Times the watchdog and the ramp; the control thread paces itself in real time.
        params: Limits and quirks.
    """

    def __init__(
        self, left: MotorChannel, right: MotorChannel, clock: Clock, params: DriveParams
    ) -> None:
        self._left = left
        self._right = right
        self._clock = clock
        self._params = params
        self._lock = threading.RLock()
        self._target = (0.0, 0.0)
        self._speeds = (0.0, 0.0)
        self._duties = (0.0, 0.0)
        self._last_command_ns: int | None = None
        self._last_tick_ns = clock.now_ns()
        self._halted = False
        self._closed = False  # commands are refused; set before the close has the lock
        self._shut_down = False  # the zeros were written and the channels released
        self._stuck = False  # the last wait for the lock gave up on a hung write
        self._thread: threading.Thread | None = None
        # Held while the drive is open: the thread waits for it a period at a time, so a close that
        # releases it wakes the thread. Not an Event, whose set() an interrupt can leave locked inside.
        self._open = threading.Lock()
        self._open.acquire()
        self._error: Exception | None = None
        self._exit_hook = functools.partial(_close_if_alive, weakref.ref(self))
        atexit.register(self._exit_hook)

    @classmethod
    def on_board(
        cls,
        board: MotorBoard,
        left_index: int,
        right_index: int,
        clock: Clock,
        params: DriveParams,
        *,
        consumer: str = "rl-hardware-drive",
    ) -> Self:
        """A drive on channels ``left_index`` and ``right_index`` of ``board``.

        Raises:
            ChannelBusyError: Something already holds one of the channels (the other is given back).
        """
        left = board.request_channel(left_index, f"{consumer} (left)")
        try:
            right = board.request_channel(right_index, f"{consumer} (right)")
        except BaseException:
            left.release()
            raise
        return cls(left, right, clock, params)

    @property
    def speeds(self) -> tuple[float, float]:
        """The ``(left, right)`` wheel speeds in m/s the last write was for, before gain."""
        return self._speeds

    @property
    def duties(self) -> tuple[float, float]:
        """The ``(left, right)`` duties last written, in the board's sign: an inverted side's is
        negative for a forward speed. A write that failed leaves the ones before it."""
        return self._duties

    @property
    def halted(self) -> bool:
        """Whether a :meth:`halt` holds until :meth:`resume`."""
        return self._halted

    @property
    def running(self) -> bool:
        """Whether the control thread started by :meth:`start` is running."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def _check_open(self) -> None:
        if self._closed:
            raise MotorError("The drive is closed.")

    def _take_lock(self) -> bool:
        """Wait for the lock, at most :data:`LOCK_WAIT_S`, and not again while the write that held it
        has not returned; whether it was taken (:func:`~rl_hardware.closing.acquire_within`)."""
        taken = acquire_within(self._lock, 0.0 if self._stuck else LOCK_WAIT_S)
        self._stuck = not taken
        return taken

    # --- Commands ------------------------------------------------------------------------------

    def command(self, v: float, omega: float) -> None:
        """Drive at forward speed ``v`` (m/s) and turn rate ``omega`` (rad/s, counter-clockwise
        positive) from the next tick; ignored while halted. Resets the watchdog.

        Raises:
            ValueError: ``v`` or ``omega`` is not a finite number; the old command stands.
            MotorError: The drive is closed, or a motor write has hung (:data:`LOCK_WAIT_S`).
        """
        target = wheel_speeds(v, omega, self._params)
        if not self._take_lock():
            raise _hung()
        try:
            self._check_open()
            if self._halted:
                return
            self._target = target
            self._last_command_ns = self._clock.now_ns()
        finally:
            self._lock.release()

    def halt(self) -> bool:
        """Write 0 to both motors now, with no ramp, and ignore commands until :meth:`resume`.

        A no-op once closed (beyond setting the latch), so an emergency path never raises for that.

        Returns:
            Whether this call set the latch: False when the drive was already halted. A caller that
            may release only its own halt learns it here, under the same lock, with no race against
            another caller's halt.

        Raises:
            MotorError: A motor write has hung (:data:`LOCK_WAIT_S`): the latch is set, and the next
                tick writes 0 if the write returns. Close the board to stop the motors.
            Exception: A motor write failed (both are attempted); the latch is set. An interrupt
                (``KeyboardInterrupt``) is raised after both are written.
        """
        if not self._take_lock():
            self._halted = True  # without the lock: tick reads it again before each write
            raise _hung()
        try:
            set_latch = not self._halted
            self._halted = True
            if not self._closed:
                self._target = self._speeds = (0.0, 0.0)
                self._write_zeros()
            return set_latch
        finally:
            self._lock.release()

    def resume(self) -> None:
        """End a :meth:`halt`; nothing without one. The robot stays still until the next :meth:`command`.

        Raises:
            MotorError: A motor write has hung (:data:`LOCK_WAIT_S`); the halt stands.
        """
        if not self._take_lock():
            raise _hung()
        try:
            if self._halted:
                self._target = self._speeds = (0.0, 0.0)  # a halt without the lock could not
            self._halted = False
        finally:
            self._lock.release()

    def tick(self) -> None:
        """Advance the ramp to now, apply the watchdog, and write both duties.

        Raises:
            MotorError: The drive is closed.
            Exception: A motor write failed.
        """
        params = self._params
        with self._lock:
            self._check_open()
            now = self._clock.now_ns()
            dt_ns = max(0, min(now - self._last_tick_ns, 2 * params.period_ns))
            self._last_tick_ns = now
            expired = (
                self._last_command_ns is None or now - self._last_command_ns >= params.watchdog_ns
            )
            if expired or self._halted:  # a halt that could not get the lock zeroed nothing itself
                self._target = self._speeds = (0.0, 0.0)
            else:
                self._speeds = _ramp(self._speeds, self._target, params.max_accel * dt_ns / 1e9)
            self._write()
            self._stuck = False

    def _duty(self, speed: float, gain: float, dead_zone: float, inverted: bool) -> float:
        duty = speed_to_duty(gain * speed, self._params, dead_zone)
        return (-duty if inverted else duty) + 0.0  # no -0.0

    def _write(self) -> None:
        params = self._params
        left_zone, right_zone = params.dead_zones
        left = self._duty(self._speeds[0], params.left_gain, left_zone, params.left_inverted)
        right = self._duty(self._speeds[1], params.right_gain, right_zone, params.right_inverted)
        self._left.set_duty(left)
        self._right.set_duty(right)
        self._duties = (left, right)

    def _write_zeros(self) -> None:
        """Write 0 to both channels, the second even if the first fails or is interrupted, then raise
        what went wrong first."""
        outcome = run_all([functools.partial(c.set_duty, 0.0) for c in (self._left, self._right)])
        if not outcome.errors:
            self._duties = (0.0, 0.0)
        outcome.raise_first()

    # --- The control thread --------------------------------------------------------------------

    def start(self) -> None:
        """Tick on a daemon thread every ``period_ns`` until :meth:`close`.

        Raises:
            MotorError: The drive is closed.
            RuntimeError: The thread is already running.
        """
        if self.running:  # before the lock: a hung write in the thread holds it
            raise RuntimeError("The drive's control thread is already running.")
        with self._lock:
            self._check_open()
            if self.running:
                raise RuntimeError("The drive's control thread is already running.")
            self._error = None
            self._thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
            self._thread.start()

    def _run(self) -> None:
        period_s = self._params.period_ns / 1e9
        try:
            while not self._open.acquire(timeout=period_s):
                self.tick()
        except Exception as error:
            if not self._closed:  # closed under the tick: that is the stop
                self._error = error
                with contextlib.suppress(Exception), self._lock:
                    self._speeds = (0.0, 0.0)
                    self._write_zeros()
        if self._closed:  # a close that gave up on a hung write of this thread left this to it
            try:
                self._shut()
            except Exception as error:
                self._error = self._error or error  # the close that joins the thread raises it

    def _join(self) -> None:
        """Wait for the control thread, then raise what ended it."""
        thread = self._thread
        if thread is None:
            return
        thread.join(STOP_JOIN_S)
        if thread.is_alive():
            raise self._error or MotorError(
                f"The drive's control thread did not stop within {STOP_JOIN_S} s."
            )
        self._thread = None
        error, self._error = self._error, None
        if error is not None:
            raise error

    # --- Closing -------------------------------------------------------------------------------

    def _shut(self) -> None:
        """Write 0 to both motors and release both channels, once, whatever fails or interrupts it;
        then raise what went wrong first."""
        if not self._take_lock():
            raise _hung()
        try:
            if self._shut_down:
                return
            self._target = self._speeds = (0.0, 0.0)
            channels = (self._left, self._right)
            outcome = run_all(
                [functools.partial(channel.set_duty, 0.0) for channel in channels]
                + [channel.release for channel in channels]
            )
            if not outcome.errors:
                self._duties = (0.0, 0.0)
            self._shut_down = True
            atexit.unregister(self._exit_hook)
            outcome.raise_first()
        finally:
            self._lock.release()

    def _mark_closed(self) -> None:
        self._closed = True

    def _wake_thread(self) -> None:
        with contextlib.suppress(RuntimeError):  # released already: another close woke it
            self._open.release()

    def _close(self) -> BaseException | None:
        """Stop the thread, write 0 to both motors, release both channels; what went wrong.

        Both channels are released whatever fails, except while a motor write hangs: then the error
        says so at once, and the thread writes the zeros and releases when the write returns. An
        interrupt comes first; then the thread's error (it is the cause), with a failure to stop or
        release noted on it.
        """
        shut = run_all([self._mark_closed, self._shut, self._wake_thread])
        if not self._shut_down:  # hung: joining the thread would only wait longer
            return shut.first()
        joined = run_all([self._join])
        return Outcome(joined.errors + shut.errors, shut.interrupt or joined.interrupt).first()

    def close(self) -> None:
        """Stop the control thread, write 0 to both motors, then release both channels.

        Closing twice is a no-op. An interrupt (a second Ctrl-C) does not cut it short: it is raised
        once both channels are released.

        Raises:
            MotorError: A motor write has hung (:data:`LOCK_WAIT_S`); the board's close is what stops
                the motors then.
            Exception: What ended the control thread, or a failed write or release, raised after
                both channels are released.
        """
        error = self._close()
        if error is not None:
            raise error

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close. A close error is raised unless something else is already propagating, which
        then carries it as its cause (or, if it has a cause, as a note). An interrupt during the close
        is raised either way: a caller that handles the other error must still see it."""
        error = self._close()
        if error is None:
            return
        if exc is None or not isinstance(error, Exception):
            raise error
        if exc.__cause__ is None:
            exc.__cause__ = error
        else:
            exc.add_note(f"The drive also failed to close: {error!r}")

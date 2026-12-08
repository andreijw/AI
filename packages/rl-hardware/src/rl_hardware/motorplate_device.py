"""A Pi-Plates MOTORplate simulated at its pins: FRAME and SPI in, its four DC motors' state out.

:class:`MotorPlateDevice` answers a :class:`~rl_hardware.fake_spi.FakeSpiDevice` and watches the FRAME
line (:meth:`MotorPlateDevice.attach` on a :class:`~rl_hardware.fake_gpio.FakeChip`, or
:meth:`MotorPlateDevice.frame_changed` from another fake), as :mod:`rl_hardware.hcsr04_device` simulates
the sonar at its pins. The MOTORplate backend's tests run the real driver against it.

What it models is what the pi-plates library 11.0 (``MOTORplate.py`` 3.0, ``CMD.py``) and its help text
say the board does, and nothing it does not say:

* A command is four bytes sent while FRAME is high: the address byte (16 + the board's jumpered
  address), the command, two parameters. A board ignores frames for another address; bytes sent while
  FRAME is low are counted (:attr:`stray_bytes`) and ignored. Reply bytes are clocked out by single-byte
  transfers after the command; nothing drives the line otherwise (0xFF).
* DC motors 1-4: CONFIG (0x30) sets the direction and the 10-bit speed, 0x3A-0x3D the acceleration
  increment, START (0x31) runs, STOP (0x32) stops, SPEED (0x33) changes the speed but **is ignored while
  the motor ramps**. With a nonzero increment START and STOP ramp; the ramp's length here is the
  library's formula turned around (``acceleration = 1024 * speed / (increment * 2000)`` seconds), an
  inference, and the speed reported during a ramp is its target, a simplification.
* RESET (0x0F) stops every motor at once and clears its configuration.
* ADDR (0x00), ID (0x01: characters, then a zero), hardware and firmware revisions (0x02, 0x03).

Motors are numbered 1-4 here, as on the board (the backend's channels are 0-3). It also records what a
test needs to judge the driver: every complete frame (:attr:`frames`), frames that start less than the
library's 300 us after the last one ended (:attr:`gap_violations`), and frames torn by a second FRAME
rise or ended with a partial command (:attr:`torn_frames`). :meth:`drop` loses the next frames of one
command on the wire.

Standard library and the fakes only.
"""

from collections import Counter, deque
from typing import NamedTuple

from rl_hardware.fake_gpio import FakeChip, VirtualClock
from rl_hardware.fake_spi import FakeSpiDevice

BASE_ADDRESS = 16
GAP_NS = 300_000
RAMP_RATE = 2000  # the library's RMAX
IDENT = "Pi-Plate MOTOR"  # a stand-in: what the real board answers is read by the probe (MOT-1)


class Frame(NamedTuple):
    """A complete command seen on the bus, for this board or another."""

    time_ns: int
    address: int
    command: int
    p1: int
    p2: int


class MotorState(NamedTuple):
    """A DC motor's state as the board holds it."""

    running: bool
    clockwise: bool
    speed: int
    increment: int


class _Motor:
    def __init__(self) -> None:
        self.running = False
        self.clockwise = False
        self.speed = 0
        self.increment = 0
        self.ramp_until_ns = 0
        self.stop_at_ns: int | None = None

    def ramp_ns(self) -> int:
        if self.increment == 0:
            return 0
        return round(1024 * self.speed / (self.increment * RAMP_RATE) * 1e9)

    def running_at(self, now_ns: int) -> bool:
        return self.running and (self.stop_at_ns is None or now_ns < self.stop_at_ns)


def full_scale(motor: int) -> int:
    """The raw speed of full power: 639 on motors 1 and 2 (the library scales them by 5/8), else 1023."""
    return 639 if motor in (1, 2) else 1023


class MotorPlateDevice:
    """A simulated MOTORplate; see the module docstring.

    Args:
        spi: The fake SPI device it answers (it connects itself).
        clock: The virtual clock its ramps run on.
        address: Its jumpered address, 0-7.
        ident: What it answers to ID.
        hardware_rev: Its hardware revision byte (whole number in the high nibble).
        firmware_rev: Its firmware revision byte.
    """

    def __init__(
        self,
        spi: FakeSpiDevice,
        clock: VirtualClock,
        *,
        address: int = 0,
        ident: str = IDENT,
        hardware_rev: int = 0x10,
        firmware_rev: int = 0x13,
    ) -> None:
        self.clock = clock
        self.address = address
        self.ident = ident
        self.hardware_rev = hardware_rev
        self.firmware_rev = firmware_rev
        self.frames: list[Frame] = []
        self.gap_violations: list[int] = []
        self.torn_frames = 0
        self.stray_bytes = 0
        self._motors = {motor: _Motor() for motor in range(1, 5)}
        self._dropped: Counter[int] = Counter()
        self._high = False
        self._last_end_ns: int | None = None
        self._buffer = bytearray()
        self._reply: deque[int] = deque()
        self._ours = False
        spi.connect(self._exchange)

    def attach(self, chip: FakeChip, offset: int) -> None:
        """Watch the FRAME line at ``offset`` of ``chip``."""
        chip.listen(offset, self.frame_changed)

    def frame_changed(self, value: bool, time_ns: int) -> None:
        """FRAME was driven to ``value`` at ``time_ns``."""
        if value:
            if self._high:
                self.torn_frames += 1
            elif self._last_end_ns is not None and time_ns - self._last_end_ns < GAP_NS:
                self.gap_violations.append(time_ns)
            self._high = True
            self._buffer.clear()
            self._reply.clear()
            self._ours = False
        elif self._high:
            if len(self._buffer) not in (0, 4):
                self.torn_frames += 1
            self._high = False
            self._last_end_ns = time_ns

    def drop(self, command: int, count: int = 1) -> None:
        """Lose the next ``count`` frames of ``command`` on the wire: the board never hears them."""
        self._dropped[command] += count

    def run(self, motor: int, clockwise: bool, speed: int, increment: int) -> None:
        """Leave ``motor`` running as a previous program would have."""
        state = self._motors[motor]
        state.running, state.clockwise, state.speed, state.increment = (
            True,
            clockwise,
            speed,
            increment,
        )
        state.ramp_until_ns, state.stop_at_ns = 0, None

    def motor(self, motor: int) -> MotorState:
        """Motor ``motor`` (1-4) now."""
        state = self._motors[motor]
        running = state.running_at(self.clock.now_ns())
        return MotorState(running, state.clockwise, state.speed, state.increment)

    def duty(self, motor: int) -> float:
        """What motor ``motor`` (1-4) is driven at now: its share of full power, positive clockwise."""
        state = self.motor(motor)
        if not state.running:
            return 0.0
        return (1.0 if state.clockwise else -1.0) * state.speed / full_scale(motor)

    def _exchange(self, tx: bytes) -> bytes:
        if not self._high:
            self.stray_bytes += len(tx)
            return b"\xff" * len(tx)
        out = bytearray()
        for byte in tx:
            if len(self._buffer) < 4:
                self._buffer.append(byte)
                out.append(0xFF)
                if len(self._buffer) == 4:
                    self._command(*self._buffer)
            elif self._ours:
                out.append(self._reply.popleft() if self._reply else 0)
            else:
                out.append(0xFF)
        return bytes(out)

    def _command(self, address: int, command: int, p1: int, p2: int) -> None:
        now = self.clock.now_ns()
        self.frames.append(Frame(now, address, command, p1, p2))
        if address != BASE_ADDRESS + self.address:
            return
        self._ours = True
        if self._dropped[command] > 0:
            self._dropped[command] -= 1
            return
        if command == 0x00:
            self._reply.append(BASE_ADDRESS + self.address)
        elif command == 0x01:
            self._reply.extend(self.ident.encode("ascii") + b"\x00")
        elif command == 0x02:
            self._reply.append(self.hardware_rev)
        elif command == 0x03:
            self._reply.append(self.firmware_rev)
        elif command == 0x0F:
            self._motors = {motor: _Motor() for motor in range(1, 5)}
        elif command in (0x30, 0x33):
            self._configure(command, p1, p2, now)
        elif 0x3A <= command <= 0x3D:
            self._motors[command - 0x3A + 1].increment = ((p1 << 8) | p2) & 0x7FFF
        elif command in (0x31, 0x32):
            self._start_or_stop(command, p1 + 1, now)

    def _configure(self, command: int, p1: int, p2: int, now: int) -> None:
        state = self._motors[(p1 >> 6) + 1]
        speed = ((p1 & 0x03) << 8) | p2
        if command == 0x30:
            state.clockwise = bool(p1 & 0x10)
            state.speed = speed
        elif now >= state.ramp_until_ns:  # SPEED is ignored while the motor ramps
            state.speed = speed

    def _start_or_stop(self, command: int, motor: int, now: int) -> None:
        if motor not in self._motors:
            return
        state = self._motors[motor]
        if command == 0x31:
            state.running = True
            state.stop_at_ns = None
            state.ramp_until_ns = now + state.ramp_ns()
        elif state.running_at(now) and state.increment > 0:
            state.stop_at_ns = state.ramp_until_ns = now + state.ramp_ns()
        else:
            state.running = False
            state.stop_at_ns = None

"""The Pi-Plates MOTORplate's four DC motor outputs as a :class:`~rl_hardware.motors.MotorBoard`.

The board is driven over SPI with a FRAME line, as the pi-plates library 11.0 does it (``MOTORplate.py``
3.0 and ``CMD.py``, the board's only specification; read 2026-12-08). Each command is FRAME high, one
transfer of four bytes (16 + the jumpered address, the command, two parameters) at 300 kHz with 40 us
after it, any reply bytes one transfer each at 500 kHz after 100 us, FRAME low, then 300 us before the
next. ID is read at its own rate, character by character until a zero. On the Jetson Orin Nano the
plate sits on the 40-pin header: SPI0 chip select 1 (``/dev/spidev0.1``) and FRAME on header pin 22.

**Channels and duty.** Channels 0-3 are the board's motors 1-4. A duty's size is a 10-bit speed
(``int(|duty| * 1023 + 0.5)``; on motors 1 and 2 five eighths of it, as the library sends), its sign the
direction: positive is the board's clockwise. The board's own acceleration is always set to 0, because
:class:`~rl_hardware.drive.DifferentialDrive` ramps (stopping at 0 before a reversal) and the board
ignores a speed change while it ramps. From rest, or on a change of direction, a duty is STOP (if
running), CONFIG and its acceleration, 1 ms after each, then START: about 3.5 ms. While running, every
write is one SPEED and every write of 0 one STOP, **sent again on each write**: the board answers
nothing, so a lost SPEED or STOP is corrected by the next write (the drive writes every tick). A lost
CONFIG or START is not: the direction is only in CONFIG, so a CONFIG lost at a reversal keeps the old
direction until the next one (whether the board takes a CONFIG while running is for ``MOT-2``). A
nonzero duty too small to encode is a STOP.

**Safety.** The board has no watchdog or failsafe: a process killed with SIGKILL leaves the motors
at their last speed until a STOP or RESET. Opening checks that the board answers at its address,
then RESETs it, which stops every motor at once (whatever acceleration an earlier program left) and
clears its configuration. Releasing a channel stops its motor; closing (also on leaving a ``with``
block, and from an :mod:`atexit` hook for a plate never closed) sends STOP to all four whatever
fails and whatever interrupts it (a second Ctrl-C), then gives back the FRAME line and the SPI
device. One lock covers each operation's frames, so two threads, or a close and a write, never
interleave bytes on the bus; a close waits at most 1 s for an operation under way, then ends its
frame itself, and that operation sends nothing more and raises
:class:`~rl_hardware.motors.MotorError`. A plate nobody closed is kept alive by its exit hook, so
its motors are stopped at exit even if the script let go of it, as long as the chip of its FRAME
line is still open: inside ``with open_chip(...)`` only the plate's own block stops them. ``python
-m rl_hardware.motorplate_cli stop`` recovers a board after a killed process;
:mod:`rl_hardware.motor_guardian`, a second process, does it by itself.

Standard library and the GPIO, SPI and motor interfaces only.
"""

import atexit
import contextlib
import functools
import math
import threading
from collections.abc import Callable
from typing import NamedTuple, Self

from rl_hardware.closing import acquire_within, run_all
from rl_hardware.gpio import Clock, GpioChip, OutputLine
from rl_hardware.motors import ChannelBusyError, MotorError
from rl_hardware.spi import SpiDevice
from rl_hardware.values import is_number, is_whole

BASE_ADDRESS = 16
MAX_ADDRESS = 7
CHANNELS = 4
FRAME_PIN = 22  # the header pin the plate's FRAME line is on
FULL_SPEED = 1023
MAX_INCREMENT = 0x7FFF
CONSUMER = "rl-hardware-motorplate"

ADDR, ID, HARDWARE_REV, FIRMWARE_REV, RESET = 0x00, 0x01, 0x02, 0x03, 0x0F
CONFIG, START, STOP, SPEED, ACCELERATION = 0x30, 0x31, 0x32, 0x33, 0x3A

COMMAND_HZ, COMMAND_DELAY_US = 300_000, 40
REPLY_WAIT_NS, REPLY_HZ, REPLY_DELAY_US = 100_000, 500_000, 20
ID_HZ, ID_COMMAND_DELAY_US, ID_BYTE_DELAY_US, ID_MAX = 300_000, 60, 20, 20
GAP_NS = 300_000
CONFIG_WAIT_NS = 1_000_000
RESET_WAIT_NS = 100_000_000
CLOSE_WAIT_S = 1.0


def _check_int(name: str, value: object, high: int, low: int = 0) -> int:
    if not (is_whole(value) and low <= value <= high):
        raise ValueError(
            f"A MOTORplate {name} must be a whole number in [{low}, {high}], got {value!r}."
        )
    return value


def _check_duty(duty: float) -> float:
    if not (is_number(duty) and math.isfinite(duty) and -1.0 <= duty <= 1.0):
        raise ValueError(f"A motor duty must be a number in [-1, 1], got {duty!r}.")
    return float(duty)


def raw_speed(channel: int, duty: float) -> int:
    """The 10-bit speed the board is sent for ``duty`` on ``channel``: the library's scale, and five
    eighths of it on motors 1 and 2 (channels 0 and 1)."""
    _check_int("channel", channel, CHANNELS - 1)
    speed = int(abs(_check_duty(duty)) * FULL_SPEED + 0.5)
    return (speed * 5) >> 3 if channel < 2 else speed


def command(address: int, code: int, p1: int = 0, p2: int = 0) -> bytes:
    """The four bytes of one command to the board at ``address`` (0-7)."""
    _check_int("address", address, MAX_ADDRESS)
    for name, value in (("command", code), ("parameter", p1), ("parameter", p2)):
        _check_int(name, value, 0xFF)
    return bytes([BASE_ADDRESS + address, code, p1, p2])


def config_command(address: int, channel: int, clockwise: bool, speed: int) -> bytes:
    """CONFIG: the motor in the top two bits, then the direction bit, then the speed's two high bits."""
    _check_int("channel", channel, CHANNELS - 1)
    _check_int("speed", speed, FULL_SPEED)
    p1 = channel << 6 | (0x10 if clockwise else 0) | speed >> 8
    return command(address, CONFIG, p1, speed & 0xFF)


def speed_command(address: int, channel: int, speed: int) -> bytes:
    """SPEED: as CONFIG without the direction bit."""
    _check_int("channel", channel, CHANNELS - 1)
    _check_int("speed", speed, FULL_SPEED)
    return command(address, SPEED, channel << 6 | speed >> 8, speed & 0xFF)


def acceleration_command(address: int, channel: int, increment: int) -> bytes:
    """The acceleration increment (15 bits, 0 for none), sent after CONFIG."""
    _check_int("channel", channel, CHANNELS - 1)
    _check_int("acceleration increment", increment, MAX_INCREMENT)
    return command(address, ACCELERATION + channel, increment >> 8, increment & 0xFF)


def start_command(address: int, channel: int) -> bytes:
    """START: run the motor as configured."""
    return command(address, START, _check_int("channel", channel, CHANNELS - 1))


def stop_command(address: int, channel: int) -> bytes:
    """STOP: at once when the acceleration is 0, as this backend always sets it."""
    return command(address, STOP, _check_int("channel", channel, CHANNELS - 1))


class PlateInfo(NamedTuple):
    """What the board says about itself."""

    ident: str
    hardware: str
    firmware: str
    address: int


def _revision(byte: int) -> str:
    return f"{byte >> 4}.{byte & 0x0F}"


class MotorPlateChannel:
    """One motor output of a :class:`MotorPlate`; implements :class:`~rl_hardware.motors.MotorChannel`."""

    def __init__(self, plate: "MotorPlate", index: int, consumer: str) -> None:
        self._plate = plate
        self._index = index
        self.consumer = consumer
        self.released = False
        self.running = False
        self.clockwise = False

    @property
    def index(self) -> int:
        return self._index

    def set_duty(self, duty: float) -> None:
        self._plate._set_duty(self, duty)

    def release(self) -> None:
        self._plate._release(self)


class MotorPlate:
    """A MOTORplate at ``address``; see the module docstring.

    Opening it checks the address and resets the board. It owns ``spi`` and ``frame`` from then on: a
    refused open gives them back, and so does :meth:`close`.

    Args:
        spi: The SPI device the plate is on (chip select 1 of SPI0 on the header).
        frame: The FRAME line, requested low.
        clock: What the protocol's waits sleep on.
        address: The plate's jumpered address, 0-7.
        check_address: Refuse a plate that does not answer at ``address``. False resets it whatever it
            answers, for the one caller that knows it is there and must stop it
            (:mod:`rl_hardware.motor_guardian`).

    Raises:
        ValueError: ``address`` is outside 0-7.
        MotorError: No MOTORplate answers at ``address``.
        SpiError: A transfer failed.
    """

    def __init__(
        self,
        spi: SpiDevice,
        frame: OutputLine,
        clock: Clock,
        address: int = 0,
        *,
        check_address: bool = True,
    ) -> None:
        self._spi = spi
        self._frame = frame
        self._clock = clock
        self._lock = threading.RLock()  # acquire_within needs an owned one
        self._channels: dict[int, MotorPlateChannel] = {}
        self._closed = False  # nothing more is sent but the close's own STOPs
        self._shut_down = False  # they were sent, and the line and the device given back
        try:
            self._address = _check_int("address", address, MAX_ADDRESS)
            with self._lock:
                (reply,) = self._send(command(address, ADDR), replies=1)
                expected = BASE_ADDRESS + address
                if check_address and reply != expected:
                    raise MotorError(
                        f"No MOTORplate answers at address {address}: ADDR read 0x{reply:02X}, "
                        f"expected 0x{expected:02X}. Check the address jumpers, that the plate is "
                        "seated on the header, and that SPI0 is enabled and SPI1 off (SPI1 takes pin "
                        "22, FRAME): sudo /opt/nvidia/jetson-io/jetson-io.py."
                    )
                self._send(command(address, RESET))
                self._clock.sleep_ns(RESET_WAIT_NS)
        except BaseException:
            run_all([self._frame.release, self._spi.close])
            raise
        atexit.register(self._close_at_exit)  # a strong reference: a plate let go of still stops

    @classmethod
    def on_chip(
        cls,
        chip: GpioChip,
        spi: SpiDevice,
        clock: Clock,
        frame_offset: int,
        *,
        address: int = 0,
        consumer: str = CONSUMER,
        check_address: bool = True,
    ) -> Self:
        """A plate on ``spi`` whose FRAME is line ``frame_offset`` of ``chip``, requested low.

        Raises:
            LineBusyError: Something already holds the FRAME line; ``spi`` is closed, no byte sent.
        """
        try:
            _check_int("address", address, MAX_ADDRESS)
            frame = chip.request_output(frame_offset, False, consumer)
        except BaseException:
            spi.close()
            raise
        return cls(spi, frame, clock, address, check_address=check_address)

    @property
    def address(self) -> int:
        """The plate's jumpered address."""
        return self._address

    def _send(self, tx: bytes, replies: int = 0) -> bytes:
        """One command frame; the caller holds the lock."""
        self._frame.set(True)
        try:
            self._spi.transfer(tx, speed_hz=COMMAND_HZ, delay_us=COMMAND_DELAY_US)
            if not replies:
                return b""
            self._clock.sleep_ns(REPLY_WAIT_NS)
            return b"".join(
                self._spi.transfer(b"\x00", speed_hz=REPLY_HZ, delay_us=REPLY_DELAY_US)
                for _ in range(replies)
            )
        finally:
            self._frame.set(False)
            self._clock.sleep_ns(GAP_NS)

    def _read_ident(self) -> str:
        """The ID frame: its own rates, characters until a zero or 20 of them; the caller holds the lock."""
        self._frame.set(True)
        try:
            self._spi.transfer(
                command(self._address, ID), speed_hz=ID_HZ, delay_us=ID_COMMAND_DELAY_US
            )
            ident = bytearray()
            while len(ident) < ID_MAX:
                (byte,) = self._spi.transfer(b"\x00", speed_hz=ID_HZ, delay_us=ID_BYTE_DELAY_US)
                if byte == 0:
                    break
                ident.append(byte)
            return ident.decode("ascii", errors="replace")
        finally:
            self._frame.set(False)
            self._clock.sleep_ns(GAP_NS)

    def _check_open(self) -> None:
        if self._closed:
            raise MotorError("The MOTORplate is closed.")

    def info(self) -> PlateInfo:
        """The board's ID and hardware and firmware revisions."""
        with self._lock:
            self._check_open()
            ident = self._read_ident()
            (hardware,) = self._send(command(self._address, HARDWARE_REV), replies=1)
            (firmware,) = self._send(command(self._address, FIRMWARE_REV), replies=1)
        return PlateInfo(ident, _revision(hardware), _revision(firmware), self._address)

    def request_channel(self, index: int, consumer: str) -> MotorPlateChannel:
        """Hold channel ``index`` (0-3, the board's motor ``index + 1``); its motor is stopped (by the
        reset on open, or by the release of its last holder).

        Raises:
            ValueError: ``index`` is not 0-3.
            ChannelBusyError: Something already holds the channel.
            MotorError: The plate is closed.
        """
        with self._lock:
            self._check_open()
            if not (is_whole(index) and 0 <= index < CHANNELS):
                raise ValueError(f"The MOTORplate has channels 0-{CHANNELS - 1}, not {index!r}.")
            holder = self._channels.get(index)
            if holder is not None:
                raise ChannelBusyError(f"Motor channel {index} is held by {holder.consumer}.")
            channel = MotorPlateChannel(self, index, consumer)
            self._channels[index] = channel
            return channel

    def _set_duty(self, channel: MotorPlateChannel, duty: float) -> None:
        speed = raw_speed(channel.index, duty)
        clockwise = duty > 0
        with self._lock:
            self._check_open()
            if channel.released:  # checked under the lock: a release on another thread wins
                raise MotorError(f"Motor channel {channel.index} has been released.")
            try:
                self._drive(channel, speed, clockwise)
            except Exception as error:
                if self._closed:  # a close gave up waiting for this operation and took the bus
                    raise MotorError("The MOTORplate was closed during the operation.") from error
                raise

    def _command(self, tx: bytes) -> None:
        """One frame of a multi-frame operation; none once a close has taken over."""
        self._check_open()
        self._send(tx)

    def _drive(self, channel: MotorPlateChannel, speed: int, clockwise: bool) -> None:
        index, address = channel.index, self._address
        if speed == 0:
            channel.running = False
            self._command(stop_command(address, index))
        elif channel.running and channel.clockwise == clockwise:
            self._command(speed_command(address, index, speed))
        else:
            if channel.running:
                channel.running = False
                self._command(stop_command(address, index))
            self._command(config_command(address, index, clockwise, speed))
            self._clock.sleep_ns(CONFIG_WAIT_NS)
            self._command(acceleration_command(address, index, 0))
            self._clock.sleep_ns(CONFIG_WAIT_NS)
            self._command(start_command(address, index))
            channel.running, channel.clockwise = True, clockwise

    def _release(self, channel: MotorPlateChannel) -> None:
        with self._lock:
            if channel.released:
                return
            channel.released = True
            channel.running = False
            if self._channels.get(channel.index) is channel:
                del self._channels[channel.index]
            if not self._closed:
                self._send(stop_command(self._address, channel.index))

    def _forget_channels(self) -> None:
        for channel in self._channels.values():
            channel.released = True
            channel.running = False
        self._channels.clear()

    def _shut(self) -> None:
        """Everything a close does, once; interrupted part-way, it is run again from the start."""
        acquired = acquire_within(self._lock, CLOSE_WAIT_S)
        try:
            if self._shut_down:
                return
            self._closed = True
            steps: list[Callable[[], object]] = []
            if not acquired:  # an operation hung mid-frame: end its frame before sending
                steps += [
                    functools.partial(self._frame.set, False),
                    functools.partial(self._clock.sleep_ns, GAP_NS),
                ]
            steps += [
                functools.partial(self._send, stop_command(self._address, index))
                for index in range(CHANNELS)
            ]
            steps += [self._forget_channels, self._frame.release, self._spi.close]
            outcome = run_all(steps)
            self._shut_down = True
            atexit.unregister(self._close_at_exit)
            if outcome.interrupt is None and outcome.errors:
                error = outcome.first()
                raise MotorError(f"Closing the MOTORplate: {error}") from error
            outcome.raise_first()
        finally:
            if acquired:
                self._lock.release()

    def close(self) -> None:
        """Stop all four motors, then give back the FRAME line and the SPI device; later requests and
        writes raise :class:`~rl_hardware.motors.MotorError`. Closing twice is harmless.

        An interrupt (``KeyboardInterrupt``, ``SystemExit``) during the close does not cut it short: what
        it hit runs again, then the rest (:func:`~rl_hardware.closing.run_all`).

        Raises:
            MotorError: A STOP or a release failed; every one was still tried.
            BaseException: The interrupt, after everything else is done.
        """
        run_all([self._shut]).raise_first()

    def _close_at_exit(self) -> None:
        with contextlib.suppress(
            MotorError
        ):  # at exit nobody is left to tell; every STOP was tried
            self.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

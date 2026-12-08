"""The MOTORplate simulated with wheels on it, for rehearsing the wheels-lifted calibration on a desk.

:class:`SimulatedPlate` assembles what ``python -m rl_hardware.motorplate_cli ... --simulate`` drives
instead of the header: a :class:`~rl_hardware.fake_gpio.FakeChip` whose FRAME line (header pin 22)
a :class:`~rl_hardware.motorplate_device.MotorPlateDevice` watches, the
:class:`~rl_hardware.fake_spi.FakeSpiDevice` it answers, and :class:`SimWheels`: a wheel on some of its
channels, each turning as its :class:`~rl_hardware.wheel_model.WheelTruth` says for the duty the plate
holds. The real driver (:class:`~rl_hardware.motorplate.MotorPlate`) opens it as it opens the board.

The wheels are integrated exactly: a duty changes only when the plate takes a command, so
:class:`SimWheels` wraps the SPI device's peer (``FakeSpiDevice.peer``, the seam a test may wrap):
it moves every wheel on at its speed up to the transfer, lets the plate take it, then reads the duties
again. A motor with a nonzero acceleration increment is refused: the plate would ramp or stop it between
commands, unseen (the driver always sends 0). The duty read is the plate's share of full power, so on
motors 1 and 2, which the library sends five eighths of the raw speed, full duty is full power too.

What a person does on the robot, the simulation does too, so the rehearsal prints what the robot
would let them write down:

- :meth:`SimulatedPlate.count_window` counts a wheel's revolutions between ``spin``'s "count from now"
  and "stop counting", as a person would: to the nearest quarter turn, give or take a counting error
  (:func:`human_count`).
- :meth:`SimulatedPlate.pressing_ctrl_c` presses Ctrl-C a reaction time after a wheel starts from
  rest, for ``spin --breakaway``; only while armed, so a press due after the breakaway ends is dropped.

:data:`DEFAULT_WHEELS` are the hidden truth a rehearsal is checked against
(``python -m rl_hardware.drive_calibration ... --compare-simulated``): two wheels whose dead zones and top
speeds differ by wheel and direction, the right one wired backward.

Standard library, the fakes and :mod:`rl_hardware.wheel_model` only.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import NamedTuple

from rl_hardware.fake_gpio import Draws, FakeChip, VirtualClock
from rl_hardware.fake_spi import FakeSpiDevice
from rl_hardware.motorplate_device import MotorPlateDevice
from rl_hardware.orin_nano_pins import ORIN_NANO_HEADER
from rl_hardware.wheel_model import MotorModel, WheelTruth

FRAME_PIN = 22  # header pin of the plate's FRAME line
DEFAULT_DIAMETER_M = 0.065
COUNT_ERROR_SD = 0.15  # revolutions: a careful count of a mark on the tyre
REACTION_S = 0.2  # from seeing the wheel move to pressing Ctrl-C
NS_PER_S = 1_000_000_000


class SimWheel(NamedTuple):
    """A simulated wheel: its name in the calibration log, the plate channel (0-3) it is on, and its
    truth."""

    name: str
    channel: int
    truth: WheelTruth


DEFAULT_WHEELS = (
    SimWheel(
        "left",
        2,
        WheelTruth(
            positive=MotorModel(max_wheel_speed=0.46, dead_zone=0.15),
            negative=MotorModel(max_wheel_speed=0.44, dead_zone=0.17),
            inverted=False,
            breakaway_margin=0.05,
        ),
    ),
    SimWheel(
        "right",
        3,
        WheelTruth(
            positive=MotorModel(max_wheel_speed=0.42, dead_zone=0.19),
            negative=MotorModel(max_wheel_speed=0.43, dead_zone=0.21),
            inverted=True,
            breakaway_margin=0.06,
        ),
    ),
)


def human_count(revolutions: float, rng: Draws, *, error_sd: float = COUNT_ERROR_SD) -> float:
    """``revolutions`` as a person counts them: give or take a Gaussian error of ``error_sd``
    revolutions (from ``rng``, a seeded ``np.random.default_rng``), to the nearest quarter turn."""
    counted = revolutions + (float(rng.normal(0.0, error_sd)) if error_sd > 0 else 0.0)
    return round(counted * 4) / 4


class SimWheels:
    """Wheels on a simulated plate's channels, turning with the duty it holds; see the module
    docstring.

    Args:
        device: The simulated plate.
        spi: The SPI device the plate answers; its peer is wrapped.
        wheels: The wheels, each on its own channel.
        diameter_m: The wheels' diameter in metres.
        clock: The virtual clock the plate runs on.

    Raises:
        ValueError: Two wheels on one channel or with one name, or a channel outside 0-3.
    """

    def __init__(
        self,
        device: MotorPlateDevice,
        spi: FakeSpiDevice,
        wheels: Sequence[SimWheel],
        diameter_m: float,
        clock: VirtualClock,
    ) -> None:
        channels = [wheel.channel for wheel in wheels]
        if len(set(channels)) != len(channels) or len({w.name for w in wheels}) != len(wheels):
            raise ValueError("Each simulated wheel needs its own channel and its own name.")
        if any(not 0 <= channel <= 3 for channel in channels):
            raise ValueError(f"A simulated wheel's channel must be 0-3, got {channels}.")
        self._device = device
        self._clock = clock
        self._circumference = math.pi * diameter_m
        self._wheels = {wheel.channel: wheel for wheel in wheels}
        self._turns = dict.fromkeys(self._wheels, 0.0)
        self._speed = dict.fromkeys(self._wheels, 0.0)
        self._turning = dict.fromkeys(self._wheels, False)
        self._last_duty = dict.fromkeys(self._wheels, 0.0)
        self._since = clock.now_ns()
        self.on_start: Callable[[int], None] | None = None
        inner = spi.peer
        if inner is None:
            raise ValueError("The SPI device has no plate connected to it.")

        def peer(tx: bytes) -> bytes:
            self._advance()
            rx = inner(tx)
            self._read_duties()
            return rx

        spi.connect(peer)

    def revolutions(self, channel: int) -> float | None:
        """The revolutions the wheel on ``channel`` has turned so far, positive the way that moves the
        robot forward; None when no wheel is on it."""
        if channel not in self._wheels:
            return None
        self._advance()
        return self._turns[channel]

    def _advance(self) -> None:
        now = self._clock.now_ns()
        seconds = (now - self._since) / NS_PER_S
        for channel, speed in self._speed.items():
            self._turns[channel] += speed * seconds / self._circumference
        self._since = now

    def _read_duties(self) -> None:
        for channel, wheel in self._wheels.items():
            state = self._device.motor(channel + 1)
            if state.running and state.increment != 0:
                raise RuntimeError(
                    f"Motor {channel + 1} has an acceleration increment of {state.increment}: the "
                    "simulated wheels follow only a plate that changes speed on a command (the "
                    "driver always sends 0)."
                )
            duty = self._device.duty(channel + 1)
            # A wheel reversed passes through rest, so it breaks away again the other way
            reversed_ = duty * self._last_duty[channel] < 0.0
            was_turning = self._turning[channel] and not reversed_
            if duty != 0.0:
                self._last_duty[channel] = duty
            speed, turning = wheel.truth.speed(duty, turning=was_turning)
            self._speed[channel], self._turning[channel] = speed, turning
            if turning and not was_turning and self.on_start is not None:
                self.on_start(channel)


class CountWindow:
    """Counts one wheel's revolutions between :meth:`start` and :meth:`stop`, as a person would."""

    def __init__(self, wheels: SimWheels, channel: int, rng: Draws, error_sd: float) -> None:
        self._wheels = wheels
        self._channel = channel
        self._rng = rng
        self._error_sd = error_sd
        self._from: float | None = None

    def start(self) -> None:
        """The count starts now."""
        self._from = self._wheels.revolutions(self._channel)

    def stop(self) -> str:
        """The count ends now: the line a person would write down."""
        now = self._wheels.revolutions(self._channel)
        if now is None or self._from is None:
            return f"Simulated count: there is no simulated wheel on channel {self._channel}."
        counted = human_count(now - self._from, self._rng, error_sd=self._error_sd)
        return f"Simulated count: {counted:g} revolutions (forward positive)."


class SimulatedPlate:
    """A MOTORplate at ``address`` on a fake header, with wheels on it; see the module docstring.

    Attributes:
        chip: The fake GPIO chip; FRAME is its line :attr:`frame_offset`.
        spi: The fake SPI device the plate answers.
        device: The simulated plate.
        wheels: The simulated wheels.
        truth: The wheels it was made with.
        diameter_m: Their diameter in metres.
    """

    def __init__(
        self,
        clock: VirtualClock,
        *,
        wheels: Sequence[SimWheel] = DEFAULT_WHEELS,
        diameter_m: float = DEFAULT_DIAMETER_M,
        address: int = 0,
    ) -> None:
        self.clock = clock
        self.chip = FakeChip(clock)
        self.spi = FakeSpiDevice(clock)
        self.device = MotorPlateDevice(self.spi, clock, address=address)
        self.frame_offset = ORIN_NANO_HEADER.by_header(FRAME_PIN).offset
        self.device.attach(self.chip, self.frame_offset)
        self.wheels = SimWheels(self.device, self.spi, wheels, diameter_m, clock)
        self.truth = tuple(wheels)
        self.diameter_m = diameter_m

    def count_window(
        self, channel: int, rng: Draws, *, error_sd: float = COUNT_ERROR_SD
    ) -> CountWindow:
        """A count of the wheel on ``channel``, with counting errors drawn from ``rng``."""
        return CountWindow(self.wheels, channel, rng, error_sd)

    @contextmanager
    def pressing_ctrl_c(self, channel: int, *, reaction_s: float = REACTION_S) -> Iterator[None]:
        """While inside, raise :class:`KeyboardInterrupt` from the clock ``reaction_s`` after the
        wheel on ``channel`` starts from rest, as a person watching it would. A press due after the
        block ends is dropped."""
        armed = True

        def press() -> None:
            if armed:
                raise KeyboardInterrupt

        def started(started_channel: int) -> None:
            if armed and started_channel == channel:
                self.clock.schedule(self.clock.now_ns() + round(reaction_s * NS_PER_S), press)

        before, self.wheels.on_start = self.wheels.on_start, started
        try:
            yield
        finally:
            armed = False
            self.wheels.on_start = before

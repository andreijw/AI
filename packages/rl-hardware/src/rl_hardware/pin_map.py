"""A header's pins by number and by name, as data: which header pin is which line of which chip.

A 40-pin header has three numberings that are easy to confuse: the **header pin** (1 to 40, what is
printed on the board and in the wiring diagram), the chip's **line offset** (what
:class:`~rl_hardware.gpio.GpioChip` takes) and the **names** (the kernel's, such as ``PN.01``, and the
board's, such as ``GPIO12``). :class:`PinMap` holds a board's table and looks a pin up by any of
the three, refusing a pin that is not a GPIO (power, ground, I2C) with what it is. A board's table is
its own module (:mod:`~rl_hardware.orin_nano_pins`); this one knows no board.

The chip is named by its **label** (``tegra234-gpio``), not by its number: ``gpiochipN`` numbering can
change between boots and kernels.

Standard library only, so the module can move to a distribution of its own by a rename.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


class PinError(ValueError):
    """A pin that is not on the header, is not a GPIO, or has no such name; or a board that is not the
    one a table describes."""


@dataclass(frozen=True)
class Pin:
    """One GPIO pin of a header.

    Attributes:
        header_pin: The pin's number on the header, from 1.
        chip_label: The label of the chip whose line it is (not its ``gpiochipN`` number).
        offset: The line's offset on that chip.
        kernel_name: The name the kernel gives the line (``gpioinfo`` shows it).
        board_name: The name the board's documentation gives the pin.
        pwm_chip: The device name of the PWM controller the pin can be muxed to (``3280000.pwm``), if any.
        pwm_channel: The channel on that controller; set exactly when ``pwm_chip`` is.
    """

    header_pin: int
    chip_label: str
    offset: int
    kernel_name: str
    board_name: str
    pwm_chip: str | None = None
    pwm_channel: int | None = None

    def __post_init__(self) -> None:
        if (self.pwm_chip is None) != (self.pwm_channel is None):
            raise ValueError(
                f"Pin {self.header_pin}: a pwm chip and a pwm channel go together, got "
                f"{self.pwm_chip!r} and {self.pwm_channel!r}."
            )


class PinMap:
    """A header's GPIO pins and the pins that are not GPIOs.

    Args:
        pins: The GPIO pins. No two share a header pin, an offset or a name.
        non_gpio: Header pin number to what that pin is (``"I2C data"``), for the pins that are not GPIOs.

    Raises:
        ValueError: Two pins share a header pin, an offset, a kernel name or a board name, or a header
            pin is both a GPIO and not one.
    """

    def __init__(self, pins: Iterable[Pin], non_gpio: Mapping[int, str] | None = None) -> None:
        self.pins: tuple[Pin, ...] = tuple(sorted(pins, key=lambda pin: pin.header_pin))
        self.non_gpio: dict[int, str] = dict(non_gpio or {})
        self._by_header = self._index("header pin", lambda pin: pin.header_pin)
        self._by_offset = self._index("offset", lambda pin: (pin.chip_label, pin.offset))
        self._by_board = self._index("board name", lambda pin: pin.board_name)
        self._by_kernel = self._index("kernel name", lambda pin: pin.kernel_name)
        both = sorted(set(self._by_header) & set(self.non_gpio))
        if both:
            raise ValueError(f"Header pins {both} are both a GPIO and not a GPIO.")

    def _index(self, what: str, key) -> dict:
        index: dict = {}
        for pin in self.pins:
            if key(pin) in index:
                raise ValueError(f"Two pins share a {what} ({key(pin)!r}): a pin is listed twice.")
            index[key(pin)] = pin
        return index

    def by_header(self, header_pin: int) -> Pin:
        """The pin at ``header_pin`` on the header.

        Raises:
            PinError: It is not a GPIO (the message says what it is), or not on the header.
        """
        if header_pin in self._by_header:
            return self._by_header[header_pin]
        if header_pin in self.non_gpio:
            raise PinError(f"Header pin {header_pin} is {self.non_gpio[header_pin]}, not a GPIO.")
        raise PinError(f"Header pin {header_pin} is not a pin of this header.")

    def by_board_name(self, name: str) -> Pin:
        """The pin the board calls ``name`` (``GPIO12``).

        Raises:
            PinError: No pin has that board name.
        """
        if name not in self._by_board:
            raise PinError(f"No pin is called {name!r} on this board.")
        return self._by_board[name]

    def by_kernel_name(self, name: str) -> Pin:
        """The pin whose line the kernel calls ``name`` (``PN.01``).

        Raises:
            PinError: No pin has that kernel name.
        """
        if name not in self._by_kernel:
            raise PinError(f"No pin's line is called {name!r} by the kernel.")
        return self._by_kernel[name]

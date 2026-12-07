"""The Jetson Orin Nano developer kit's 40-pin header as data, and a guard that the board is one.

The 22 GPIO pins come from NVIDIA's Jetson.GPIO 2.1.13 (``gpio_pin_data.py``, ``JETSON_ORIN_NX_PIN_DEFS``,
which it also uses for the Orin Nano; MIT licence, copyright NVIDIA CORPORATION) and were checked
against ``gpioinfo gpiochip0`` on an Orin Nano Developer Kit (Super) on 2026-12-03: every kernel name
was the name of the line at that offset. All are lines of ``tegra234-gpio``. The other 18 pins are the
standard 40-pin layout's power, ground, I2C and UART pins (to check against the carrier board's
specification); they are not GPIOs here.

Three of the pins can be muxed to a PWM controller (15, 32 and 33); whether the pinmux is set so, is
not known from here (``/opt/nvidia/jetson-io``). The table is for an Orin Nano or Orin NX module on a
p3768 or p3509 carrier: :func:`check_board` refuses any other board, so a pin table is never applied to a
board it does not describe.

Standard library only, as :mod:`~rl_hardware.pin_map`.
"""

import re
from pathlib import Path

from rl_hardware.pin_map import Pin, PinError, PinMap

CHIP_LABEL = "tegra234-gpio"

COMPATIBLE_PATH = Path("/proc/device-tree/compatible")

# NVIDIA's compatible strings for these modules on these carriers (Jetson.GPIO's compats_jetson_orins_nx
# and compats_jetson_orins_nano), as one pattern. A module p3767-0000 to 0005, a carrier p3768 or p3509.
_ORIN_NANO_OR_NX = re.compile(r"nvidia,p3(?:768|509)-0000\+p3767-000[0-5](?:-super)?")

_PINS = [
    # header pin, line offset, kernel name, board name, pwm controller, pwm channel
    (7, 144, "PAC.06", "GPIO09", None, None),
    (11, 112, "PR.04", "UART1_RTS", None, None),
    (12, 50, "PH.07", "I2S0_SCLK", None, None),
    (13, 122, "PY.00", "SPI1_SCK", None, None),
    (15, 85, "PN.01", "GPIO12", "3280000.pwm", 0),
    (16, 126, "PY.04", "SPI1_CS1", None, None),
    (18, 125, "PY.03", "SPI1_CS0", None, None),
    (19, 135, "PZ.05", "SPI0_MOSI", None, None),
    (21, 134, "PZ.04", "SPI0_MISO", None, None),
    (22, 123, "PY.01", "SPI1_MISO", None, None),
    (23, 133, "PZ.03", "SPI0_SCK", None, None),
    (24, 136, "PZ.06", "SPI0_CS0", None, None),
    (26, 137, "PZ.07", "SPI0_CS1", None, None),
    (29, 105, "PQ.05", "GPIO01", None, None),
    (31, 106, "PQ.06", "GPIO11", None, None),
    (32, 41, "PG.06", "GPIO07", "32e0000.pwm", 0),
    (33, 43, "PH.00", "GPIO13", "32c0000.pwm", 0),
    (35, 53, "PI.02", "I2S0_FS", None, None),
    (36, 113, "PR.05", "UART1_CTS", None, None),
    (37, 124, "PY.02", "SPI1_MOSI", None, None),
    (38, 52, "PI.01", "I2S0_SDIN", None, None),
    (40, 51, "PI.00", "I2S0_SDOUT", None, None),
]  # fmt: skip

_NON_GPIO = {
    **dict.fromkeys((1, 17), "3.3 V power"),
    **dict.fromkeys((2, 4), "5 V power"),
    **dict.fromkeys((6, 9, 14, 20, 25, 30, 34, 39), "ground"),
    3: "I2C data (bus 7)",
    5: "I2C clock (bus 7)",
    27: "I2C data (bus 1)",
    28: "I2C clock (bus 1)",
    8: "UART transmit",
    10: "UART receive",
}

ORIN_NANO_HEADER = PinMap(
    (
        Pin(header, CHIP_LABEL, offset, kernel, board, pwm_chip, pwm_channel)
        for header, offset, kernel, board, pwm_chip, pwm_channel in _PINS
    ),
    _NON_GPIO,
)


def check_board(compatible_path: Path = COMPATIBLE_PATH) -> str:
    """Check that this machine is a Jetson Orin Nano or NX on a carrier this header table describes.

    Args:
        compatible_path: The device tree's ``compatible`` file (null-separated strings); a parameter
            for tests.

    Returns:
        The compatible string that matched.

    Raises:
        PinError: The file cannot be read, or none of its strings is one of those boards'.
    """
    try:
        raw = Path(compatible_path).read_bytes()
    except OSError as error:
        raise PinError(f"Cannot read {compatible_path} to check the board: {error}.") from None
    strings = [s for s in raw.decode("ascii", errors="replace").split("\0") if s]
    for string in strings:
        if _ORIN_NANO_OR_NX.fullmatch(string):
            return string
    raise PinError(
        f"This is not a Jetson Orin Nano or NX on a p3768 or p3509 carrier (compatible: {strings}): "
        "the pin table does not describe it."
    )

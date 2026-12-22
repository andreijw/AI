"""The robot code's own drivers on the virtual robot's emulated hardware: an
:class:`~rl_hardware.hcsr04.HcSr04` on each sonar's pins and an :class:`~rl_hardware.led.Led` on each
LED's, by the names the robot model gives them, as a robot's own assembly would make them on its chip.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from rl_hardware.hcsr04 import HcSr04, HcSr04Settings
from rl_hardware.led import Led

if TYPE_CHECKING:
    from rl_hardware.virtual.robot import VirtualRobot


@contextlib.contextmanager
def robot_drivers(robot: VirtualRobot) -> Iterator[tuple[dict[str, HcSr04], dict[str, Led]]]:
    """The ``(sonars, leds)`` drivers on ``robot``'s chip, by name, released afterwards unless the
    robot closed first (an error or a stop in :meth:`VirtualRobot.advance
    <rl_hardware.virtual.robot.VirtualRobot.advance>`): its chip released their lines."""

    def unless_closed(close: Callable[[], None]) -> Callable[[], None]:
        return lambda: None if robot.closed else close()

    with contextlib.ExitStack() as stack:
        sonars = {}
        for name, (trigger, echo) in robot.sonar_pins.items():
            sonars[name] = HcSr04(robot.chip, robot.clock, HcSr04Settings(trigger, echo))
            stack.callback(unless_closed(sonars[name].close))
        leds = {}
        for name, offset in robot.led_pins.items():
            leds[name] = Led.on_chip(robot.chip, offset, robot.clock)
            stack.callback(unless_closed(leds[name].close))
        yield sonars, leds

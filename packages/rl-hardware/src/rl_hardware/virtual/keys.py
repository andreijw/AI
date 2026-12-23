"""The viewer's keys as a command source for the arbiter (:mod:`rl_hardware.runtime.arbiter`).

:class:`KeySource` is a robot step that reads the viewer's key codes (:data:`~rl_hardware.virtual.\
key_script.KEYS`) from :attr:`Sensors.events <rl_hardware.runtime.contract.Sensors.events>`, in the
order pressed, and asks for what they mean:

- Up / Down and Left / Right nudge a :class:`KeyTarget`, a speed and turn rate held between presses;
  while the target is not zero the keys ask for it every tick, and once both are back at zero they ask
  for nothing, which hands the drive back (to the explorer, under ``--explore``);
- Enter stops (and zeroes the target), Home resumes;
- End plays a pattern on a light.

The target is zeroed whenever the drive is halted, by Enter or by any other source, and the arrows are
dropped while it is: after a resume the keys stay still until a new key. (An exploring step carries on
along its path after a resume; the keys do not.)

The target counts whole steps, so taking away the presses that were added leaves exactly zero: three
additions of 0.05 and three subtractions leave 1.4e-17 in floating point, which would never hand the
drive back.

Standard library and :mod:`rl_hardware` only: no SLAM, no MuJoCo.
"""

import math

from rl_hardware.led import Pattern
from rl_hardware.runtime.contract import Outputs, Sensors
from rl_hardware.values import check_positive, is_whole
from rl_hardware.virtual.key_script import KEYS

_NAMES = {code: name for name, code in KEYS.items()}
_SPEED = {"forward": 1, "back": -1}
_TURN = {"left": 1, "right": -1}


class KeyTarget:
    """A target ``(v, omega)`` nudged a step per key press, in whole steps, within limits.

    Args:
        step_v: Speed change per key, m/s.
        step_omega: Turn-rate change per key, rad/s.
        max_v: The speed's limit either way.
        max_omega: The turn rate's limit either way.

    Raises:
        ValueError: A value that is not a positive finite number.
    """

    def __init__(
        self,
        step_v: float = 0.05,
        step_omega: float = 0.25,
        max_v: float = 0.5,
        max_omega: float = 3.0,
    ) -> None:
        for name, value in (
            ("step_v", step_v),
            ("step_omega", step_omega),
            ("max_v", max_v),
            ("max_omega", max_omega),
        ):
            check_positive("KeyTarget", name, value)
        self._step = (step_v, step_omega)
        self._max = (max_v, max_omega)
        # The most steps either way: enough to reach the limit, which clips the last one.
        self._limit = tuple(
            math.ceil(top / step - 1e-9) for top, step in zip(self._max, self._step, strict=True)
        )
        self._counts = [0, 0]

    def nudge(self, name: str) -> None:
        """One press of ``"forward"``, ``"back"``, ``"left"`` or ``"right"``; others do nothing."""
        for axis, signs in enumerate((_SPEED, _TURN)):
            if name in signs:
                limit = self._limit[axis]
                self._counts[axis] = min(max(self._counts[axis] + signs[name], -limit), limit)

    def zero(self) -> None:
        """Back to standing still."""
        self._counts = [0, 0]

    @property
    def at_zero(self) -> bool:
        """Whether the target is standing still."""
        return self._counts == [0, 0]

    @property
    def command(self) -> tuple[float, float]:
        """The target ``(v, omega)``, within the limits."""
        v, omega = (
            min(max(count * step, -top), top)
            for count, step, top in zip(self._counts, self._step, self._max, strict=True)
        )
        return v, omega


class KeySource:
    """The viewer's keys as a robot step for the arbiter (see the module docstring).

    Args:
        target: The speed and turn rate the arrows nudge.
        blink: The pattern End plays.
        light: The light it plays on; None for a robot without one (End does nothing).
    """

    def __init__(self, target: KeyTarget, blink: Pattern, light: str | None) -> None:
        self._target = target
        self._blink = blink
        self._light = light

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's request from the keys pressed since the last."""
        target = self._target
        halted = sensors.drive_halted
        if halted:
            target.zero()
        halt = resume = blink = False
        for event in sensors.events:
            name = _NAMES.get(event) if is_whole(event) else None
            if name == "halt":
                halt = halted = True
                target.zero()
            elif name == "resume":
                resume, halted = True, False
            elif name == "blink":
                blink = True
            elif name is not None and not halted:
                target.nudge(name)
        lights: dict[str, Pattern | bool] = {}
        if blink and self._light is not None:
            lights[self._light] = self._blink
        command = None if target.at_zero else target.command
        return Outputs(command=command, halt=halt, resume=resume, lights=lights)

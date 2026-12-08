"""A wheel's speed for a duty: a dead zone, a line up to full speed, a breakaway and inversion.

:class:`MotorModel` is one direction of one motor, stateless: the speed a duty gives once the wheel
turns. :class:`WheelTruth` is a whole wheel as a simulation's truth: a model for each sign of duty, whether
it is wired backward, and its breakaway: static friction holds a wheel at rest until the duty passes its
dead zone by ``breakaway_margin``, and once turning it keeps turning down to the dead zone, so it needs
the state ``turning``. The virtual robot (:mod:`rl_hardware.virtual`) and the simulated MOTORplate's
wheels (:mod:`rl_hardware.motorplate_sim`) use them; the calibration fits the same model
(:mod:`rl_hardware.drive_calibration`).

Standard library only.
"""

import math
from dataclasses import dataclass

DUTY_TOLERANCE = 1e-9  # 0.1 + 0.05 is 0.15000000000000002: a duty of 0.15 must still start it


@dataclass(frozen=True)
class MotorModel:
    """The motors' truth: the wheel speed a duty gives, which may differ from what
    :class:`~rl_hardware.drive.DriveParams` believes (a calibration error to emulate).

    Args:
        max_wheel_speed: Wheel rim speed at full duty in m/s (> 0, finite).
        dead_zone: Duty size below which the wheel does not turn, in ``[0, 1)``.

    Raises:
        ValueError: A speed that is not positive and finite, or a dead zone outside ``[0, 1)``.
    """

    max_wheel_speed: float
    dead_zone: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.max_wheel_speed) and self.max_wheel_speed > 0.0):
            raise ValueError(
                f"MotorModel max_wheel_speed must be positive and finite, got {self.max_wheel_speed}."
            )
        if not 0.0 <= self.dead_zone < 1.0:
            raise ValueError(f"MotorModel dead_zone must be in [0, 1), got {self.dead_zone}.")

    def speed(self, duty: float) -> float:
        """The wheel rim speed in m/s for ``duty`` in [-1, 1]: 0 inside the dead zone, then linear
        up to ``max_wheel_speed`` at full duty."""
        size = min(abs(duty), 1.0)
        if size <= self.dead_zone:
            return 0.0
        rim = (size - self.dead_zone) / (1.0 - self.dead_zone) * self.max_wheel_speed
        return math.copysign(rim, duty)


@dataclass(frozen=True)
class WheelTruth:
    """One wheel as a simulation's truth.

    Args:
        positive: The wheel's line for positive duties.
        negative: Its line for negative duties.
        inverted: Whether a positive duty turns it backward (it is wired or mounted the other way).
        breakaway_margin: How far past its dead zone a duty must be to start it from rest, >= 0;
            the dead zone plus it stays below 1 in each direction.

    Raises:
        ValueError: A margin that is negative, not finite, or reaches full duty.
    """

    positive: MotorModel
    negative: MotorModel
    inverted: bool = False
    breakaway_margin: float = 0.0

    def __post_init__(self) -> None:
        top = max(self.positive.dead_zone, self.negative.dead_zone) + self.breakaway_margin
        if not (
            math.isfinite(self.breakaway_margin) and self.breakaway_margin >= 0.0 and top < 1.0
        ):
            raise ValueError(
                "WheelTruth breakaway_margin must be >= 0 and keep each dead zone plus it below 1, "
                f"got {self.breakaway_margin}."
            )

    def speed(self, duty: float, *, turning: bool) -> tuple[float, bool]:
        """The wheel's rim speed for ``duty`` in m/s, positive the way that moves the robot forward,
        and whether it turns: from rest (``turning`` false) only at the dead zone plus the
        breakaway margin or more; turning, down to just above the dead zone. ``turning`` means
        turning the way ``duty`` drives it: a caller reversing a turning wheel passes false."""
        model = self.positive if duty > 0 else self.negative
        size = abs(duty)
        margin = 0.0 if turning else self.breakaway_margin
        if size <= model.dead_zone or size - model.dead_zone < margin - DUTY_TOLERANCE:
            return 0.0, False
        rim = model.speed(duty)
        return (-rim if self.inverted else rim), True

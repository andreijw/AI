"""The clock a steering runs on: a robot step (:class:`~rl_hardware.runtime.contract.RobotStep`) that
turns the wheels' travel and the lidar's scans into commands through a :class:`Steering`, such as
the exploring loop or the go-to loop.

A steering is tuned for one control period (its follower's ``dt``), so :class:`SteeringStep` keeps a
grid of its own, anchored at its first tick, whatever the runner's period: it steps the steering on
the first tick at or after each grid time that brings a new scan, then moves to the next grid time
after that tick (a late step skips the times it missed; the phase is kept). A 20 ms runner still
steps it every 100 ms. The wheels' travel of every tick in between, halted ones included, is added
up and given to the next step.

**What it sends.** Every tick it sends the steering's last command again, which keeps the drive's
watchdog fed. While the drive is halted it sends nothing and does not step, so the steering's
budgets wait; the next scan once resumed and due steps it. With no scan for ``scan_timeout_ns`` it
asks for a stop until one comes; once the steering says it has ended it asks for a stop every tick
and never steps it again. The travel after that is kept (:attr:`SteeringStep.travel_since_end`): it
tells how far the robot has gone since the steering's last estimate, for instance under the keys.

Imports NumPy and the runtime's contract only: no SLAM, no planner.
"""

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from rl_hardware.runtime.contract import FloatArray, Outputs, Sensors
from rl_hardware.values import check_positive_int

_STOP = (0.0, 0.0)


class Steering(Protocol):
    """What a :class:`SteeringStep` steps."""

    @property
    def status(self) -> str:
        """Where it stands, in its own words."""
        ...

    @property
    def ended(self) -> bool:
        """Whether it has ended: it is not stepped again."""
        ...

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> tuple[float, float]:
        """This period's ``(v, omega)`` from the encoders' travel since the last step and a scan."""
        ...


class SteeringStep:
    """Steps ``steering`` on its own grid (see the module docstring).

    Args:
        steering: Turns each step's travel and scan into a command.
        period_ns: The grid: the period the steering is tuned for.
        scan_timeout_ns: How long without a new scan before the step asks for a stop.

    Raises:
        ValueError: A period or timeout that is not a positive whole number.
    """

    def __init__(self, steering: Steering, period_ns: int, scan_timeout_ns: int) -> None:
        check_positive_int("SteeringStep", "period_ns", period_ns)
        check_positive_int("SteeringStep", "scan_timeout_ns", scan_timeout_ns)
        self._steering = steering
        self._period_ns = period_ns
        self._scan_timeout_ns = scan_timeout_ns
        self._due_ns: int | None = None  # the next grid time; None before the first tick
        self._last_scan_ns = 0
        self._travel = np.zeros(2)
        self._command: tuple[float, float] = _STOP
        self._steps = 0

    @property
    def steering(self) -> Steering:
        """The steering (read it; :meth:`step` is its only caller)."""
        return self._steering

    @property
    def status(self) -> str:
        """The steering's status."""
        return self._steering.status

    @property
    def ended(self) -> bool:
        """Whether the steering has ended."""
        return self._steering.ended

    @property
    def steps(self) -> int:
        """How many times the steering has been stepped."""
        return self._steps

    @property
    def travel_since_end(self) -> FloatArray:
        """``(left, right)`` wheel travel in metres since the steering's last step, once it has
        ended; zero before (a copy)."""
        return self._travel.copy() if self.ended else np.zeros(2)

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's command (see the module docstring)."""
        if self._due_ns is None:
            self._due_ns = self._last_scan_ns = now_ns
        if sensors.wheel_travel is not None:
            self._travel = self._travel + sensors.wheel_travel
        if sensors.scan is not None:
            self._last_scan_ns = now_ns
        if self.ended:
            return Outputs(command=_STOP)
        if sensors.drive_halted:  # the budgets wait
            return Outputs()
        if sensors.scan is not None and now_ns >= self._due_ns:
            self._command = self._step(sensors.scan)
            periods = (now_ns - self._due_ns) // self._period_ns + 1
            self._due_ns += periods * self._period_ns
            if self.ended:
                return Outputs(command=_STOP)
        if now_ns - self._last_scan_ns >= self._scan_timeout_ns:
            return Outputs(command=_STOP)
        return Outputs(command=self._command)

    def _step(self, scan: FloatArray) -> tuple[float, float]:
        travel, self._travel = self._travel, np.zeros(2)
        self._steps += 1
        return self._steering.step(travel, scan)

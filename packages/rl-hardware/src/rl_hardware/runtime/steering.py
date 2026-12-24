"""The clock a steering runs on: a robot step (:class:`~rl_hardware.runtime.contract.RobotStep`) that
turns the wheels' travel and the lidar's scans into commands through a :class:`Steering`, such as
the exploring loop or the go-to loop.

A steering is tuned for one control period (its follower's ``dt``), so :class:`SteeringStep` keeps a
grid of its own, anchored at its first tick, whatever the runner's period: it steps the steering on
the first tick at or after each grid time that brings a new scan, then moves to the next grid time
after that tick (a late step skips the times it missed; the phase is kept). A 20 ms runner still
steps it every 100 ms. The wheels' travel of every tick in between, halted ones included, is added
up and given to the next step (:meth:`SteeringStep.discard_travel` drops it: the robot was carried).

**What it sends.** Every tick it sends the steering's last command again, which keeps the drive's
watchdog fed. While the drive is halted it sends nothing and does not step, so the steering's
budgets wait; the next scan once resumed and due steps it. Given a ``perceive``, a halted tick that
is due and brings a scan hands it the travel and the scan instead, on the same grid, so a map and an
estimate follow the robot while it is halted (the brake's roll, a push) without a step. With no scan
for ``scan_timeout_ns`` it asks for a stop until one comes; once the steering says it has ended it
asks for a stop every tick and never steps or perceives it again.

Imports NumPy and the runtime's contract only: no SLAM, no planner.
"""

from collections.abc import Callable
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
        perceive: Takes the travel and scan of a halted tick that is due, in place of a step; None
            for none (a halted tick then only adds up the travel).

    Raises:
        ValueError: A period or timeout that is not a positive whole number.
    """

    def __init__(
        self,
        steering: Steering,
        period_ns: int,
        scan_timeout_ns: int,
        *,
        perceive: Callable[[FloatArray, FloatArray], None] | None = None,
    ) -> None:
        check_positive_int("SteeringStep", "period_ns", period_ns)
        check_positive_int("SteeringStep", "scan_timeout_ns", scan_timeout_ns)
        self._steering = steering
        self._perceive = perceive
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

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's command (see the module docstring)."""
        if self._due_ns is None:
            self._due_ns = self._last_scan_ns = now_ns
        if sensors.wheel_travel is not None:
            self._travel = self._travel + np.asarray(sensors.wheel_travel, dtype=np.float64)
        if sensors.scan is not None:
            self._last_scan_ns = now_ns
        if self.ended:
            return Outputs(command=_STOP)
        scan = sensors.scan if now_ns >= self._due_ns else None
        if sensors.drive_halted:  # the budgets wait
            if scan is not None and self._perceive is not None:
                self._perceive(self._take_travel(now_ns), np.asarray(scan, dtype=np.float64))
            return Outputs()
        if scan is not None:
            travel = self._take_travel(now_ns)
            self._steps += 1
            self._command = self._steering.step(travel, scan)
            if self.ended:
                return Outputs(command=_STOP)
        if now_ns - self._last_scan_ns >= self._scan_timeout_ns:
            return Outputs(command=_STOP)
        return Outputs(command=self._command)

    def discard_travel(self) -> None:
        """Drop the travel added up toward the next step (the robot was carried, not driven)."""
        self._travel = np.zeros(2)

    def _take_travel(self, now_ns: int) -> FloatArray:
        """The travel since the last step or perceive, with the grid moved past ``now_ns`` (a late
        tick skips the grid times it missed; the phase is kept)."""
        travel, self._travel = self._travel, np.zeros(2)
        due_ns = self._due_ns if self._due_ns is not None else now_ns
        self._due_ns = due_ns + ((now_ns - due_ns) // self._period_ns + 1) * self._period_ns
        return travel

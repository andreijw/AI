"""The robot runtime: one step function for the virtual robot and the real one.

A robot's loop is a :class:`~rl_hardware.runtime.contract.RobotStep`: each tick it turns the time and
the :class:`~rl_hardware.runtime.contract.Sensors` into
:class:`~rl_hardware.runtime.contract.Outputs`, reading no clock and touching no hardware.
A runner (:mod:`~rl_hardware.runtime.runner`) reads the robot's
:class:`~rl_hardware.runtime.hardware.HardwareBundle`, calls the step once a period and applies what
it returns: :func:`~rl_hardware.runtime.runner.run_virtual` on a virtual clock, single-threaded, and
:func:`~rl_hardware.runtime.runner.run_robot` on the wall clock, with the motor signals turned into an
exit. Both leave the drive halted and the lights dark however the run ends. LED patterns advance
each tick without blocking (:mod:`~rl_hardware.runtime.lights`), and other threads reach the loop through an
:class:`~rl_hardware.runtime.contract.Inbox`. Several command sources share one drive through the
command arbiter (:mod:`~rl_hardware.runtime.arbiter`): a stop wins, then the safety reflex, the user
and autonomy.

Importing this package loads no SLAM, no planner and no virtual robot (``tests/test_import_footprint.py``).
"""

from rl_hardware.runtime.arbiter import Arbiter, ArbiterStep, Decision, Outcome, Priority
from rl_hardware.runtime.contract import Inbox, Outputs, RobotStep, Sensors
from rl_hardware.runtime.hardware import (
    Actuator,
    HardwareBundle,
    Reader,
    ScanReader,
    Ticked,
)
from rl_hardware.runtime.lights import PatternPlayer
from rl_hardware.runtime.runner import (
    DEFAULT_PERIOD_NS,
    Overrun,
    RunParams,
    RunReport,
    VirtualWorld,
    check_watchdog,
    next_deadline,
    run_robot,
    run_virtual,
)
from rl_hardware.runtime.steering import SteeringStep

__all__ = [
    "DEFAULT_PERIOD_NS",
    "Actuator",
    "Arbiter",
    "ArbiterStep",
    "Decision",
    "HardwareBundle",
    "Inbox",
    "Outcome",
    "Outputs",
    "Overrun",
    "PatternPlayer",
    "Priority",
    "Reader",
    "RobotStep",
    "RunParams",
    "RunReport",
    "ScanReader",
    "Sensors",
    "SteeringStep",
    "Ticked",
    "VirtualWorld",
    "check_watchdog",
    "next_deadline",
    "run_robot",
    "run_virtual",
]

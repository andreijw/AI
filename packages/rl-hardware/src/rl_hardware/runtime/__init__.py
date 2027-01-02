"""The robot runtime: one step function for the virtual robot and the real one.

A robot's loop is a :class:`~rl_hardware.runtime.contract.RobotStep`: each tick it turns the time and
the :class:`~rl_hardware.runtime.contract.Sensors` into
:class:`~rl_hardware.runtime.contract.Outputs`, reading no clock and touching no hardware.
A runner (:mod:`~rl_hardware.runtime.runner`) reads the robot's
:class:`~rl_hardware.runtime.hardware.HardwareBundle`, calls the step once a period and applies what
it returns: :func:`~rl_hardware.runtime.runner.run_virtual` on a virtual clock, single-threaded, and
:func:`~rl_hardware.runtime.runner.run_robot` on the wall clock, with the motor signals turned into an
exit. Both leave the drive halted, the actuators that can stop stopped, the speaker silent and the
lights dark however the run ends. LED patterns and sounds advance each tick without blocking
(:mod:`~rl_hardware.runtime.lights`, :mod:`~rl_hardware.runtime.sound`), and other threads reach the
loop through an :class:`~rl_hardware.runtime.contract.Inbox`. Several command sources share one drive through the
command arbiter (:mod:`~rl_hardware.runtime.arbiter`): a stop wins, then the safety reflex, the user
and autonomy. The task executive (:mod:`~rl_hardware.runtime.executive`) runs a list of tasks over one
step, each timed and reported, with a safe state after a failure, and tasks added as the run goes, by events
(:mod:`~rl_hardware.runtime.events`) too.

Importing this package loads no SLAM, no planner and no virtual robot (``tests/test_import_footprint.py``).
"""

from rl_hardware.runtime.arbiter import Arbiter, ArbiterStep, Decision, Outcome, Priority
from rl_hardware.runtime.contract import Inbox, Outputs, RobotStep, Sensors, Silence
from rl_hardware.runtime.events import AtStart, ExploreAgain
from rl_hardware.runtime.executive import (
    Append,
    EventTask,
    Executive,
    ExecutiveState,
    Order,
    Refusal,
    Refused,
    Replace,
    Task,
    TaskEnd,
    TaskReport,
    TaskResult,
)
from rl_hardware.runtime.hardware import (
    Actuator,
    HardwareBundle,
    Reader,
    ScanReader,
    Stoppable,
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
from rl_hardware.runtime.sound import SoundPlayer
from rl_hardware.runtime.steering import SteeringStep

__all__ = [
    "DEFAULT_PERIOD_NS",
    "Actuator",
    "Append",
    "Arbiter",
    "ArbiterStep",
    "AtStart",
    "Decision",
    "EventTask",
    "Executive",
    "ExecutiveState",
    "ExploreAgain",
    "HardwareBundle",
    "Inbox",
    "Order",
    "Outcome",
    "Outputs",
    "Overrun",
    "PatternPlayer",
    "Priority",
    "Reader",
    "Refusal",
    "Refused",
    "Replace",
    "RobotStep",
    "RunParams",
    "RunReport",
    "ScanReader",
    "Sensors",
    "Silence",
    "SoundPlayer",
    "SteeringStep",
    "Stoppable",
    "Task",
    "TaskEnd",
    "TaskReport",
    "TaskResult",
    "Ticked",
    "VirtualWorld",
    "check_watchdog",
    "next_deadline",
    "run_robot",
    "run_virtual",
]

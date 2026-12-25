"""What the robot's loop is told that is neither a sensor reading nor a command source's request:
events posted to the run's :class:`~rl_hardware.runtime.contract.Inbox`, read from
:attr:`Sensors.events <rl_hardware.runtime.contract.Sensors.events>` by the steps they concern.

- :class:`AtStart`: the robot stands at its configured start pose again (the virtual robot's Reset,
  a person carrying the robot back). The SLAM session re-anchors there
  (:class:`~rl_hardware.runtime.explore.SlamSession`), and an exploration that had ended goes on.
- :class:`ExploreAgain`: explore again, from where the robot is, on the map so far, after the rest
  of the list (the virtual robot's Insert key). Voice's "robot explore" is not one: it comes as a
  :class:`~rl_hardware.voice.events.Heard`, handed to
  :func:`~rl_hardware.runtime.explore.explore_order`, and replaces the running task.

The executive's ``event_tasks`` turn either into an order (:class:`~rl_hardware.runtime.executive.Executive`;
:func:`~rl_hardware.runtime.explore.exploring_events`): an exploration appended, or for Insert while
one runs or waits a refusal, recorded.

Each carries the time it was posted, on the run's clock. Standard library only.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class AtStart:
    """The robot stands at its configured start pose again, since ``time_ns``."""

    time_ns: int


@dataclass(frozen=True)
class ExploreAgain:
    """Explore again, asked at ``time_ns``."""

    time_ns: int

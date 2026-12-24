"""rl_hardware.runtime.steering: the clock a steering runs on. ``SteeringStep`` steps a steering on
its own grid, keeps the drive's watchdog fed, stops on a scan timeout and for good once the steering
says it has ended, and, given a ``perceive``, hands it the halted ticks' travel and scans.

The exploring step runs on it too: ``tests/test_runtime_explore.py`` holds the grid's cases."""

import numpy as np
import pytest

from rl_hardware.runtime import Sensors, SteeringStep

MS = 1_000_000
PERIOD_NS = 100 * MS
TIMEOUT_NS = 300 * MS
FORWARD = (0.3, 0.0)


class Steering:
    """Answers ``FORWARD``; ``ended`` turns True after ``steps_to_end`` steps. Its status never
    says so: the step reads ``ended``."""

    def __init__(self, steps_to_end=None):
        self.steps_to_end = steps_to_end
        self.calls = []

    @property
    def status(self):
        return "driving"

    @property
    def ended(self):
        return self.steps_to_end is not None and len(self.calls) >= self.steps_to_end

    def step(self, wheel_travel, readings):
        self.calls.append(np.array(wheel_travel, dtype=float))
        return FORWARD


def ticks(step, sensors_by_ms):
    return [step.step(now_ms * MS, sensors) for now_ms, sensors in sensors_by_ms]


def scan():
    return np.full(4, 1.0)


def test_a_20ms_runner_steps_the_steering_every_period_and_sends_its_command_every_tick():
    steering = Steering()
    step = SteeringStep(steering, PERIOD_NS, TIMEOUT_NS)
    outputs = ticks(
        step,
        [(t, Sensors(scan=scan(), wheel_travel=np.array([0.01, 0.01]))) for t in range(0, 320, 20)],
    )
    assert len(steering.calls) == 4 and step.steps == 4, "at 0, 100, 200 and 300 ms"
    np.testing.assert_allclose(steering.calls[1], [0.05, 0.05])
    assert all(out.command == FORWARD for out in outputs)
    assert step.status == "driving" and step.steering is steering


def test_a_steering_that_says_it_has_ended_is_not_stepped_and_stopped_for_good():
    steering = Steering(steps_to_end=0)
    step = SteeringStep(steering, PERIOD_NS, TIMEOUT_NS)
    outputs = ticks(step, [(t, Sensors(scan=scan())) for t in range(0, 300, 100)])
    assert steering.calls == [] and step.ended
    assert [out.command for out in outputs] == [(0.0, 0.0)] * 3


def test_halted_ticks_neither_step_nor_perceive_without_a_perceive():
    steering = Steering()
    step = SteeringStep(steering, PERIOD_NS, TIMEOUT_NS)
    outputs = ticks(step, [(t, Sensors(scan=scan(), drive_halted=True)) for t in (0, 100, 200)])
    assert steering.calls == [] and step.steps == 0
    assert [out.command for out in outputs] == [None] * 3, "nothing sent while halted"


class Perceived:
    """A ``perceive`` that keeps what it was given."""

    def __init__(self):
        self.calls = []

    def __call__(self, wheel_travel, readings):
        self.calls.append((np.array(wheel_travel, dtype=float), np.array(readings, dtype=float)))


def test_a_halted_grid_tick_is_perceived_not_stepped_and_sends_nothing():
    """The steering's budget waits, but its map and estimate follow the robot (the brake's roll, a
    push): the travel since the last step and the scan go to ``perceive``, on the grid."""
    steering, perceived = Steering(), Perceived()
    step = SteeringStep(steering, PERIOD_NS, TIMEOUT_NS, perceive=perceived)
    travel = np.array([0.01, 0.02])
    outputs = ticks(
        step,
        [
            (0, Sensors(scan=scan(), wheel_travel=travel)),  # stepped
            (50, Sensors(wheel_travel=travel, drive_halted=True)),  # off the grid
            (100, Sensors(scan=scan(), wheel_travel=travel, drive_halted=True)),  # perceived
            (150, Sensors(scan=scan(), wheel_travel=travel, drive_halted=True)),  # not yet due
            (200, Sensors(scan=scan(), wheel_travel=travel)),  # stepped again
        ],
    )
    assert len(steering.calls) == 2 and step.steps == 2, "a perceived tick is no step"
    assert len(perceived.calls) == 1
    np.testing.assert_allclose(perceived.calls[0][0], 2 * travel, err_msg="50 and 100 ms")
    np.testing.assert_allclose(steering.calls[1], 2 * travel, err_msg="150 and 200 ms")
    assert [out.command for out in outputs] == [FORWARD, None, None, None, FORWARD]


def test_an_ended_steering_is_not_perceived_either():
    steering, perceived = Steering(steps_to_end=0), Perceived()
    step = SteeringStep(steering, PERIOD_NS, TIMEOUT_NS, perceive=perceived)
    ticks(step, [(0, Sensors(scan=scan(), drive_halted=True))])
    assert perceived.calls == []


@pytest.mark.parametrize(("period_ns", "timeout_ns"), [(0, TIMEOUT_NS), (PERIOD_NS, 0), (1.5, 2)])
def test_a_period_or_timeout_that_is_not_a_positive_integer_is_refused(period_ns, timeout_ns):
    with pytest.raises(ValueError):
        SteeringStep(Steering(), period_ns, timeout_ns)

"""rl_hardware.runtime.steering: the clock a steering runs on. ``SteeringStep`` steps a steering on
its own grid, keeps the drive's watchdog fed, stops on a scan timeout and for good once the steering
says it has ended, and adds up the wheels' travel after that.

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


def test_the_travel_since_the_end_is_zero_before_it_and_adds_up_after_it():
    steering = Steering(steps_to_end=2)
    step = SteeringStep(steering, PERIOD_NS, TIMEOUT_NS)
    ticks(
        step,
        [
            (0, Sensors(scan=scan(), wheel_travel=np.array([0.02, 0.02]))),
            (50, Sensors(wheel_travel=np.array([0.01, 0.0]))),  # before the ending step
        ],
    )
    np.testing.assert_array_equal(step.travel_since_end, [0.0, 0.0], "travel waiting for a step")
    ticks(
        step,
        [
            (100, Sensors(scan=scan(), wheel_travel=np.array([0.01, 0.0]))),  # it ends here
            (200, Sensors(scan=scan(), wheel_travel=np.array([0.04, -0.04]))),
            (300, Sensors(wheel_travel=np.array([0.02, 0.01]), drive_halted=True)),
        ],
    )
    np.testing.assert_allclose(steering.calls[1], [0.02, 0.0], err_msg="the end step's travel")
    np.testing.assert_allclose(step.travel_since_end, [0.06, -0.03])
    assert step.travel_since_end is not step.travel_since_end, "a copy each time"


@pytest.mark.parametrize(("period_ns", "timeout_ns"), [(0, TIMEOUT_NS), (PERIOD_NS, 0), (1.5, 2)])
def test_a_period_or_timeout_that_is_not_a_positive_integer_is_refused(period_ns, timeout_ns):
    with pytest.raises(ValueError):
        SteeringStep(Steering(), period_ns, timeout_ns)

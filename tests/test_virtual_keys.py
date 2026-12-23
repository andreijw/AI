"""The viewer's keys as a command source for the arbiter (``rl_hardware.virtual.keys``): the arrow keys
nudge a target speed and turn rate held between presses, Enter stops, Home resumes and End blinks.

The source is a robot step: its outputs are its request to the arbiter, a command only while the
target is not zero, so bringing both back to zero hands the drive back.
"""

import pytest

from rl_hardware.led import Pattern
from rl_hardware.runtime import Outputs, Sensors
from rl_hardware.virtual.key_script import KEYS
from rl_hardware.virtual.keys import KeySource, KeyTarget

BLINK = Pattern.blink(5.0, repeat=2)


def pressed(*names, halted=False, extra=()):
    return Sensors(events=(*(KEYS[name] for name in names), *extra), drive_halted=halted)


def source(light="status", **target):
    return KeySource(KeyTarget(**target), BLINK, light)


# --- The target ---------------------------------------------------------------------------------------


def test_the_arrows_nudge_the_target_a_step_per_press():
    target = KeyTarget(step_v=0.05, step_omega=0.25)
    for name in ("forward", "forward", "left"):
        target.nudge(name)
    assert target.command == pytest.approx((0.1, 0.25))
    for name in ("back", "back", "back", "right", "right"):
        target.nudge(name)
    assert target.command == pytest.approx((-0.05, -0.25)), "backward below zero"


def test_back_to_zero_is_exactly_zero_however_many_presses_it_took():
    target = KeyTarget(step_v=0.05, step_omega=0.25)
    for name in ["forward"] * 3 + ["back"] * 3 + ["left"] * 7 + ["right"] * 7:
        target.nudge(name)
    # Adding 0.05 three times and taking it away three times leaves 1.4e-17 in floating point.
    assert target.command == (0.0, 0.0)
    assert target.at_zero


def test_the_target_stops_at_its_limits_and_comes_back_a_step_at_a_time():
    target = KeyTarget(step_v=0.05, step_omega=0.25, max_v=0.12, max_omega=0.5)
    for _ in range(10):
        target.nudge("forward")
        target.nudge("right")
    assert target.command == pytest.approx((0.12, -0.5)), "never past the limits"
    target.nudge("back")
    target.nudge("left")
    assert target.command == pytest.approx((0.1, -0.25)), "one step back from the limit"


def test_a_target_refuses_steps_and_limits_that_are_not_positive():
    with pytest.raises(ValueError, match="step_v"):
        KeyTarget(step_v=0.0)
    with pytest.raises(ValueError, match="max_omega"):
        KeyTarget(max_omega=-1.0)


# --- The source -----------------------------------------------------------------------------------


def test_the_keys_ask_for_nothing_until_an_arrow_is_pressed():
    keys = source()
    assert keys.step(0, Sensors()) == Outputs()
    assert keys.step(0, pressed("forward")) == Outputs(command=pytest.approx((0.05, 0.0)))


def test_the_keys_ask_for_their_target_every_tick_and_hand_back_at_zero():
    keys = source()
    keys.step(0, pressed("forward", "forward"))
    assert keys.step(1, Sensors()).command == pytest.approx((0.1, 0.0)), "held between presses"
    assert keys.step(2, pressed("back")).command == pytest.approx((0.05, 0.0))
    assert keys.step(3, pressed("back")).command is None, "at zero the keys let the drive go"


@pytest.mark.parametrize(
    ("key", "halt", "resume"), [("halt", True, False), ("resume", False, True)]
)
def test_enter_stops_and_home_resumes(key, halt, resume):
    outputs = source().step(0, pressed(key))
    assert (outputs.halt, outputs.resume) == (halt, resume)
    assert outputs.command is None and outputs.lights == {}


def test_enter_zeroes_the_target():
    keys = source()
    keys.step(0, pressed("forward"))
    assert keys.step(1, pressed("halt")) == Outputs(halt=True)
    assert keys.step(2, pressed("resume")) == Outputs(resume=True), "still after the resume"


def test_the_arrows_are_dropped_while_halted():
    keys = source()
    assert keys.step(0, pressed("forward", halted=True)) == Outputs()
    assert keys.step(1, pressed("halt", "left")) == Outputs(halt=True), "after an Enter, too"


def test_home_then_an_arrow_in_one_tick_drives():
    outputs = source().step(0, pressed("resume", "forward", halted=True))
    assert outputs.resume and outputs.command == pytest.approx((0.05, 0.0))


def test_enter_home_and_an_arrow_on_one_tick_ask_for_all_three_and_the_stop_wins_later():
    keys = source()
    outputs = keys.step(0, pressed("halt", "resume", "forward"))
    assert outputs.halt and outputs.resume, "the arbiter lets the stop win"
    assert outputs.command == pytest.approx((0.05, 0.0)), "the arrow came after Home"
    assert keys.step(1, Sensors(drive_halted=True)).command is None, "halted: the speed is dropped"


def test_after_anothers_stop_the_keys_stay_still_until_a_new_key():
    keys = source()
    keys.step(0, pressed("forward", "forward"))
    assert keys.step(1, Sensors(drive_halted=True)).command is None, "someone else stopped it"
    assert keys.step(2, Sensors()).command is None, "resumed: the old speed is gone"
    assert keys.step(3, pressed("forward")).command == pytest.approx((0.05, 0.0))


def test_end_blinks_the_light_and_the_keys_drive_on():
    keys = source()
    keys.step(0, pressed("forward"))
    outputs = keys.step(1, pressed("blink"))
    assert outputs.lights == {"status": BLINK}
    assert outputs.command == pytest.approx((0.05, 0.0)) and not outputs.halt


def test_end_without_a_light_does_nothing():
    assert source(light=None).step(0, pressed("blink")) == Outputs()


def test_other_events_are_left_alone():
    keys = source()
    assert keys.step(0, pressed(extra=("a voice intent", 999, 265.0))) == Outputs()
    assert keys.step(1, pressed("forward", "forward")).command == pytest.approx((0.1, 0.0)), (
        "each press counts, two in one tick included"
    )

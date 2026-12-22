"""rl_hardware.gpio_cli: the read-only `list` of the header's pins and what holds them."""

import os
import signal

import pytest

from rl_hardware import gpio_cli
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER
from tests import gpiod_stub
from tests.gpiod_stub import Direction, Kernel, tegra234_line_names
from tests.helpers import needs_posix_signals

COMPATIBLE = b"nvidia,p3768-0000+p3767-0005-super\0nvidia,p3767-0005\0nvidia,tegra234\0"


@pytest.fixture
def robot(monkeypatch, tmp_path):
    """A /dev with the Orin Nano's two chips, a board file that says Orin Nano, and a kernel."""
    (tmp_path / "gpiochip0").touch()
    (tmp_path / "gpiochip1").touch()
    compatible = tmp_path / "compatible"
    compatible.write_bytes(COMPATIBLE)
    kernel = Kernel(
        {
            str(tmp_path / "gpiochip0"): (CHIP_LABEL, tegra234_line_names()),
            str(tmp_path / "gpiochip1"): ("tegra234-gpio-aon", [f"PAA.{i:02d}" for i in range(8)]),
        }
    )
    gpiod_stub.install(kernel, monkeypatch)
    kernel.path = str(tmp_path / "gpiochip0")
    # The blink runs on a virtual clock: its steps are exact, whatever the machine is doing.
    kernel.clock = VirtualClock()
    kernel.args = {"dev_dir": str(tmp_path), "compatible_path": compatible, "clock": kernel.clock}
    return kernel


def run(robot, capsys, argv=("list",)):
    code = gpio_cli.main(list(argv), **robot.args)
    out = capsys.readouterr()
    return code, out.out, out.err


def row(text, header_pin):
    return next(line for line in text.splitlines() if line.split()[:1] == [str(header_pin)])


def test_list_prints_every_pin_of_the_header_once_in_order(robot, capsys):
    code, out, err = run(robot, capsys)
    assert code == 0 and err == ""
    pins = [int(line.split()[0]) for line in out.splitlines() if line.split()[:1][0].isdigit()]
    assert pins == list(range(1, 41))


def test_a_gpio_pin_shows_its_line_names_pwm_channel_and_that_it_is_free(robot, capsys):
    _, out, _ = run(robot, capsys)
    text = row(out, 15)
    for part in ("85", "PN.01", "GPIO12", "3280000.pwm", "free"):
        assert part in text
    assert "pwm" not in row(out, 29).replace("free", "")


def test_a_pin_that_is_not_a_gpio_says_what_it_is(robot, capsys):
    _, out, _ = run(robot, capsys)
    assert "I2C" in row(out, 3) and "ground" in row(out, 6) and "5 V" in row(out, 2)


def test_a_held_line_shows_who_holds_it(robot, capsys):
    robot.hold_in_kernel(robot.path, ORIN_NANO_HEADER.by_header(12).offset)
    holder = robot.module().Chip(robot.path)
    request = holder.request_lines({85: None}, consumer="my-robot")
    try:
        _, out, _ = run(robot, capsys)
    finally:
        request.release()
    assert "used by kernel" in row(out, 12)
    assert "used by my-robot" in row(out, 15)


def test_a_line_whose_name_is_not_the_one_in_the_table_is_flagged(robot, capsys):
    robot.lines[robot.path][144].name = "PXX.99"
    _, out, _ = run(robot, capsys)
    assert "MISMATCH" in row(out, 7) and "PXX.99" in row(out, 7)
    assert "MISMATCH" not in row(out, 15)


def test_list_requests_no_line_at_all(robot, capsys):
    """The listing only reads: no line is ever requested, as an input or an output."""
    run(robot, capsys)
    assert [e for e in robot.events if e[0] != "release"] == []


def test_on_another_board_it_refuses_before_opening_the_chip(robot, capsys):
    robot.args["compatible_path"].write_bytes(b"raspberrypi,4-model-b\0")
    code, out, err = run(robot, capsys)
    assert code == 2 and out == "" and "not a Jetson Orin" in err


def test_without_gpiod_it_says_which_extra_to_install(robot, capsys, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "gpiod", None)
    code, _, err = run(robot, capsys)
    assert code == 2 and "rl-hardware[gpio]" in err


def test_a_chip_nobody_may_open_says_to_join_the_gpio_group(robot, capsys):
    robot.denied.add(robot.path)
    code, _, err = run(robot, capsys)
    assert code == 2 and "gpio group" in err


def test_a_command_it_does_not_have_is_a_usage_error(robot, capsys):
    with pytest.raises(SystemExit) as raised:
        gpio_cli.main(["pwm", "--pin", "15"], **robot.args)
    assert raised.value.code == 2


# --- blink: the one command that drives a pin --------------------------------------------------

PIN_29 = ORIN_NANO_HEADER.by_header(29)  # line 105, GPIO01
QUICK = ("--hz", "200", "--seconds", "0.05")  # 10 blinks of 5 ms


def blink(robot, capsys, *extra):
    return run(robot, capsys, ("blink", *extra))


def line_events(robot, offset=PIN_29.offset):
    return [e for e in robot.events if e[1] == offset]


@pytest.mark.parametrize("missing", [(), ("--pin", "29"), ("--hz", "2")])
def test_blink_needs_an_explicit_pin_and_rate(robot, capsys, missing):
    with pytest.raises(SystemExit) as raised:
        gpio_cli.main(["blink", *missing], **robot.args)
    assert raised.value.code == 2
    assert "required" in capsys.readouterr().err
    assert robot.events == [] and robot.sets == []


@pytest.mark.parametrize(
    "bad",
    [
        ("--hz", "0"),
        ("--hz", "nan"),
        ("--hz", "inf"),
        ("--hz", "-2"),
        ("--hz", "abc"),
        ("--duty", "0"),
        ("--duty", "1"),
        ("--duty", "nan"),
        ("--seconds", "0"),
        ("--seconds", "-1"),
        ("--seconds", "nan"),
        ("--seconds", "inf"),
    ],
)
def test_blink_refuses_a_rate_duty_or_time_that_is_not_a_usable_number(robot, capsys, bad):
    args = {"--pin": "29", "--hz": "200", "--seconds": "0.05"} | {bad[0]: bad[1]}
    with pytest.raises(SystemExit) as raised:
        gpio_cli.main(["blink", *(a for kv in args.items() for a in kv)], **robot.args)
    assert raised.value.code == 2
    assert bad[0] in capsys.readouterr().err, "the message names the argument"
    assert robot.events == [], "nothing was requested"


def test_blink_says_which_pin_and_line_it_drives_and_toggles_it_at_the_rate(robot, capsys):
    code, out, err = blink(robot, capsys, "--pin", "29", *QUICK)
    assert code == 0 and err == ""
    assert "pin 29" in out and f"line {PIN_29.offset}" in out and PIN_29.kernel_name in out
    levels = [level for _, level in robot.sets]
    assert levels[:20] == [True, False] * 10 and not any(levels[20:]), "then dark"
    assert robot.lines[robot.path][PIN_29.offset].level is False


def test_blink_waits_on_the_clock_it_is_given_and_toggles_at_exact_multiples_of_its_steps(
    robot, capsys
):
    times = []
    robot.on_set = lambda offset, level: times.append(robot.clock.now_ns())
    blink(robot, capsys, "--pin", "29", *QUICK)
    assert times[:20] == [k * 2_500_000 for k in range(20)], "200 Hz is 2.5 ms steps"
    assert robot.clock.now_ns() == 50_000_000, "ten blinks and not a nanosecond more"


def test_blink_releases_the_line_after_driving_it_dark(robot, capsys):
    blink(robot, capsys, "--pin", "29", *QUICK)
    events = line_events(robot)
    assert events[0][0] == "request" and events[-1] == ("release", PIN_29.offset)
    assert ("reconfigure", PIN_29.offset, Direction.INPUT) in events
    assert robot.lines[robot.path][PIN_29.offset].request is None


def test_blink_requests_only_the_one_line(robot, capsys):
    blink(robot, capsys, "--pin", "29", *QUICK)
    assert {e[1] for e in robot.events} == {PIN_29.offset}


def test_an_active_low_blink_ends_with_the_pin_high(robot, capsys):
    blink(robot, capsys, "--pin", "29", *QUICK, "--active-low")
    assert [level for _, level in robot.sets][:2] == [False, True]
    assert robot.sets[-1] == (PIN_29.offset, True)


def test_blink_refuses_a_line_something_holds_and_requests_nothing(robot, capsys):
    holder = robot.module().Chip(robot.path)
    request = holder.request_lines({PIN_29.offset: None}, consumer="my-robot")
    try:
        robot.events.clear()
        code, out, err = blink(robot, capsys, "--pin", "29", *QUICK)
        events, sets = list(robot.events), list(robot.sets)
    finally:
        request.release()
    assert code == 2 and out == "" and "my-robot" in err
    assert events == [] and sets == []


def test_blink_refuses_a_pin_that_is_not_a_gpio(robot, capsys):
    code, _, err = blink(robot, capsys, "--pin", "3", *QUICK)
    assert code == 2 and "I2C" in err and robot.events == []


def test_blink_refuses_a_pin_that_is_not_on_the_header(robot, capsys):
    code, _, err = blink(robot, capsys, "--pin", "41", *QUICK)
    assert code == 2 and "not a pin" in err and robot.events == []


def test_blink_on_another_board_drives_nothing(robot, capsys):
    robot.args["compatible_path"].write_bytes(b"raspberrypi,4-model-b\0")
    code, _, err = blink(robot, capsys, "--pin", "29", *QUICK)
    assert code == 2 and "not a Jetson Orin" in err and robot.events == []


def test_ctrl_c_stops_the_blink_dark_and_released(robot, capsys):
    def interrupt(offset, level):
        if len(robot.sets) == 3:
            raise KeyboardInterrupt

    robot.on_set = interrupt
    code, out, err = blink(robot, capsys, "--pin", "29", "--hz", "200", "--seconds", "5")
    assert code == 130 and "interrupted" in err and "interrupted" not in out
    assert robot.sets[-1] == (PIN_29.offset, False)
    assert robot.lines[robot.path][PIN_29.offset].request is None


@needs_posix_signals
@pytest.mark.parametrize(("name", "code"), [("SIGTERM", 143), ("SIGHUP", 129)])
def test_a_terminating_signal_leaves_the_blink_dark_and_released(robot, capsys, name, code):
    def signalled(offset, level):
        if len(robot.sets) == 3:
            os.kill(os.getpid(), signal.Signals[name])

    robot.on_set = signalled
    with pytest.raises(SystemExit) as raised:
        gpio_cli.main(["blink", "--pin", "29", "--hz", "200", "--seconds", "5"], **robot.args)
    assert raised.value.code == code
    assert robot.sets[-1] == (PIN_29.offset, False)
    assert robot.lines[robot.path][PIN_29.offset].request is None


def test_the_listing_is_still_read_only_after_blink_exists(robot, capsys):
    run(robot, capsys)
    assert robot.sets == []

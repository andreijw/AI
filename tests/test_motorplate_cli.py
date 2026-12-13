"""rl_hardware.motorplate_cli: `probe` and `stop` on a simulated Orin Nano with a simulated MOTORplate."""

import itertools
import math
import os
import re
import signal

import pytest

from rl_hardware import motorplate_cli
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_spi import FakeSpiDevice
from rl_hardware.motorplate import MotorPlate
from rl_hardware.motorplate_device import MotorPlateDevice
from rl_hardware.motorplate_sim import DEFAULT_DIAMETER_M, DEFAULT_WHEELS
from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER
from rl_hardware.spi import SpiError
from tests import gpiod_stub
from tests.gpiod_stub import Kernel, tegra234_line_names

COMPATIBLE = b"nvidia,p3768-0000+p3767-0005-super\0nvidia,p3767-0005\0nvidia,tegra234\0"
FRAME = ORIN_NANO_HEADER.by_header(22).offset
MOTOR_COMMANDS = {0x30, 0x31, 0x33, 0x3A, 0x3B, 0x3C, 0x3D}


@pytest.fixture
def robot(monkeypatch, tmp_path):
    """An Orin Nano whose header has a MOTORplate at address 0 on SPI 0, chip select 1."""
    (tmp_path / "gpiochip0").touch()
    compatible = tmp_path / "compatible"
    compatible.write_bytes(COMPATIBLE)
    clock = VirtualClock()
    kernel = Kernel({str(tmp_path / "gpiochip0"): (CHIP_LABEL, tegra234_line_names())})
    gpiod_stub.install(kernel, monkeypatch)
    spi = FakeSpiDevice(clock)
    device = MotorPlateDevice(spi, clock)
    kernel.on_set = lambda offset, value: (
        device.frame_changed(value, clock.now_ns()) if offset == FRAME else None
    )
    opened = []

    def open_spi(bus, cs):
        opened.append((bus, cs))
        return spi

    robot = type("Robot", (), {})()
    robot.kernel, robot.path, robot.spi, robot.device, robot.opened = (
        kernel,
        str(tmp_path / "gpiochip0"),
        spi,
        device,
        opened,
    )
    robot.args = {
        "dev_dir": str(tmp_path),
        "compatible_path": compatible,
        "clock": clock,
        "open_spi": open_spi,
    }
    return robot


def run(robot, capsys, *argv):
    code = motorplate_cli.main(list(argv), **robot.args)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_probe_reports_the_boards_address_id_and_revisions(robot, capsys):
    code, out, _ = run(robot, capsys, "probe")
    assert code == 0
    assert "address 0" in out
    assert robot.device.ident in out
    assert "hardware 1.0" in out and "firmware 1.3" in out
    assert "/dev/spidev0.1" in out and "pin 22" in out


def test_probe_opens_spi_0_chip_select_1_by_default_and_another_when_asked(robot, capsys):
    run(robot, capsys, "probe")
    run(robot, capsys, "probe", "--bus", "1", "--cs", "0")
    assert robot.opened == [(0, 1), (1, 0)]


def test_probe_starts_no_motor(robot, capsys):
    run(robot, capsys, "probe")
    assert {f.command for f in robot.device.frames} & MOTOR_COMMANDS == set()


def test_probe_gives_back_the_frame_line_and_the_spi_device(robot, capsys):
    run(robot, capsys, "probe")
    assert robot.kernel.lines[robot.path][FRAME].request is None
    assert robot.spi.closed


def test_stop_resets_the_board_and_stops_all_four_motors(robot, capsys):
    robot.device.run(motor=2, clockwise=True, speed=639, increment=65)
    code, out, _ = run(robot, capsys, "stop")
    assert code == 0
    assert robot.device.duty(2) == 0.0
    assert sorted(f.p1 for f in robot.device.frames if f.command == 0x32) == [0, 1, 2, 3]
    assert "stopped" in out


def test_a_board_that_does_not_answer_is_reported_with_what_to_check(robot, capsys):
    code, _, err = run(robot, capsys, "probe", "--address", "3")
    assert code == 2
    assert "No MOTORplate answers at address 3" in err


def test_a_frame_line_another_process_holds_says_to_stop_that_process_first(robot, capsys):
    robot.kernel.hold_in_kernel(robot.path, FRAME)
    code, _, err = run(robot, capsys, "stop")
    assert code == 2
    assert "pin 22" in err and "another process" in err
    assert robot.spi.transfers == []


def test_on_another_board_it_refuses_before_opening_anything(robot, capsys, tmp_path):
    other = tmp_path / "other"
    other.write_bytes(b"raspberrypi,5-model-b\0brcm,bcm2712\0")
    robot.args["compatible_path"] = other
    code, _, err = run(robot, capsys, "probe")
    assert code == 2
    assert robot.opened == []


def test_an_spi_device_that_cannot_be_opened_is_reported(robot, capsys):
    def no_spi(bus, cs):
        raise SpiError("/dev/spidev0.1 does not exist: enable SPI0 with jetson-io")

    robot.args["open_spi"] = no_spi
    code, _, err = run(robot, capsys, "probe")
    assert code == 2
    assert "jetson-io" in err
    assert robot.kernel.lines[robot.path][FRAME].request is None


@pytest.mark.parametrize(
    "argv",
    [
        ["probe", "--address", "8"],
        ["spin"],
        [],
        ["probe", "--cs", "x"],
        ["probe", "--cs", "2"],
        ["stop", "--bus", "2"],
    ],
)
def test_a_bad_command_line_is_a_usage_error(robot, capsys, argv):
    with pytest.raises(SystemExit) as raised:
        motorplate_cli.main(argv, **robot.args)
    assert raised.value.code == 2


# --- spin: one wheel, the wheels lifted ------------------------------------------------------------

SPEED_CMD, CONFIG_CMD = 0x33, 0x30
MS = 1_000_000


def raw(frame):
    return ((frame.p1 & 0x03) << 8) | frame.p2


def spin(robot, capsys, *extra):
    return run(robot, capsys, "spin", "--channel", "2", "--yes-wheels-lifted", *extra)


@pytest.mark.parametrize(
    "argv",
    [
        ["spin", "--channel", "2", "--duty", "0.5", "--seconds", "2"],  # no --yes-wheels-lifted
        ["spin", "--channel", "4", "--duty", "0.5", "--seconds", "2", "--yes-wheels-lifted"],
        ["spin", "--channel", "2", "--duty", "1.5", "--seconds", "2", "--yes-wheels-lifted"],
        ["spin", "--channel", "2", "--duty", "0", "--seconds", "2", "--yes-wheels-lifted"],
        ["spin", "--channel", "2", "--duty", "0.5", "--seconds", "61", "--yes-wheels-lifted"],
        ["spin", "--channel", "2", "--duty", "0.5", "--seconds", "0", "--yes-wheels-lifted"],
        ["spin", "--channel", "2", "--duty", "0.5", "--yes-wheels-lifted"],  # no --seconds
        [
            "spin",
            "--channel",
            "2",
            "--duty",
            "0.3",
            "--breakaway",
            "--step",
            "0",
            "--yes-wheels-lifted",
        ],
        *(  # options a breakaway would ignore
            ["spin", "--channel", "2", "--duty", "0.3", "--breakaway", option, "1"]
            + ["--yes-wheels-lifted"]
            for option in ("--seconds", "--ramp", "--settle")
        ),
        *(  # a typo must not run a lifted motor for minutes
            ["spin", "--channel", "2", "--duty", "0.3", "--seconds", "2", option, "61"]
            + ["--yes-wheels-lifted"]
            for option in ("--ramp", "--settle", "--hold")
        ),
    ],
)
def test_spin_refuses_without_the_wheels_lifted_or_with_values_out_of_range(robot, capsys, argv):
    with pytest.raises(SystemExit) as raised:
        motorplate_cli.main(argv, **robot.args)
    assert raised.value.code == 2
    assert robot.opened == []


def test_spin_ramps_up_from_rest_rather_than_starting_at_the_duty(robot, capsys):
    spin(robot, capsys, "--duty", "0.5", "--seconds", "2")
    config = next(f for f in robot.device.frames if f.command == CONFIG_CMD)
    assert 0 < raw(config) < 512 // 4
    speeds = [raw(f) for f in robot.device.frames if f.command == SPEED_CMD]
    climb = speeds[: speeds.index(512) + 1]
    assert climb == sorted(climb)


def test_spin_holds_the_duty_writing_every_period_through_the_settle_and_the_count(robot, capsys):
    code, out, _ = spin(robot, capsys, "--duty", "0.5", "--seconds", "2")
    assert code == 0
    held = [f for f in robot.device.frames if f.command == SPEED_CMD and raw(f) == 512]
    assert 140 <= len(held) <= 160  # 1 s settle + 2 s counted, every 20 ms
    gaps = [b.time_ns - a.time_ns for a, b in itertools.pairwise(held)]
    assert max(gaps) < 25 * MS
    assert "count from" in out and "stop counting" in out
    assert robot.device.duty(3) == 0.0


def test_spin_settles_for_the_time_asked(robot, capsys):
    spin(robot, capsys, "--duty", "0.5", "--seconds", "2", "--settle", "3")
    held = [f for f in robot.device.frames if f.command == SPEED_CMD and raw(f) == 512]
    assert 240 <= len(held) <= 260  # 3 s settle + 2 s counted, every 20 ms


def test_a_spin_of_the_longest_allowed_time_runs(robot, capsys):
    clock = robot.args["clock"]
    start = clock.now_ns()
    code, out, _ = spin(robot, capsys, "--duty", "0.3", "--seconds", "60")
    assert code == 0
    assert "for 60 s" in out
    assert clock.now_ns() - start >= 61_500 * MS  # the ramp, the settle and the whole count


def test_spin_says_when_to_count_on_the_clock_it_runs_on(robot, capsys):
    _, out, _ = spin(robot, capsys, "--duty", "-0.4", "--seconds", "3")
    assert "duty -0.4" in out and "3 s" in out


def test_ctrl_c_during_a_spin_stops_the_motor(robot, capsys):
    clock = robot.args["clock"]

    def interrupt():
        raise KeyboardInterrupt

    clock.schedule(clock.now_ns() + 1_500 * MS, interrupt)
    code, _, err = spin(robot, capsys, "--duty", "0.5", "--seconds", "10")
    assert code == 130
    assert robot.device.duty(3) == 0.0
    assert "interrupted" in err


@pytest.mark.parametrize("sign", ["", "-"])
def test_breakaway_steps_the_duty_up_until_told_the_wheel_turned(robot, capsys, sign):
    clock = robot.args["clock"]

    def wheel_turned():
        raise KeyboardInterrupt

    # Opening takes about 100 ms (the reset); then a step of 0.05 every 0.5 s: 0.05, 0.10, 0.15 ...
    clock.schedule(clock.now_ns() + 1_300 * MS, wheel_turned)
    code, out, _ = spin(
        robot, capsys, "--breakaway", "--duty", f"{sign}0.4", "--step", "0.05", "--hold", "0.5"
    )
    assert code == 0
    assert f"breakaway at duty {sign}0.15" in out
    assert robot.device.duty(3) == 0.0


def test_breakaway_that_reaches_its_limit_says_the_wheel_never_started(robot, capsys):
    code, out, _ = spin(
        robot, capsys, "--breakaway", "--duty", "-0.2", "--step", "0.05", "--hold", "0.1"
    )
    assert code == 0
    assert "did not start up to duty -0.2" in out
    assert "duty -0.05\n" in out  # each step as written


def test_a_breakaway_whose_step_does_not_reach_the_duty_names_the_last_duty_written(robot, capsys):
    _, out, _ = spin(
        robot, capsys, "--breakaway", "--duty", "0.4", "--step", "0.3", "--hold", "0.1"
    )
    assert "did not start up to duty 0.3" in out
    assert robot.device.duty(3) == 0.0


def test_the_tool_loads_no_numpy_so_stop_starts_at_once():
    import subprocess
    import sys

    code = "import sys; import rl_hardware.motorplate_cli; print('numpy' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.stdout.strip() == "False", result.stderr


# --- --simulate: the same commands on a simulated plate with wheels (TESTING.md MOT-0) ------------


@pytest.fixture
def desk(tmp_path):
    """A machine with no header at all: --simulate must never look for one."""

    def no_spi(bus, cs):
        raise AssertionError("--simulate opened an SPI device")

    return {
        "dev_dir": str(tmp_path),  # no gpiochip in it
        "compatible_path": tmp_path / "missing",  # not an Orin Nano
        "clock": VirtualClock(),
        "open_spi": no_spi,
    }


def simulate(desk, capsys, *argv):
    code = motorplate_cli.main([*argv, "--simulate"], **desk)
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.mark.parametrize("command", ["probe", "stop"])
def test_probe_and_stop_run_on_the_simulated_plate_and_say_so(desk, capsys, command):
    code, out, _ = simulate(desk, capsys, command)
    assert code == 0
    assert out.startswith("SIMULATED")
    assert "simulated plate" in out


def test_a_simulated_spin_prints_the_count_a_person_would_make(desk, capsys):
    code, out, _ = simulate(
        desk,
        capsys,
        "spin",
        "--channel",
        "2",
        "--duty",
        "0.8",
        "--seconds",
        "10",
        "--yes-wheels-lifted",
        "--seed",
        "3",
    )
    assert code == 0
    (left,) = [w for w in DEFAULT_WHEELS if w.channel == 2]
    speed, _ = left.truth.speed(0.8, turning=True)
    expected = speed * 10 / (math.pi * DEFAULT_DIAMETER_M)
    count = float(re.search(r"Simulated count: (-?[\d.]+) revolutions", out).group(1))
    assert count == pytest.approx(expected, abs=1.0)
    assert out.index("count from now") < out.index("Now stop counting") < out.index("Simulated")
    assert "seed 3" in out


def test_the_inverted_simulated_wheel_counts_negative_for_a_positive_duty(desk, capsys):
    _, out, _ = simulate(
        desk,
        capsys,
        "spin",
        "--channel",
        "3",
        "--duty",
        "0.8",
        "--seconds",
        "5",
        "--yes-wheels-lifted",
    )
    assert re.search(r"Simulated count: -[\d.]+ revolutions", out)


def test_a_simulated_breakaway_stops_itself_a_reaction_after_the_wheel_starts(desk, capsys):
    code, out, _ = simulate(
        desk,
        capsys,
        "spin",
        "--channel",
        "2",
        "--duty",
        "0.6",
        "--breakaway",
        "--step",
        "0.01",
        "--hold",
        "0.5",
        "--yes-wheels-lifted",
    )
    assert code == 0
    (left,) = [w for w in DEFAULT_WHEELS if w.channel == 2]
    starts = left.truth.positive.dead_zone + left.truth.breakaway_margin
    duty = float(re.search(r"breakaway at duty (-?[\d.]+)", out).group(1))
    assert starts - 1e-9 <= duty <= starts + 0.01 + 1e-9  # the step it started on (0.2 s < 0.5 s)


def test_a_simulated_breakaway_on_the_last_step_ends_normally_with_the_motors_stopped(desk, capsys):
    (left,) = [w for w in DEFAULT_WHEELS if w.channel == 2]
    starts = round(left.truth.positive.dead_zone + left.truth.breakaway_margin, 2)
    code, out, err = simulate(
        desk,
        capsys,
        "spin",
        "--channel",
        "2",
        "--duty",
        f"{starts}",
        "--breakaway",
        "--step",
        "0.01",
        "--hold",
        "0.1",
        "--yes-wheels-lifted",
    )
    assert code == 0, err
    assert f"did not start up to duty {starts:g}" in out  # the window closed before the press


def test_a_simulated_spin_on_a_channel_with_no_wheel_says_so(desk, capsys):
    code, out, _ = simulate(
        desk,
        capsys,
        "spin",
        "--channel",
        "0",
        "--duty",
        "0.5",
        "--seconds",
        "1",
        "--yes-wheels-lifted",
    )
    assert code == 0
    assert "no simulated wheel on channel 0" in out


@pytest.mark.parametrize(
    "argv",
    [
        ["probe", "--fast"],  # --fast without --simulate
        [
            "spin",
            "--channel",
            "2",
            "--duty",
            "0.5",
            "--seconds",
            "1",
            "--yes-wheels-lifted",
            "--seed",
            "1",
        ],  # --seed without --simulate
        ["probe", "--seed", "1", "--simulate"],  # --seed is the spin's only
        [
            "spin",
            "--channel",
            "2",
            "--duty",
            "0.3",
            "--breakaway",
            "--yes-wheels-lifted",
            "--simulate",
            "--seed",
            "1",
        ],  # a breakaway counts nothing
    ],
)
def test_the_simulation_s_options_are_refused_where_they_mean_nothing(desk, argv):
    with pytest.raises(SystemExit) as raised:
        motorplate_cli.main(argv, **desk)
    assert raised.value.code == 2


@pytest.mark.parametrize(("fast", "paced"), [(True, False), (False, True)])
def test_the_simulation_keeps_pace_with_the_wall_clock_unless_fast(
    desk, capsys, monkeypatch, fast, paced
):
    made = []

    class Spy(VirtualClock):  # a paced clock that does not wait, so the test does not
        def __init__(self):
            super().__init__()
            made.append(self)

    monkeypatch.setattr(motorplate_cli, "PacedClock", Spy)
    argv = ["probe", "--simulate", *(["--fast"] if fast else [])]
    assert motorplate_cli.main(argv, **{**desk, "clock": None}) == 0
    assert bool(made) == paced


POSIX = pytest.mark.skipif(os.name != "posix", reason="needs POSIX signals")


def signal_at(robot, name, when):
    """Send this process the signal ``name`` in the first frame ``when(tx)`` picks. Without a handler
    it is an error instead: the signal would end or suspend the test run."""
    number, peer, sent = signal.Signals[name], robot.spi.peer, []

    def peer_then_signal(tx):
        reply = peer(tx)
        if not sent and when(tx):
            assert callable(signal.getsignal(number)), f"{name} is not handled"
            sent.append([robot.device.duty(motor) for motor in range(1, 5)])
            os.kill(os.getpid(), number)
        return reply

    robot.spi.connect(peer_then_signal)
    return sent


@POSIX
@pytest.mark.parametrize(
    "name", ["SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT", "SIGTSTP", "SIGTTIN", "SIGTTOU"]
)
def test_a_signal_that_would_end_or_suspend_the_tool_stops_the_spinning_motor(robot, capsys, name):
    """Ctrl-Z (SIGTSTP) used to suspend the tool, and Ctrl-backslash (SIGQUIT) to kill it, with the
    motor running: the board has no failsafe. SIGTTIN and SIGTTOU suspend a background job that uses
    the terminal."""
    number = signal.Signals[name]
    before = signal.getsignal(number)
    sent = signal_at(robot, name, lambda tx: tx[1:2] == bytes([SPEED_CMD]))
    try:
        code, _, _ = spin(robot, capsys, "--duty", "0.5", "--seconds", "2")
    except SystemExit as exit_:
        code = exit_.code
    assert code == 128 + number
    assert sent[0][2] > 0.0  # motor 3, channel 2, was running
    assert [robot.device.duty(motor) for motor in range(1, 5)] == [0.0] * 4
    assert robot.spi.closed
    assert signal.getsignal(number) == before


@POSIX
def test_a_signal_while_the_plate_opens_gives_the_line_and_the_device_back(robot, capsys):
    sent = signal_at(robot, "SIGTSTP", lambda tx: tx[1:2] == bytes([0x0F]))  # the RESET
    with pytest.raises(SystemExit):
        spin(robot, capsys, "--duty", "0.5", "--seconds", "2")
    assert sent and robot.spi.closed
    assert robot.kernel.lines[robot.path][FRAME].request is None


@POSIX
def test_a_second_signal_as_the_plates_close_begins_does_not_skip_it(robot, capsys, monkeypatch):
    """Ctrl-C and SIGTERM together. Nothing later could stop the motor: the chip's own block releases
    the FRAME line before the plate's exit hook runs."""
    leave, entered = MotorPlate.__exit__, []

    def interrupted(plate, *exc_info):
        entered.append(robot.device.duty(3))
        os.kill(os.getpid(), signal.SIGTERM)
        leave(plate, *exc_info)

    monkeypatch.setattr(MotorPlate, "__exit__", interrupted)
    signal_at(robot, "SIGINT", lambda tx: tx[1:2] == bytes([SPEED_CMD]))
    code, _, _ = spin(robot, capsys, "--duty", "0.5", "--seconds", "2")
    assert code == 130
    assert entered[0] > 0.0
    assert [robot.device.duty(motor) for motor in range(1, 5)] == [0.0] * 4
    assert robot.spi.closed

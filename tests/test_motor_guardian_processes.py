"""The motor guardian in real processes, on a plate that is a folder (tests/guardian_robot.py): a program
drives two wheels, dies or freezes, and the guardian stops them. No pin, SPI device or motor."""

import contextlib
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rl_hardware import motor_guardian
from rl_hardware.motors import MotorError
from tests.helpers import needs_linux_guardian

pytestmark = needs_linux_guardian

if sys.platform == "linux":
    from tests.guardian_robot import history

SCRIPT = Path(__file__).with_name("guardian_robot.py")
STOPPED = {"2": 0.0, "3": 0.0}


class Run:
    """The driving program and its guardian; both are gone when the test ends."""

    def __init__(self, folder, fault, stderr):
        self.folder = folder
        self.process = subprocess.Popen(
            [sys.executable, str(SCRIPT), "drive", str(folder), fault],
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
        )
        self.guardian = None

    def find_guardian(self):
        """The guardian's process, from the number its parent prints, held so that it cannot be
        another's by the time it is signalled."""
        self.guardian = os.pidfd_open(int(self.process.stdout.readline()))

    def wheels(self):
        seen = history(self.folder)
        return seen[-1][3] if seen else None

    def until(self, condition, what, seconds=10.0):
        deadline = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < deadline, (
                f"{what}; the plate took {history(self.folder)[-5:]}"
            )
            time.sleep(0.005)

    def until_driving(self):
        self.until(lambda: self.wheels() and all(self.wheels().values()), "the wheels never turned")

    def until_stopped(self):
        self.until(lambda: self.wheels() == STOPPED, "the wheels still turn")

    def guardian_gone(self, seconds=0.0):
        return bool(select.select([self.guardian], [], [], seconds)[0])

    def until_recovered(self):
        """The guardian's RESET stops the wheels; its STOPs are the next line of the log."""
        self.until(lambda: self.recovered() == ["reset", "stop"], "the guardian sent no STOPs")
        assert self.wheels() == STOPPED

    def recovered(self):
        return [what for _, who, what, _ in history(self.folder) if who == "guardian"]

    def end(self):
        self.process.kill()
        self.process.wait(10)
        if self.guardian is not None:
            with contextlib.suppress(ProcessLookupError):
                signal.pidfd_send_signal(self.guardian, signal.SIGKILL)
            os.close(self.guardian)
        for stream in (self.process.stdout, self.process.stderr):
            if stream is not None:
                stream.close()


@pytest.fixture
def start(tmp_path):
    runs = []

    def start(fault="none", stderr=subprocess.PIPE):
        runs.append(Run(tmp_path, fault, stderr))
        return runs[-1]

    yield start
    for run in runs:
        run.end()


def driving(start, fault="none", **options):
    run = start(fault, **options)
    run.find_guardian()
    run.until_driving()
    return run


def test_a_killed_program_leaves_stopped_wheels(start):
    run = driving(start)
    run.process.kill()
    run.until_recovered()
    assert run.guardian_gone(5), "and the guardian ends"
    assert "Stopped the motors" in run.process.stderr.read()


def test_a_suspended_program_is_killed_and_its_wheels_stopped(start):
    run = driving(start)
    run.process.send_signal(signal.SIGSTOP)
    run.until_recovered()
    assert run.process.wait(5) == -signal.SIGKILL


def test_a_crash_in_native_code_leaves_stopped_wheels(start):
    run = driving(start, "abort")
    assert run.process.wait(10) == -signal.SIGABRT
    run.until_recovered()


def test_a_motor_write_that_hangs_ends_with_stopped_wheels(start):
    run = driving(start, "hang")
    run.until_recovered()
    assert run.process.wait(5) == -signal.SIGKILL


def test_a_hang_in_the_very_first_write_ends_with_stopped_wheels(start):
    """The duty reached the plate, and no beat was ever sent."""
    run = start("first-write-hangs")
    run.find_guardian()
    run.until(lambda: run.wheels() and any(run.wheels().values()), "no wheel ever turned")
    run.until_recovered()
    assert run.process.wait(5) == -signal.SIGKILL


def test_a_program_that_works_on_after_its_drive_closed_is_left_alone(start):
    run = driving(start, "linger")
    assert run.process.wait(10) == 0
    assert run.guardian_gone(5)
    assert run.wheels() == STOPPED and run.recovered() == []


@pytest.mark.parametrize("ending", ["finish", "ctrl_c", "terminate_both"])
def test_a_clean_end_leaves_the_plate_to_itself(start, ending):
    run = driving(start, "finish" if ending == "finish" else "none")
    if ending == "ctrl_c":
        run.process.send_signal(signal.SIGINT)
    if ending == "terminate_both":  # a shutdown: the guardian ends with its parent, not before
        for number in (
            signal.SIGTERM,
            signal.SIGHUP,
            signal.SIGINT,
            signal.SIGQUIT,
            signal.SIGTSTP,
        ):
            signal.pidfd_send_signal(run.guardian, number)
        time.sleep(0.2)
        assert run.process.poll() is None and not run.guardian_gone()
        run.process.terminate()
    assert run.process.wait(10) == (143 if ending == "terminate_both" else 0)
    assert run.guardian_gone(5)
    assert run.wheels() == STOPPED and run.recovered() == []


def test_a_ctrl_c_whose_stops_fail_is_put_right(start):
    run = driving(start, "failed-stop")
    assert run.process.wait(10) == 1
    run.until_recovered()


@pytest.mark.parametrize("name", ["SIGKILL", "SIGSTOP"], ids=["killed", "suspended"])
def test_losing_the_guardian_stops_the_program(start, name):
    number = signal.Signals[name]  # by name: Windows has neither, yet this module collects there
    run = driving(start)
    signal.pidfd_send_signal(run.guardian, number)
    assert run.process.wait(10) == 1
    assert run.wheels() == STOPPED and run.recovered() == []
    if number == signal.SIGSTOP:  # it holds the pipe read below
        signal.pidfd_send_signal(run.guardian, signal.SIGKILL)
    assert "motor guardian" in run.process.stderr.read()


def test_a_program_that_dies_before_its_guardian_is_ready_drives_nothing(start, tmp_path):
    """The guardian finds its parent gone and leaves the plate alone: someone else may have it by then."""
    (tmp_path / "slow").touch()
    run = start()
    child = tmp_path / "guardian"
    run.until(child.is_symlink, "no guardian was started")
    run.guardian = os.pidfd_open(int(child.readlink().name))
    run.process.kill()
    assert run.guardian_gone(10)
    assert history(tmp_path) == []


def test_a_guardian_that_refuses_means_no_plate_and_its_reason(start, tmp_path):
    (tmp_path / "refuse").touch()
    run = start()
    assert run.process.wait(10) == 1
    assert "this is another board" in run.process.stderr.read()
    assert history(tmp_path) == []


def test_a_plate_that_stays_held_is_spoken_of_while_the_guardian_goes_on(start, tmp_path):
    run = driving(start)
    (tmp_path / "busy").touch()
    run.process.kill()
    warning = run.process.stderr.readline()
    assert "CUT THE MOTOR SUPPLY" in warning and "held by someone else" in warning
    assert all(run.wheels().values()), "nobody could stop them yet"
    (tmp_path / "busy").unlink()
    run.until_recovered()


@pytest.mark.parametrize("held", [False, True], ids=["at_once", "after_a_warning"])
def test_a_terminal_that_takes_no_output_does_not_delay_the_stops(start, tmp_path, held):
    """Ctrl-S: the guardian's messages block, but not its recovery."""
    read_end, write_end = os.pipe()
    try:
        os.set_blocking(write_end, False)
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(write_end, b"x")
        os.set_blocking(write_end, True)
        run = driving(start, stderr=write_end)
        if held:
            (tmp_path / "busy").touch()
        run.process.kill()
        if held:
            time.sleep(1.5)  # the warning, after 1 s, is stuck by now
            (tmp_path / "busy").unlink()
        run.until_recovered()
        assert not run.guardian_gone(0.3), "it is still waiting to speak"
    finally:
        os.close(read_end)
        os.close(write_end)
    assert run.guardian_gone(5)


@pytest.fixture
def children(monkeypatch):
    """The processes ``started`` starts."""
    spawn, made = motor_guardian.spawn, []

    def recorded(command):
        made.append(spawn(command))
        return made[-1]

    monkeypatch.setattr(motor_guardian, "spawn", recorded)
    yield made
    for process in made:
        process.kill()
        process.wait(10)


def test_a_guardian_not_ready_in_time_is_refused_and_killed(monkeypatch, children):
    monkeypatch.setattr(motor_guardian, "READY_S", 0.2)
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    with (
        pytest.raises(MotorError, match="not ready"),
        motor_guardian.started(0, command=sleeper),
    ):
        pytest.fail("it drove")
    assert children[0].poll() == -signal.SIGKILL


def test_the_program_waits_for_its_guardians_end(children):
    """So that its message comes before the shell's prompt, and the plate is free again."""
    slow = "import sys, time; print('ready', flush=True); sys.stdin.read(); time.sleep(0.3)"
    with motor_guardian.started(0, command=[sys.executable, "-c", slow]):
        pass
    assert children[0].returncode == 0


def test_a_guardian_that_reads_nothing_never_blocks_the_program():
    """A pipe takes 64 KB; a write that waited for room would hold the drive's lock."""
    stuck = "import time; print('ready', flush=True); time.sleep(60)"
    with motor_guardian.started(0, command=[sys.executable, "-c", stuck]) as guardian:
        assert os.getsid(guardian.pid) == guardian.pid, "out of the terminal's reach"

        def overfill():
            for _ in range(400):
                guardian.failed(RuntimeError("x" * 300))

        writer = threading.Thread(target=overfill, daemon=True)
        writer.start()
        writer.join(5)
        blocked = writer.is_alive()
        os.kill(guardian.pid, signal.SIGKILL)  # our own child, not waited for yet
    assert not blocked

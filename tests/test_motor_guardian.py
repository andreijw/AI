"""rl_hardware.motor_guardian in this process: the pipe's two ends on fakes, the recovery on the plate
simulated at its pins. Its processes are in tests/test_motor_guardian_processes.py; nothing here reaches
the real plate (tests/conftest.py refuses)."""

import contextlib
import os
import signal
import subprocess
import sys
import threading

import pytest

from rl_hardware import motor_guardian
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard
from rl_hardware.gpio import LineBusyError
from rl_hardware.motor_guardian import Guardian, Verdict, guarded, recover, watch
from rl_hardware.motorplate import MotorPlate
from rl_hardware.motorplate_sim import SimulatedPlate
from rl_hardware.motors import MotorBoard, MotorError

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="the guardian is Linux only")

MS = 1_000_000
QUIET = None  # a poll that saw nothing for 50 ms
EOF = b""


# --- The child's table ----------------------------------------------------------------------------


def watching(*polls):
    """``watch`` on these polls, then the last for ever; its verdict, how many it used and the note."""
    used = []

    def read(timeout_ms):
        assert timeout_ms == 50
        used.append(polls[min(len(used), len(polls) - 1)])
        assert len(used) < 200, "it never decided"
        return used[-1]

    seen = watch(read)
    return seen.verdict, len(used), seen.note


@pytest.mark.parametrize(
    ("polls", "verdict"),
    [
        ((b"A", b"..", b"C"), Verdict.CLOSED),
        ((b"A..C",), Verdict.CLOSED),
        ((b"A", b"C", EOF), Verdict.CLOSED),
        ((EOF,), Verdict.NEVER_OPENED),
        ((QUIET, QUIET, EOF), Verdict.NEVER_OPENED),
        ((b"A", EOF), Verdict.PARENT_GONE),
        ((b"A", b"..", EOF), Verdict.PARENT_GONE),
        ((b"A", b".", QUIET), Verdict.SILENT),
        ((b"A", b"D", QUIET), Verdict.SILENT),  # the first write hangs
        ((b"AD.R", EOF), Verdict.PARENT_GONE),  # resting is not closed
    ],
)
def test_what_the_guardian_makes_of_the_pipe(polls, verdict):
    assert watching(*polls)[0] is verdict


def test_it_takes_half_a_second_without_a_beat_and_any_beat_starts_it_again():
    assert watching(b"A.", QUIET)[:2] == (Verdict.SILENT, 1 + 10)
    nearly = [QUIET] * 9
    assert watching(b"A.", *nearly, b".", *nearly, b".", QUIET)[:2] == (Verdict.SILENT, 21 + 10)


def test_silence_counts_only_while_a_channel_is_driven():
    """The plate is open and its motors stopped while the drive is still being built, and after it closed."""
    assert watching(b"A", *[QUIET] * 40, b"D.", b"C")[0] is Verdict.CLOSED
    assert watching(b"AD.R", *[QUIET] * 40, b"C")[0] is Verdict.CLOSED
    assert watching(b"AD.R", *[QUIET] * 40, b"D", QUIET)[:2] == (Verdict.SILENT, 42 + 10)


def test_a_note_is_kept_whole_across_reads_and_is_no_beat():
    """A letter in the text is not a code, and a program whose writes all fail is not alive."""
    verdict, _, note = watching(b"A.EA CLOSED ", b"pipe.\n", EOF)
    assert (verdict, note) == (Verdict.PARENT_GONE, "A CLOSED pipe.")
    failing = [b"Efailed.\n", QUIET] * 10
    assert watching(b"A.", *failing, QUIET)[:2] == (Verdict.SILENT, 1 + 20)


# --- Recovery -------------------------------------------------------------------------------------


class Spinning:
    """A simulated plate whose wheels its last holder left at speed."""

    def __init__(self):
        self.clock = VirtualClock()
        self.sim = SimulatedPlate(self.clock)
        for motor in (3, 4):
            self.sim.device.run(motor=motor, clockwise=True, speed=512, increment=0)
        assert all(self.wheels())
        self.opened = []  # whether each open checked the address
        self.failing = []  # what the next opens fail with

    def open_plate(self, check_address):
        self.opened.append(check_address)
        if self.failing:
            raise self.failing.pop(0)
        self.sim.spi.closed = False  # a new open of the device
        return MotorPlate.on_chip(
            self.sim.chip,
            self.sim.spi,
            self.clock,
            self.sim.frame_offset,
            check_address=check_address,
        )

    def wheels(self):
        return self.sim.device.duty(3), self.sim.device.duty(4)

    def garble(self, replies):
        """The next ``replies`` bytes the plate answers arrive as noise."""
        answer = self.sim.spi.peer
        left = [replies]

        def garbled(tx):
            rx = answer(tx)
            if len(tx) == 1 and left[0]:
                left[0] -= 1
                return b"\x5a"
            return rx

        self.sim.spi.connect(garbled)

    def recover(self, parent_gone=lambda: True):
        self.warnings = []  # when, and of what
        return recover(
            self.open_plate,
            self.clock,
            parent_gone,
            lambda error: self.warnings.append((self.clock.now_ns(), str(error))),
        )


def commands(robot):
    return [frame.command for frame in robot.sim.device.frames]


RESET, STOP = 0x0F, 0x32


def test_recovery_resets_the_plate_stops_every_motor_and_gives_it_back():
    robot = Spinning()
    outcome = robot.recover()
    assert (outcome.stopped, outcome.answered, outcome.error) == (True, True, None)
    assert robot.wheels() == (0.0, 0.0)
    assert commands(robot)[-5:] == [RESET, STOP, STOP, STOP, STOP]
    assert robot.sim.spi.closed and not robot.sim.chip.held


def test_recovery_waits_for_a_plate_the_dying_process_still_holds():
    robot = Spinning()
    robot.failing = [LineBusyError("held")] * 20
    assert robot.recover().stopped
    assert robot.opened == [True] * 21, "busy is not garbled: the address is still checked"
    assert robot.wheels() == (0.0, 0.0)
    assert robot.clock.now_ns() < 1_300 * MS, "20 tries 50 ms apart, then one reset"


def test_a_recovery_that_keeps_failing_warns_once_after_a_second_and_goes_on():
    """Even when the parent never dies: it may be stuck in a transfer no signal ends."""
    robot = Spinning()
    robot.failing = [LineBusyError("held")] * 200
    start = robot.clock.now_ns()
    assert robot.recover(parent_gone=lambda: False).stopped
    ((at, error),) = robot.warnings
    assert 1_000 * MS <= at - start <= 1_100 * MS and "held" in error


def test_a_recovery_that_soon_works_warns_of_nothing():
    robot = Spinning()
    robot.failing = [LineBusyError("held")] * 10
    assert robot.recover().stopped and robot.warnings == []


def test_a_reply_garbled_by_a_transfer_cut_short_is_asked_again():
    robot = Spinning()
    robot.garble(replies=2)
    outcome = robot.recover()
    assert outcome.stopped and outcome.answered
    assert robot.opened == [True, True, True]
    assert robot.wheels() == (0.0, 0.0)


def test_a_plate_whose_replies_stay_garbled_is_stopped_without_its_answer():
    """The wheels turn at an address the dead process was driving: the STOPs matter, the reply does not."""
    robot = Spinning()
    robot.garble(replies=10**6)
    outcome = robot.recover()
    assert outcome.stopped and not outcome.answered
    assert robot.opened == [True, True, True, False]
    assert robot.wheels() == (0.0, 0.0)


def test_recovery_gives_up_30_s_after_the_parent_died_not_before():
    """A parent stuck in a transfer holds the plate until it ends, however long that takes."""
    robot = Spinning()
    died_ns = 40_000 * MS
    robot.failing = [LineBusyError("held")] * 10**5
    outcome = robot.recover(parent_gone=lambda: robot.clock.now_ns() >= died_ns)
    assert not outcome.stopped and "held" in str(outcome.error)
    assert died_ns + 30_000 * MS <= robot.clock.now_ns() <= died_ns + 30_200 * MS


# --- The child, its processes replaced --------------------------------------------------------------


class Child:
    """The child's world: a pipe already written to, a parent that is never signalled for real."""

    def __init__(self, monkeypatch, *polls, parent=4242):
        self.robot = Spinning()
        self.polls, self.killed, self.order = list(polls), [], []
        self.asked = []  # the pidfd must be held before the parent is known to be the parent
        monkeypatch.setattr(os, "getppid", lambda: self.asked.append("getppid") or parent)
        self.parent = motor_guardian.Parent(
            pid=4242, gone=lambda: True, kill=lambda: self.order.append("kill")
        )

    def read(self, timeout_ms):
        return self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]

    def run(self):
        def open_plate(address, check_address):
            self.order.append("recover")
            assert address == 3
            return self.robot.open_plate(check_address)

        return motor_guardian.main(
            ["--address", "3", "--parent", "4242"],
            open_plate=open_plate,
            prepare=lambda: self.order.append("prepare"),
            open_parent=lambda pid: self.asked.append("pidfd") or self.parent,
            read=self.read,
            say=lambda line: self.order.append(line),
            warn=lambda line: self.order.append(f"warning: {line}"),
            ready=lambda line: self.order.append(line),
            clock=self.robot.clock,
            ignore_signals=lambda: self.order.append("ignore signals"),
        )


def test_the_child_is_ready_only_once_it_could_recover(monkeypatch):
    child = Child(monkeypatch, b"A.C")
    assert child.run() == 0
    assert child.order == ["ignore signals", "prepare", "ready"], "and it touched no plate"
    assert child.asked == ["pidfd", "getppid"], "a number asked about first may be reused by then"
    assert all(child.robot.wheels())


def test_a_frozen_parent_is_killed_first_and_spoken_of_last(monkeypatch):
    child = Child(monkeypatch, b"A.Ethe write failed\n", QUIET)
    assert child.run() == 0
    assert child.order[3:5] == ["kill", "recover"]
    (line,) = child.order[5:]
    assert "4242" in line and "0.5 s" in line and "the write failed" in line
    assert child.robot.wheels() == (0.0, 0.0)


def test_a_parent_that_cannot_be_killed_is_recovered_from_all_the_same(monkeypatch):
    child = Child(monkeypatch, b"A.", QUIET)

    def refuse(*args):
        raise PermissionError("not allowed")

    monkeypatch.setattr(signal, "pidfd_send_signal", refuse)
    handle = os.open("/dev/null", os.O_RDONLY)
    monkeypatch.setattr(os, "pidfd_open", lambda pid: handle)
    child.parent = motor_guardian.open_parent(4242)
    try:
        assert child.run() == 0
    finally:
        os.close(handle)
    assert child.robot.wheels() == (0.0, 0.0)


def test_a_parent_is_killed_through_its_pidfd_and_never_by_number(monkeypatch):
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as process:
        parent = motor_guardian.open_parent(process.pid)
        monkeypatch.setattr(os, "kill", lambda *args: pytest.fail("the number may be another's"))
        assert not parent.gone()
        parent.kill()
        assert process.wait(10) == -signal.SIGKILL
    assert parent.gone()
    parent.kill()  # reaped: nobody is signalled


def test_a_recovery_that_drags_on_says_to_cut_the_supply_while_it_tries(monkeypatch):
    child = Child(monkeypatch, b"A.", EOF)
    child.robot.failing = [LineBusyError("FRAME is held")] * 60
    assert child.run() == 0
    (warning,) = [line for line in child.order if line.startswith("warning")]
    assert "CUT THE MOTOR SUPPLY" in warning and "FRAME is held" in warning and "4242" in warning
    assert child.order.index(warning) < len(child.order) - 2, "before the last try"
    assert "Stopped the motors" in child.order[-1]


def test_a_warning_that_finds_no_thread_does_not_end_the_recovery(monkeypatch):
    def no_thread(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", no_thread)
    motor_guardian.say_aside("cut the supply")


def test_a_dead_parent_is_not_killed_again(monkeypatch):
    child = Child(monkeypatch, b"A.", EOF)
    assert child.run() == 0
    assert "kill" not in child.order and child.robot.wheels() == (0.0, 0.0)


def test_a_recovery_that_fails_says_to_cut_the_supply(monkeypatch):
    child = Child(monkeypatch, b"A.", EOF)
    child.robot.failing = [LineBusyError("FRAME is held")] * 10**5
    assert child.run() == 1
    line = child.order[-1]
    assert "CUT THE MOTOR SUPPLY" in line and "FRAME is held" in line
    assert "motorplate_cli stop --address 3" in line


def test_a_plate_stopped_without_its_answer_says_so(monkeypatch):
    child = Child(monkeypatch, b"A.", EOF)
    child.robot.garble(replies=10**6)
    assert child.run() == 0
    assert "did not answer" in child.order[-1] and "supply" in child.order[-1]


def test_a_child_whose_parent_is_already_gone_never_says_ready(monkeypatch):
    child = Child(monkeypatch, b"A.", EOF, parent=1)
    assert child.run() == 0
    assert "ready" not in child.order and "recover" not in child.order


def test_a_child_that_cannot_recover_says_why_instead_of_ready(monkeypatch):
    child = Child(monkeypatch, EOF)

    def prepare():
        raise RuntimeError("no gpiod\nhere")

    code = motor_guardian.main(
        ["--address", "0", "--parent", "4242"],
        open_plate=pytest.fail,
        prepare=prepare,
        open_parent=lambda pid: child.parent,
        read=child.read,
        ready=child.order.append,
        ignore_signals=lambda: None,
    )
    assert code == 2 and child.order == ["refused: no gpiod here"]


def test_the_childs_command_is_this_python_this_module_and_this_process():
    assert motor_guardian.child_command(5) == [
        sys.executable,
        "-m",
        "rl_hardware.motor_guardian",
        "--address",
        "5",
        "--parent",
        str(os.getpid()),
    ]


# --- The parent's half ------------------------------------------------------------------------------


class Pipe:
    """A guardian on a real pipe whose other end is this test's."""

    def __init__(self):
        self.clock = VirtualClock()
        self.read_end, write_end = os.pipe()
        os.set_blocking(write_end, False)
        self.stream = os.fdopen(write_end, "wb", buffering=0)
        self.guardian = Guardian(self.stream, self.clock)

    def got(self):
        os.set_blocking(self.read_end, False)
        try:
            return os.read(self.read_end, 1 << 17)
        except BlockingIOError:
            return b""

    def hang_up(self):
        if self.read_end is not None:
            os.close(self.read_end)
            self.read_end = None


@pytest.fixture
def pipe():
    made = Pipe()
    yield made
    made.hang_up()
    made.stream.close()


def test_the_first_write_is_announced_before_it_is_made(pipe):
    """It may hang with the duty already on the plate."""
    said = []

    class Channel:
        index = 2

        def set_duty(self, duty):
            said.append(pipe.got())

        def release(self):
            pass

    channel = motor_guardian.GuardedChannel(Channel(), pipe.guardian, lambda: None)
    channel.set_duty(0.5)
    channel.set_duty(0.5)
    assert said == [b"D", b"."] and pipe.got() == b"."


def test_the_guardian_rests_once_every_channel_is_released_and_not_before(pipe):
    with guarded(lambda: FakeMotorBoard(pipe.clock), pipe.guardian) as board:
        left, right = board.request_channel(2, "test"), board.request_channel(3, "test")
        left.set_duty(0.5)
        right.set_duty(0.5)
        left.release()
        assert pipe.got() == b"AD..", "one wheel may still turn"
        right.release()
        right.release()
        assert pipe.got() == b"R", "once"
        board.request_channel(2, "test").set_duty(0.0)
        assert pipe.got() == b"D."
        board.close()
        assert pipe.got() == b"R"


def test_a_release_that_failed_is_no_rest(pipe):
    class Channel:
        index = 2

        def set_duty(self, duty):
            pass

        def release(self):
            raise MotorError("the STOP failed")

    released = []
    channel = motor_guardian.GuardedChannel(Channel(), pipe.guardian, lambda: released.append(True))
    with pytest.raises(MotorError, match="the STOP failed"):
        channel.release()
    assert released == []


class Sticky(FakeMotorBoard):
    """Like the MOTORplate: the first release, or close, that cannot stop its motor raises, and the next
    one returns without having tried again."""

    def __init__(self, clock, *, release_fails=None, close_fails=None):
        super().__init__(clock)
        self.release_fails, self.close_fails = release_fails, close_fails

    def request_channel(self, index, consumer):
        channel = super().request_channel(index, consumer)
        release = channel.release

        def sticky():
            error, self.release_fails = self.release_fails, None
            if error is not None:
                raise error
            release()

        channel.release = sticky
        return channel

    def close(self):
        error, self.close_fails = self.close_fails, None
        if error is not None:
            raise error


@pytest.mark.parametrize("error", [MotorError("the STOP failed"), KeyboardInterrupt()])
def test_a_release_that_failed_is_no_rest_when_it_is_repeated_either(pipe, error):
    with guarded(lambda: Sticky(pipe.clock, release_fails=error), pipe.guardian) as board:
        channel = board.request_channel(2, "test")
        channel.set_duty(0.5)
        with pytest.raises(type(error)):
            channel.release()
        channel.release()
        assert pipe.got() == b"AD.", "the motor may still turn"
        board.close()
        assert pipe.got() == b"R", "the close stopped it"


def test_a_channel_released_again_does_not_speak_for_its_next_holder(pipe):
    with guarded(lambda: FakeMotorBoard(pipe.clock), pipe.guardian) as board:
        old = board.request_channel(2, "test")
        old.set_duty(0.5)
        old.release()
        board.request_channel(2, "test").set_duty(0.5)
        assert pipe.got() == b"AD.RD."
        old.release()
        assert pipe.got() == b"", "the channel is driven by another"


@pytest.mark.parametrize("swallowed", [True, False], ids=["swallowed", "raised"])
def test_a_board_whose_close_failed_inside_the_block_is_never_called_closed(pipe, swallowed):
    """The plate's own exit closes it a second time, which raises nothing."""
    failing = Sticky(pipe.clock, close_fails=MotorError("a STOP failed"))
    allowed = contextlib.nullcontext() if swallowed else pytest.raises(MotorError, match="a STOP")
    with allowed, guarded(lambda: failing, pipe.guardian) as board:
        board.request_channel(2, "test").set_duty(0.5)
        if swallowed:
            with pytest.raises(MotorError, match="a STOP failed"):
                board.close()
        board.close()
    assert pipe.got() == b"AD.", (
        "neither resting nor closed: the guardian recovers at the pipe's end"
    )


class InterruptedPipe:
    """A pipe whose next write, once :attr:`cut` is set, is hit by a Ctrl-C before or after it."""

    def __init__(self, stream):
        self.stream = stream
        self.fileno = stream.fileno
        self.cut = None

    def write(self, data):
        cut, self.cut = self.cut, None
        if cut == "before":
            raise KeyboardInterrupt
        sent = self.stream.write(data)
        if cut == "after":
            raise KeyboardInterrupt
        return sent


@pytest.mark.parametrize("cut", ["before", "after"])
@pytest.mark.parametrize(("then", "sent"), [(Guardian.driving, b"D"), (Guardian.resting, b"R")])
@pytest.mark.parametrize("interrupted", [Guardian.driving, Guardian.resting])
def test_after_a_message_cut_short_the_next_one_is_always_sent(pipe, interrupted, then, sent, cut):
    """Whether the guardian got it is unknown: it must neither miss a drive nor kill one that rests."""
    stream = InterruptedPipe(pipe.stream)
    guardian = Guardian(stream, pipe.clock)
    if interrupted is Guardian.resting:
        guardian.driving()
    stream.cut = cut
    with pytest.raises(KeyboardInterrupt):
        interrupted(guardian)
    pipe.got()
    then(guardian)
    assert pipe.got() == sent


def test_every_successful_write_sends_one_beat_and_a_clean_close_says_closed(pipe):
    board = FakeMotorBoard(pipe.clock)
    with guarded(lambda: board, pipe.guardian) as guarded_board:
        assert pipe.got() == b"A", "armed once the plate is open, before anything is driven"
        channel = guarded_board.request_channel(2, "test")
        assert channel.index == 2 and isinstance(guarded_board, MotorBoard)
        channel.set_duty(0.5)
        channel.set_duty(0.25)
        assert board.duty(2) == 0.25
        assert pipe.got() == b"D.."
        channel.release()
        assert board.duty(2) == 0.0
    assert pipe.got() == b"RC"
    with pytest.raises(MotorError):
        board.request_channel(1, "test")


def test_a_write_that_fails_sends_its_error_and_no_beat(pipe):
    board = FakeMotorBoard(pipe.clock)
    with guarded(lambda: board, pipe.guardian) as guarded_board:
        channel = guarded_board.request_channel(2, "test")
        pipe.got()
        with pytest.raises(ValueError, match="duty"):
            channel.set_duty(7.0)
        note = pipe.got().removeprefix(b"D")
        assert note.startswith(b"E") and note.endswith(b"\n") and b"duty" in note
        assert note.count(b"\n") == 1


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(143), RuntimeError("x")])
def test_an_exit_whose_close_works_is_clean_whatever_ended_it(pipe, error):
    with pytest.raises(type(error)), guarded(lambda: FakeMotorBoard(pipe.clock), pipe.guardian):
        raise error
    assert pipe.got() == b"AC"


@pytest.mark.parametrize("ended_by", [None, KeyboardInterrupt()], ids=["normally", "ctrl_c"])
def test_a_close_that_failed_is_never_called_closed(pipe, ended_by):
    @contextlib.contextmanager
    def stubborn():
        try:
            yield FakeMotorBoard(pipe.clock)
        finally:
            raise MotorError("a STOP failed")

    with pytest.raises(MotorError, match="a STOP failed"), guarded(stubborn, pipe.guardian):
        if ended_by is not None:
            raise ended_by
    assert pipe.got() == b"A"


def test_a_plate_that_does_not_open_is_never_armed(pipe):
    def busy():
        raise LineBusyError("held")

    with pytest.raises(LineBusyError), guarded(busy, pipe.guardian):
        pytest.fail("it opened")
    assert pipe.got() == b""


def test_a_guardian_that_died_stops_the_drive_at_the_next_write(pipe):
    board = FakeMotorBoard(pipe.clock)
    with guarded(lambda: board, pipe.guardian) as guarded_board:
        channel = guarded_board.request_channel(2, "test")
        pipe.hang_up()
        with pytest.raises(MotorError, match="guardian"):
            channel.set_duty(0.5)
        with pytest.raises(MotorError, match="guardian"):
            channel.set_duty(0.0)
        assert board.duty(2) == 0.0, "the write of 0 arrived all the same"


def test_a_pipe_nobody_empties_raises_instead_of_blocking_the_drive(pipe):
    with contextlib.suppress(BlockingIOError):
        while pipe.stream.write(b"." * 4096):
            pass
    while pipe.stream.write(b"."):
        pass
    with pytest.raises(MotorError, match="guardian"):
        pipe.guardian.beat()


def test_a_guardian_that_reads_nothing_for_a_second_is_lost(pipe):
    def beat_for(ms):
        for _ in range(ms // 20):
            pipe.guardian.beat()
            pipe.clock.sleep_ns(20 * MS)

    beat_for(980)
    assert pipe.got(), "it was only slow"
    beat_for(980)
    with pytest.raises(MotorError, match="guardian"):
        beat_for(100)


def test_a_plate_slow_to_open_is_not_the_guardians_fault(pipe):
    pipe.clock.sleep_ns(5_000 * MS)
    pipe.guardian.armed()
    pipe.guardian.beat()  # both still unread


def test_a_long_pause_between_beats_is_not_the_guardians_fault(pipe):
    pipe.guardian.beat()
    pipe.got()
    pipe.clock.sleep_ns(5_000 * MS)
    pipe.guardian.beat()
    pipe.guardian.beat()


@pytest.mark.parametrize("rested", [False, True], ids=["armed", "rested"])
def test_a_long_pause_before_driving_is_not_the_guardians_fault(pipe, rested):
    """The first write sends two bytes, and the guardian may have read neither by the second."""
    pipe.guardian.armed()
    if rested:
        pipe.guardian.driving()
        pipe.guardian.beat()
        pipe.guardian.resting()
    pipe.got()
    pipe.clock.sleep_ns(5_000 * MS)
    pipe.guardian.driving()
    pipe.guardian.beat()
    pipe.clock.sleep_ns(1_000 * MS)
    with pytest.raises(MotorError, match="stopped reading"):
        pipe.guardian.beat()


def test_short_drives_one_after_another_still_notice_a_guardian_that_reads_nothing(pipe):
    """Each starts with a message of its own, which must not count as news of the guardian."""

    def drives(count):
        for _ in range(count):
            pipe.guardian.driving()
            pipe.guardian.beat()
            pipe.guardian.resting()
            pipe.clock.sleep_ns(300 * MS)

    pipe.guardian.armed()
    drives(3)
    with pytest.raises(MotorError, match="stopped reading"):
        drives(2)


# --- What the module loads --------------------------------------------------------------------------


def test_the_child_loads_no_numpy_and_the_parents_import_no_plate():
    """The child must be ready fast; the plate's modules wait until one is guarded."""
    code = (
        "import sys; import rl_hardware.motor_guardian; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "('numpy', 'rl_navigation', 'gpiod') or m.startswith('rl_hardware.motorplate') "
        "or m.startswith('rl_hardware.orin')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=True
    )
    assert result.stdout.strip() == "[]"

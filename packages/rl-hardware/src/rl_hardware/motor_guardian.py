"""A second process that stops the MOTORplate's motors when the program driving them dies or freezes.

The plate has no failsafe (:mod:`rl_hardware.motorplate`): it keeps its last speed until a STOP or a
RESET. A program stops its motors on every exit it can catch; it cannot catch SIGKILL, the out-of-memory
killer, SIGSTOP or a crash in native code. ``python -m rl_hardware.voice listen --drive`` therefore
starts this module as a child first, and drives only while it is there::

    with (
        exit_on_signals(MOTOR_SIGNALS),
        started(address) as guardian,
        guarded(lambda: open_motorplate(clock, address=address), guardian) as board,
        DifferentialDrive.on_board(board, 2, 3, clock, params) as drive,
    ):
        drive.start()

**The parent's half.** :func:`started` starts the child and waits until it is ready. :func:`guarded`
opens the plate and tells the child over a pipe: ``A`` (armed) once it is open, ``D`` (driving) before the
first write to a channel, a beat after each duty that was written (the drive writes at every tick, moving
or not), ``E`` and a line of text when a write failed, ``R`` (resting) once every channel is released, and
``C`` (closed) only once the plate's own close has worked. A drive whose guardian is gone gets a
:class:`~rl_hardware.motors.MotorError` from its next write, and one whose guardian has read nothing for
:data:`UNREAD_NS` from the first write after that: no guardian, no driving.

A program that holds a channel it has written to must go on writing, 0 included, well within
:data:`SILENCE_MS`: a drive's control thread does; a program that writes by itself releases the channel first.

**The child's half** (:func:`main`) is in its own session and ignores the signals that end its parent:
it ends when its parent does. It opens nothing while all is well, and acts on what it reads
(:func:`watch`):

=========================================  ==========================================================
``C``                                      the motors were stopped: end, touch nothing
the pipe's end, no ``A`` before it         the plate was never opened: end, touch nothing
the pipe's end after ``A``                 the program died, or its close failed: recover
:data:`SILENCE_MS` without a beat,         it is frozen, suspended, stuck in a motor write or dumping
between ``D`` and ``R``                    core: SIGKILL it, which frees the plate, then recover
=========================================  ==========================================================

Silence is counted in polls of :data:`POLL_MS`, a late one as one, so a stall of the whole machine is
not taken for a frozen parent. To recover (:func:`recover`) is to open the plate, whose RESET stops every
motor, and close it, which sends four STOPs; again while the dying process still holds the FRAME line or
the plate's reply is garbled. What it did is printed after that, as a terminal may be blocked; only a
recovery that has failed for :data:`WARN_NS` says so while it goes on, from a thread of its own.

**Not covered:** both processes killed at once, a kernel hang or an SPI transfer stuck in it, the system's
suspend, a fault of the board or its wiring. Keep the motor supply's switch in reach.

Linux only (pidfds). The standard library, and the plate's modules only when they are needed.
"""

import argparse
import contextlib
import enum
import functools
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import IO, NamedTuple, Self

from rl_hardware.gpio import Clock
from rl_hardware.motors import MotorBoard, MotorChannel, MotorError

MODULE = "rl_hardware.motor_guardian"
CONSUMER = "rl-hardware-motor-guardian"

#: How long the child waits for news before it counts a poll as silent, and how much silence while
#: driving means the parent is frozen. The drive beats every 50 ms or sooner; 79 ms was the longest gap
#: between two control ticks measured on the Jetson under CPU load, before this module was written.
POLL_MS, SILENCE_MS = 50, 500
#: How long the parent's beats may lie unread before it counts its guardian as lost.
UNREAD_NS = 1_000_000_000
#: How long :func:`started` waits for the child to be ready, and for its end, in seconds.
READY_S, END_S = 5.0, 2.0
#: How long the child tries to stop the motors after its parent has died, and how often.
RECOVER_NS, RETRY_NS = 30_000_000_000, 50_000_000
#: How long it tries before it says that the motors may be running.
WARN_NS = 1_000_000_000
#: After this many garbled replies it stops the motors without waiting for the plate's answer.
GARBLED_MAX = 3

ARMED, DRIVING, BEAT, RESTING, CLOSED = b"A", b"D", b".", b"R", b"C"
NOTE, NOTE_END = b"E", b"\n"
_NOTE_MAX = 300
_READY = "ready"


# --- The parent's half ------------------------------------------------------------------------------


def _one_line(text: str) -> str:
    return " ".join(text.split())[:_NOTE_MAX]


class Guardian:
    """The parent's end of the pipe to its guardian.

    Args:
        pipe: The pipe's write end, unbuffered and non-blocking: a full pipe must not hang the drive.
        clock: What the age of unread beats is measured on.
        pid: The child's process number.
    """

    def __init__(self, pipe: IO[bytes], clock: Clock, pid: int = 0) -> None:
        self._pipe = pipe
        self._clock = clock
        self._read_up_to_ns = clock.now_ns()  # when the child had last read everything
        # DRIVING or RESTING, whichever the child was told last; None while a message is under way: one
        # cut short by an interrupt may or may not have gone out, so the next is sent whatever it is.
        self._told: bytes | None = RESTING
        self.pid = pid

    def _lost(self, why: str) -> MotorError:
        return MotorError(
            f"The motor guardian {why}: nothing would stop the motors if this program died, so it "
            "stops driving."
        )

    def _send(self, message: bytes) -> None:
        try:
            sent = self._pipe.write(message)
        except (OSError, ValueError) as error:  # ValueError: closed
            raise self._lost("is gone") from error
        if not sent:
            raise self._lost("has stopped reading")

    def _unread(self) -> int:
        """The bytes the child has not read yet."""
        import fcntl  # noqa: PLC0415 - Linux only; the module imports anywhere
        import termios  # noqa: PLC0415

        count = bytearray(4)
        fcntl.ioctl(self._pipe.fileno(), termios.FIONREAD, count)
        return int.from_bytes(count, sys.byteorder)

    def armed(self) -> None:
        """The plate is open: from now on only :meth:`closed` ends the guardian without a recovery.

        Raises:
            MotorError: The guardian is gone.
        """
        self._send(ARMED)
        self._read_up_to_ns = self._clock.now_ns()  # opening the plate took its time

    def driving(self) -> None:
        """A duty is about to be written: silence counts from here, even if that write never returns.

        Raises:
            MotorError: The guardian is gone.
        """
        if self._told != DRIVING:
            self._told = None
            self._send(DRIVING)
            # No more than this one: any pause since the last was this program's, not the guardian's.
            if self._unread() <= len(DRIVING):
                self._read_up_to_ns = self._clock.now_ns()
            self._told = DRIVING

    def resting(self) -> None:
        """Every channel is released: this program may now do without writing."""
        if self._told != RESTING:
            self._told = None
            with contextlib.suppress(MotorError):  # gone already: nothing is driven
                self._send(RESTING)
                self._told = RESTING

    def beat(self) -> None:
        """A duty was written.

        Raises:
            MotorError: The guardian is gone, or has read nothing for :data:`UNREAD_NS`.
        """
        self._send(BEAT)  # before the count: a pipe nobody holds has no count to ask for
        now = self._clock.now_ns()
        if self._unread() <= len(BEAT):  # no more than this one
            self._read_up_to_ns = now
        elif now - self._read_up_to_ns >= UNREAD_NS:
            raise self._lost("has stopped reading")

    def failed(self, error: Exception) -> None:
        """A write failed: the text the guardian gives as the cause, should this program not get to."""
        text = _one_line(f"{type(error).__name__}: {error}").encode("ascii", "replace")
        with contextlib.suppress(MotorError):
            self._send(NOTE + text + NOTE_END)

    def closed(self) -> None:
        """The plate was closed and its motors stopped: the guardian has nothing to do."""
        with contextlib.suppress(MotorError):  # gone already: nothing left to guard
            self._send(CLOSED)


class GuardedChannel:
    """A motor channel whose every successful write is a beat; implements
    :class:`~rl_hardware.motors.MotorChannel`. ``released`` is called once its release has worked, and
    never after one that raised: a board's channel counts as released then, its motor perhaps still
    turning, and a second release returns without another try."""

    def __init__(
        self, channel: MotorChannel, guardian: Guardian, released: Callable[[], None]
    ) -> None:
        self._channel = channel
        self._guardian = guardian
        self._released = released
        self._release_failed = False

    @property
    def index(self) -> int:
        return self._channel.index

    def set_duty(self, duty: float) -> None:
        """Write ``duty``, then beat.

        Raises:
            MotorError: The guardian is lost: before the first write nothing is written, later the duty
                was written all the same.
            Exception: What the board's channel raises; the guardian is told.
        """
        self._guardian.driving()
        try:
            self._channel.set_duty(duty)
        except Exception as error:
            self._guardian.failed(error)
            raise
        self._guardian.beat()

    def release(self) -> None:
        try:
            self._channel.release()
        except BaseException:
            self._release_failed = True
            raise
        if not self._release_failed:
            self._released()


class GuardedBoard:
    """A motor board whose channels beat; implements :class:`~rl_hardware.motors.MotorBoard`.

    Attributes:
        close_failed: A :meth:`close` raised, so a motor may still turn. It stays so: a second close of
            the plate returns without another try.
    """

    def __init__(self, board: MotorBoard, guardian: Guardian) -> None:
        self._board = board
        self._guardian = guardian
        self._held: set[object] = set()  # one token per request: an index can have a next holder
        self.close_failed = False

    def request_channel(self, index: int, consumer: str) -> GuardedChannel:
        channel = self._board.request_channel(index, consumer)
        token = object()
        self._held.add(token)
        return GuardedChannel(channel, self._guardian, functools.partial(self._release, token))

    def _release(self, token: object) -> None:
        self._held.discard(token)
        if not self._held:
            self._guardian.resting()

    def close(self) -> None:
        try:
            self._board.close()
        except BaseException:
            self.close_failed = True
            raise
        if not self.close_failed:
            self._held.clear()
            self._guardian.resting()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


@contextmanager
def guarded(
    open_board: Callable[[], AbstractContextManager[MotorBoard]], guardian: Guardian
) -> Iterator[GuardedBoard]:
    """The board of ``open_board``, opened for the block, with ``guardian`` told of its opening, of
    every write and, only if no close of it raised (its own ``with``'s, or one inside the block), of its
    closing.

    Raises:
        MotorError: The guardian is gone.
        Exception: What opening or closing the board raises.
    """
    ended_by: BaseException | None = None
    try:
        with open_board() as board:
            guardian.armed()
            guarded_board = GuardedBoard(board, guardian)
            try:
                yield guarded_board
            except BaseException as error:
                ended_by = error
                raise
    except BaseException as error:
        if error is ended_by and not guarded_board.close_failed:
            guardian.closed()
        raise
    if not guarded_board.close_failed:
        guardian.closed()


def child_command(address: int) -> list[str]:
    """The guardian of the plate at ``address``, for this process."""
    return [sys.executable, "-m", MODULE, "--address", str(address), "--parent", str(os.getpid())]


def spawn(command: Sequence[str]) -> subprocess.Popen[bytes]:
    """Start the child: pipes to it and from it, this process's stderr, and a session of its own, so
    that the terminal's Ctrl-C, Ctrl-Z and hang-up do not reach it."""
    # An argument list that starts with this interpreter, never a shell.
    return subprocess.Popen(  # nosec B603
        list(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
        start_new_session=True,
    )


def _readable(stream: IO[bytes] | int, seconds: float) -> bool:
    """Whether ``stream`` has something to read, or has ended, within ``seconds``."""
    import select  # noqa: PLC0415 - its pipes are Unix's; the module imports anywhere

    return bool(select.select([stream], [], [], seconds)[0])


def _wait_ready(output: IO[bytes]) -> None:
    """Wait for the child's one line.

    Raises:
        MotorError: It refused, ended or took too long.
    """
    deadline = time.monotonic() + READY_S
    line = b""
    while not line.endswith(b"\n"):
        left = deadline - time.monotonic()
        if left <= 0 or not _readable(output, left):
            raise MotorError(f"The motor guardian was not ready within {READY_S:g} s: not driving.")
        got = os.read(output.fileno(), 4096)
        if not got:
            raise MotorError("The motor guardian ended before it was ready: not driving.")
        line += got
    text = line.decode("utf-8", "replace").strip()
    if text != _READY:
        raise MotorError(f"The motor guardian cannot guard the motors ({text}): not driving.")


@contextmanager
def started(
    address: int, *, clock: Clock | None = None, command: Sequence[str] | None = None
) -> Iterator[Guardian]:
    """A guardian for the plate at ``address``, ready before the block starts. Open the plate inside it,
    with :func:`guarded`.

    Args:
        address: The plate's jumpered address.
        clock: For the age of unread beats (default: the monotonic clock).
        command: The child's command instead of :func:`child_command`'s; ``--address`` and ``--parent``
            are added to it.

    Raises:
        MotorError: The guardian cannot guard the plate, or is not ready within :data:`READY_S`.
    """
    from rl_hardware.linux_gpio import MonotonicClock  # noqa: PLC0415

    argv = child_command(address)
    if command is not None:
        argv = [*command, *argv[argv.index(MODULE) + 1 :]]
    process = spawn(argv)
    pipe, output = process.stdin, process.stdout
    assert pipe is not None and output is not None  # nosec B101 - both are PIPE
    try:
        try:
            with output:
                _wait_ready(output)
            os.set_blocking(pipe.fileno(), False)
        except BaseException:
            process.kill()  # it has not been armed: it guards nothing
            raise
        yield Guardian(pipe, clock or MonotonicClock(), process.pid)
    finally:
        pipe.close()
        # One still at work after this is recovering, or suspended: it goes on without this process.
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(END_S)


# --- The child's half -------------------------------------------------------------------------------


class Verdict(enum.Enum):
    """What :func:`watch` made of the pipe; see the module docstring."""

    CLOSED = "closed"
    NEVER_OPENED = "never opened"
    PARENT_GONE = "parent gone"
    SILENT = "silent"


class Seen(NamedTuple):
    """The verdict, and the last error of a motor write the parent told of."""

    verdict: Verdict
    note: str


#: Waits at most the given milliseconds for the pipe: what it held, ``b""`` at its end, None for nothing.
Read = Callable[[int], bytes | None]


def watch(read: Read) -> Seen:
    """Read the pipe until it says what to do."""
    armed = driving = False
    silent_ms = 0
    note = b""
    text: bytes | None = None  # a note under way
    while True:
        data = read(POLL_MS)
        if data is None:
            silent_ms += POLL_MS if driving else 0
            if silent_ms >= SILENCE_MS:
                return Seen(Verdict.SILENT, note.decode("ascii", "replace"))
            continue
        if not data:
            verdict = Verdict.PARENT_GONE if armed else Verdict.NEVER_OPENED
            return Seen(verdict, note.decode("ascii", "replace"))
        for byte in (data[i : i + 1] for i in range(len(data))):
            if text is not None:
                if byte == NOTE_END:
                    note, text = text, None
                else:
                    text += byte
            elif byte in (DRIVING, BEAT):
                driving, silent_ms = True, 0
            elif byte == RESTING:
                driving, silent_ms = False, 0
            elif byte == ARMED:
                armed = True
            elif byte == NOTE:
                text = b""
            elif byte == CLOSED:
                return Seen(Verdict.CLOSED, note.decode("ascii", "replace"))


class Recovery(NamedTuple):
    """How :func:`recover` ended: whether the RESET and the STOPs went out, whether the plate had
    answered at its address, and the last error if they did not go out."""

    stopped: bool
    answered: bool
    error: Exception | None


def recover(
    open_plate: Callable[[bool], AbstractContextManager[object]],
    clock: Clock,
    parent_gone: Callable[[], bool],
    warn: Callable[[Exception], None],
) -> Recovery:
    """Open the plate (RESET) and close it (four STOPs), again every :data:`RETRY_NS` until that worked
    or :data:`RECOVER_NS` after the parent died.

    Args:
        open_plate: Opens the plate for a ``with`` block; its argument is whether to refuse a wrong
            reply to the address check.
        clock: What the tries wait on.
        parent_gone: Whether the parent has died.
        warn: Called once, with the last error, if it has not worked after :data:`WARN_NS`.
    """
    started_ns = clock.now_ns()
    warned = False
    garbled = 0
    deadline: int | None = None
    while True:
        check_address = garbled < GARBLED_MAX
        try:
            with open_plate(check_address):
                pass
            return Recovery(True, check_address, None)
        except MotorError as problem:  # no or a wrong answer: a transfer was cut short, say
            garbled += 1
            error: Exception = problem
        except Exception as problem:  # noqa: BLE001 - whatever it is, the motors may be running
            error = problem
        if deadline is None and parent_gone():
            deadline = clock.now_ns() + RECOVER_NS
        if deadline is not None and clock.now_ns() >= deadline:
            return Recovery(False, False, error)
        if not warned and clock.now_ns() - started_ns >= WARN_NS:
            warned = True
            warn(error)
        clock.sleep_ns(RETRY_NS)


class Parent(NamedTuple):
    """The process guarded, held so that its number cannot come to mean another."""

    pid: int
    gone: Callable[[], bool]
    kill: Callable[[], None]


def open_parent(pid: int) -> Parent:
    """Process ``pid`` through a pidfd, which stays open for the life of this process."""
    handle = os.pidfd_open(pid)

    def gone() -> bool:
        return _readable(handle, 0)

    def kill() -> None:
        with contextlib.suppress(OSError):  # gone, or refused: the recovery is tried all the same
            signal.pidfd_send_signal(handle, signal.SIGKILL)

    return Parent(pid, gone, kill)


#: Opens the plate at an address for a ``with`` block; the second argument as :func:`recover`'s.
OpenPlate = Callable[[int, bool], AbstractContextManager[object]]


def open_header_plate(address: int, check_address: bool) -> AbstractContextManager[object]:
    """The MOTORplate on this Jetson's header."""
    from rl_hardware.linux_gpio import MonotonicClock  # noqa: PLC0415
    from rl_hardware.orin_nano_motorplate import open_motorplate  # noqa: PLC0415

    return open_motorplate(
        MonotonicClock(), address=address, consumer=CONSUMER, check_address=check_address
    )


def prepare_header() -> None:
    """Check that the plate could be opened and load all that takes: the board, gpiod and the GPIO
    chip. No line is requested and no SPI device opened, so nothing reaches the plate."""
    import fcntl  # noqa: F401, PLC0415 - the SPI device's, loaded while there is time

    from rl_hardware.linux_gpio import open_chip  # noqa: PLC0415
    from rl_hardware.orin_nano_motorplate import CHIP_LABEL, check_board  # noqa: PLC0415

    check_board()
    open_chip(CHIP_LABEL).close()


def ignore_parents_signals() -> None:
    """Ignore what ends or suspends a program that drives motors."""
    from rl_hardware.linux_gpio import MOTOR_SIGNALS  # noqa: PLC0415

    for number in MOTOR_SIGNALS:
        signal.signal(number, signal.SIG_IGN)


def read_stdin(timeout_ms: int) -> bytes | None:
    """:data:`Read` on the standard input."""
    if not _readable(0, timeout_ms / 1000):
        return None
    return os.read(0, 1 << 16)


def _say_ready(line: str) -> None:
    with contextlib.suppress(OSError):  # the parent is gone: its pipe's end says so too
        os.write(1, f"{line}\n".encode())


def _say(line: str) -> None:
    with contextlib.suppress(OSError):  # the terminal may be gone
        os.write(2, f"{line}\n".encode())


def say_aside(line: str) -> None:
    """:func:`_say` from a thread of its own, so that a blocked terminal holds up no recovery; nothing,
    if there is no thread to be had."""
    with contextlib.suppress(RuntimeError, MemoryError):
        threading.Thread(target=_say, args=(line,), daemon=True).start()


def _warning(parent: int, error: Exception) -> str:
    return (
        f"motor guardian: CUT THE MOTOR SUPPLY: process {parent}, which drove the motors, died or froze "
        f"and they could not be stopped yet ({_one_line(str(error))}). Still trying."
    )


def _report(address: int, parent: int, seen: Seen, outcome: Recovery) -> str:
    cause = (
        f"process {parent}, which drove the motors, gave no sign for {SILENCE_MS / 1000:g} s (frozen, "
        "suspended, stuck in a motor write or crashing) and was killed"
        if seen.verdict is Verdict.SILENT
        else f"process {parent}, which drove the motors, ended without stopping them"
    )
    if seen.note:
        cause += f"; its last motor error: {seen.note}"
    if not outcome.stopped:
        result = (
            f"CUT THE MOTOR SUPPLY: they could not be stopped ({_one_line(str(outcome.error))}). Then: "
            f"{sys.executable} -m rl_hardware.motorplate_cli stop --address {address}"
        )
    elif not outcome.answered:
        result = (
            "sent the plate a reset and stopped the motors, but it did not answer: if a wheel turns, "
            "cut the motor supply"
        )
    else:
        result = "stopped the motors"
    return f"motor guardian: {cause}. {result[0].upper()}{result[1:]}."


def main(
    argv: list[str] | None = None,
    *,
    open_plate: OpenPlate | None = None,
    prepare: Callable[[], None] | None = None,
    open_parent: Callable[[int], Parent] = open_parent,
    read: Read = read_stdin,
    ready: Callable[[str], None] = _say_ready,
    say: Callable[[str], None] = _say,
    warn: Callable[[str], None] = say_aside,
    clock: Clock | None = None,
    ignore_signals: Callable[[], None] = ignore_parents_signals,
) -> int:
    """The child: started by :func:`started`, not by hand. Returns the exit status: 0, 1 when the
    motors could not be stopped, 2 when it cannot guard them. The keyword arguments let a test give it
    a plate, a parent, a pipe and a clock."""
    from rl_hardware.linux_gpio import MonotonicClock  # noqa: PLC0415

    parser = argparse.ArgumentParser(
        prog=f"python -m {MODULE}",
        description="Stops the MOTORplate's motors when the program driving them dies or freezes. "
        "Started by that program (python -m rl_hardware.voice listen --drive), not by hand.",
    )
    parser.add_argument("--address", type=int, required=True)
    parser.add_argument("--parent", type=int, required=True)
    args = parser.parse_args(argv)
    open_plate = open_plate or open_header_plate
    ignore_signals()
    try:
        parent = open_parent(args.parent)
        if os.getppid() != args.parent:  # it died already, and its number may be another's
            return 0
        (prepare or prepare_header)()
    except Exception as error:  # noqa: BLE001 - whatever it is, the parent must not drive
        ready(f"refused: {_one_line(str(error) or type(error).__name__)}")
        return 2
    clock = clock or MonotonicClock()
    ready(_READY)
    seen = watch(read)
    if seen.verdict in (Verdict.CLOSED, Verdict.NEVER_OPENED):
        return 0
    if seen.verdict is Verdict.SILENT:
        parent.kill()
    outcome = recover(
        lambda check: open_plate(args.address, check),
        clock,
        parent.gone,
        lambda error: warn(_warning(args.parent, error)),
    )
    say(_report(args.address, args.parent, seen, outcome))
    return 0 if outcome.stopped else 1


if __name__ == "__main__":
    raise SystemExit(main())

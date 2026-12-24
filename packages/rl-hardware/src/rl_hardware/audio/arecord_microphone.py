"""The real microphone: ALSA's ``arecord`` as a child process, read in frames, with capture times.

:class:`ArecordMicrophone` implements :class:`~rl_hardware.audio.microphone.Microphone` by running
``arecord`` (alsa-utils) to write raw 16-bit mono PCM to a pipe; no audio library is needed. Use a
``plughw:CARD,DEV`` device (:func:`list_capture_devices` names them): the plug layer converts the
card's own rate to the one asked for, where a ``hw:`` device that cannot do it records at another
rate, which the microphone refuses at open.

**The process.** ``arecord`` is found on PATH and run by its absolute path from an argument list,
never through a shell; the device is one ``--device=NAME`` argument, and a name that starts with
``-`` is refused. It runs in the C locale (``LC_ALL=C``), so the messages parsed below are in
arecord's own words whatever the user's language; its stdin is closed. The pipe is shrunk to one
page where Linux allows it, so it cannot hide seconds of backlog: a slow reader leaves the audio in
ALSA's ring of ``buffer_ns``, and past that the ring overruns. Closing (or a ``with`` block, or the
microphone being garbage-collected) terminates arecord, waits 0.5 s, kills it if it is still running
and reaps it, so no process or zombie is left; a process that outlives SIGKILL by 2 s is left with a
:class:`RuntimeWarning` rather than hanging the caller. An arecord that PATH finds only through a
relative directory is refused.

**Reads** return exactly the samples asked for. One that gets no data for ``timeout_ns`` (wall
time) raises :class:`~rl_hardware.audio.microphone.MicrophoneError`, as does arecord exiting (its
exit code and last messages are in the error): through
:func:`~rl_hardware.voice.listener.listen` either halts the drive.

**Lost audio.** All loss happens in ALSA's ring, and arecord reports it on stderr as ``overrun!!!
(at least X ms long)`` (wording recorded on the Jetson Orin Nano, arecord 1.2.9, C locale). The frame
read when the line is seen reports ``ceil(X * rate / 1000)`` samples in ``dropped`` (an overrun line
without a length counts one): any nonzero ``dropped`` is a failure of the listener, which halts. arecord writes the audio
it captured before the gap to the pipe, then prints the line, so the gap lies after every byte that
had arrived by then: the frames still in the pipe keep their times, and the stream's sample index
jumps by the count only from that boundary on (bytes written after the line but counted before it
look older, the safe direction). Where the pipe's fill cannot be read, the boundary is put at the
pipe's capacity and every frame up to it reports at least one sample dropped. X is a lower bound (the
restart takes a few ms more; on the Jetson's ``default`` device a 350 ms stall lost 213 ms and
reported 52), so after an overrun the frames look older than they are and the measured lag stays that
much higher, shrinking at 200 ppm. A device may also grant a smaller ring than ``buffer_ns``
(``default`` there: about 160 ms), and then a slow reader overruns before the 250 ms lag guard.

**Capture times** are on ``clock`` (the robot passes :class:`~rl_hardware.linux_gpio.MonotonicClock`,
the drive's clock). The stream is a sample index; a read returns no earlier than the last sample that
has arrived was captured, so ``a = return time - ns_at(index after the audio that has arrived)`` is
at or after the true start of the stream. The estimate of the start is the minimum of these, from a
first estimate when the open's first bytes arrive, and it may move later only on a read that is
caught up, by at most 200 ppm of the time since the last read. Caught up means the pipe had room for
a period when the read began (arecord keeps it full while ALSA's ring holds a backlog, so room means
it had nothing more to give), and the read left less than one 20 ms period waiting in the pipe and
read ahead (arecord writes a period at a time), whatever the read's size. No clock decides it: how
long a read waited says nothing on a loaded machine. A reader that reads again at once, before
arecord has refilled the pipe, may pass for caught up, but the rise is 200 ppm of that short time.
A reader that spends more than about 100 ms (the pipe's page, less a period) between 20 ms reads
never passes, and does not follow a slow card's drift.
A reader that falls behind therefore cannot drag it: its frames keep their capture times, the lag
:func:`~rl_hardware.voice.listener.listen` measures grows with the true backlog until the 250 ms
guard halts, before the ring overruns, and a backlog that lasts keeps showing. The estimate is late
by at most the smallest latency of a caught-up read (about a 20 ms period plus scheduling); a card
running slow (a sound card's crystal: tens of ppm) is followed while the reader keeps up, one running
fast at once. Audio lost without any report makes the frames after it look older by the loss, and
that excess shrinks only at 200 ppm of caught-up time. Frame times are ``anchor + ns_at(index)``, so
they step by the estimate's corrections: consecutive frames may overlap or leave a gap of a few
microseconds (more after a correction). Samples that arrive more than 50 ms before the timeline
allows, with no overrun line, mean the timeline is broken; they count as lost audio, so the loop
halts, and the estimate restarts from them. The first estimate is taken when the open's first bytes
arrive, at most a period old on the devices tried; a device whose first burst were older than 50 ms
would trip this rule once, soon after the open, and halt the loop at start.

Linux only (ALSA). Standard library only: :mod:`select`, :mod:`fcntl` and :mod:`termios` are
imported when a microphone opens, so the module imports on Windows.
"""

import collections
import contextlib
import math
import os
import re
import shutil
import struct
import subprocess  # nosec B404
import warnings
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import IO, Protocol, Self

from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat, AudioFrame, MicrophoneError
from rl_hardware.gpio import Clock
from rl_hardware.values import check_positive_int

#: The package that provides arecord.
ARECORD_PACKAGE = "alsa-utils"
#: How fast the start-of-stream estimate may move later: sound-card crystals are specified at tens
#: of ppm.
MAX_DRIFT_PPM = 200
#: Samples this far ahead of the timeline, unreported, count as lost audio.
UNREPORTED_JUMP_NS = 50_000_000
#: ALSA's period: arecord writes this much at a time.
PERIOD_US = 20_000
#: The pipe's size after shrinking it: one page.
PIPE_BYTES = 4096
#: How long ``arecord -l`` may take.
LIST_TIMEOUT_S = 10.0
# How long close waits for arecord to end after asking, before killing it, and after killing it.
_TERMINATE_WAIT_S = 0.5
_KILL_WAIT_S = 2.0
# A pipe's capacity when Linux will not say: its default.
_DEFAULT_PIPE_BYTES = 65536
# Messages kept for an error's text.
_TAIL_LINES = 5
_NS_PER_S = 1_000_000_000
_OVERRUN = re.compile(r"overrun!!! \(at least ([0-9]+(?:\.[0-9]*)?) ms long\)")
_RATE_WARNING = "rate is not accurate"
_DEVICE_LINE = re.compile(r"^card (\d+): \S+ \[(.*)\], device (\d+): (.*?) \[.*\]$")


class PopenLike(Protocol):
    """What the microphone needs of a child process: :class:`subprocess.Popen` is one."""

    @property
    def stdout(self) -> IO[bytes] | None:
        """The process's output, raw PCM."""
        ...

    @property
    def stderr(self) -> IO[bytes] | None:
        """The process's messages."""
        ...

    @property
    def returncode(self) -> int | None:
        """Its exit code once it has ended and been waited for; None before."""
        ...

    def poll(self) -> int | None:
        """Its exit code if it has ended, else None."""
        ...

    def wait(self, timeout: float | None = None) -> int:
        """Wait for it to end and return its exit code; raises
        :class:`subprocess.TimeoutExpired` after ``timeout`` seconds."""
        ...

    def terminate(self) -> None:
        """Ask it to end (SIGTERM)."""
        ...

    def kill(self) -> None:
        """End it (SIGKILL)."""
        ...


#: Starts a process from an argument list and an environment.
Spawn = Callable[[Sequence[str], Mapping[str, str]], PopenLike]


def start_process(argv: Sequence[str], env: Mapping[str, str]) -> subprocess.Popen[bytes]:
    """Start ``argv`` with ``env``: stdin closed, stdout and stderr piped, no shell. The default
    ``spawn`` of :class:`ArecordMicrophone`."""
    # An argument list with an absolute path, never a shell.
    return subprocess.Popen(  # nosec B603
        list(argv),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=dict(env),
    )


def _arecord() -> str:
    """arecord's absolute path.

    Raises:
        MicrophoneError: arecord is not on PATH, or only through a relative entry.
    """
    found = shutil.which("arecord")
    if found is None:
        raise MicrophoneError(
            f"arecord was not found on PATH: install {ARECORD_PACKAGE} "
            f"(sudo apt install {ARECORD_PACKAGE})."
        )
    if not os.path.isabs(found):
        raise MicrophoneError(
            f"arecord was found as {found}, through a relative PATH entry: put only absolute "
            "directories on PATH (arecord is /usr/bin/arecord on Debian and Ubuntu)."
        )
    return found


def _c_locale() -> dict[str, str]:
    """The environment with arecord's messages in its own, untranslated words."""
    return {**os.environ, "LC_ALL": "C"}


def _samples_in(milliseconds: str, rate: int) -> int:
    """Whole samples in ``milliseconds`` (a decimal string) at ``rate``, rounded up, exactly."""
    return math.ceil(Fraction(milliseconds) * rate / 1000)


def _stop(process: PopenLike) -> None:
    """Terminate, wait, kill if still running, reap, and close the pipes. Safe to call twice."""
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(_TERMINATE_WAIT_S)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(_KILL_WAIT_S)
                except subprocess.TimeoutExpired:
                    warnings.warn(
                        f"arecord is still running {_KILL_WAIT_S:g} s after SIGKILL; giving up.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
    finally:
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()


class ArecordMicrophone:
    """A capture device read through an arecord child process; see the module's notes.

    Opening starts arecord and waits for its first audio.

    Args:
        device: The ALSA device, ``plughw:CARD,DEV`` recommended; ``default`` is the system's.
        fmt: The stream's format; arecord is asked for its rate.
        clock: The clock the frames are timed on: the drive's (the robot's
            :class:`~rl_hardware.linux_gpio.MonotonicClock`).
        buffer_ns: ALSA's ring: how far a reader may fall behind before audio is lost (at least two
            20 ms periods).
        timeout_ns: How long, in wall time, the open and each read wait for audio before failing.
        spawn: Starts the process (default :func:`start_process`); tests pass a fake.

    Raises:
        ValueError: ``device`` is empty, not a string or starts with ``-``, or a setting is out of
            range.
        MicrophoneError: arecord is not installed, exits before sending audio, sends none within
            ``timeout_ns``, or cannot record at the rate asked for.
    """

    def __init__(
        self,
        device: str = "default",
        fmt: AudioFormat = DEFAULT_FORMAT,
        *,
        clock: Clock,
        buffer_ns: int = 500_000_000,
        timeout_ns: int = 1_000_000_000,
        spawn: Spawn | None = None,
    ) -> None:
        if not isinstance(device, str) or not device or device.startswith("-"):
            raise ValueError(
                f"An ALSA device must be a name such as plughw:1,0, not starting with '-', "
                f"got {device!r}."
            )
        check_positive_int("ArecordMicrophone", "buffer_ns", buffer_ns)
        check_positive_int("ArecordMicrophone", "timeout_ns", timeout_ns)
        if buffer_ns < 2 * PERIOD_US * 1000:
            raise ValueError(
                f"ArecordMicrophone buffer_ns must hold two {PERIOD_US // 1000} ms periods, "
                f"got {buffer_ns} ns."
            )
        argv = [
            _arecord(),
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-c",
            str(fmt.channels),
            "-r",
            str(fmt.sample_rate),
            f"--device={device}",
            f"--buffer-time={buffer_ns // 1000}",
            f"--period-time={PERIOD_US}",
        ]
        self._device = device
        self._format = fmt
        self._clock = clock
        self._timeout_s = timeout_ns / _NS_PER_S
        self._closed = False
        self._pending = bytearray()  # audio read but not yet handed out
        self._stderr_buffer = b""
        self._tail: collections.deque[str] = collections.deque(maxlen=_TAIL_LINES)
        self._delivered = 0  # samples handed out: the next one's position in arecord's output
        self._offset = 0  # samples overruns lost before that position
        self._gaps: list[tuple[int, int]] = []  # (output position, samples lost) still ahead
        self._uncertain_until = 0  # frames before this output position report audio lost
        self._lost_at_open = 0  # an overrun reported before the first read, for its frame
        self._period_bytes = fmt.bytes_for(fmt.sample_rate * PERIOD_US // 1_000_000)
        self._anchor = 0  # the estimate of the stream's start on the clock, set at the open
        self._anchor_at = 0  # when it was last updated
        process = (spawn or start_process)(argv, _c_locale())
        self._finalizer = weakref.finalize(self, _stop, process)
        try:
            self._process = process
            self._stdout, self._stderr = self._pipes(process)
            self._open()
        except BaseException:
            self.close()
            raise

    def _pipes(self, process: PopenLike) -> tuple[int, int]:
        import fcntl
        import select

        if process.stdout is None or process.stderr is None:
            raise MicrophoneError("arecord was started without its output piped.")
        stdout, stderr = process.stdout.fileno(), process.stderr.fileno()
        os.set_blocking(stderr, False)
        # Best effort: a pipe the size of one page cannot hide seconds of backlog.
        with contextlib.suppress(AttributeError, OSError):
            fcntl.fcntl(stdout, fcntl.F_SETPIPE_SZ, PIPE_BYTES)
        try:
            self._pipe_bytes = int(fcntl.fcntl(stdout, fcntl.F_GETPIPE_SZ))
        except (AttributeError, OSError):
            self._pipe_bytes = _DEFAULT_PIPE_BYTES
        self._poll = select.poll()
        self._poll.register(stdout, select.POLLIN)
        return stdout, stderr

    def _open(self) -> None:
        """Wait for the first audio, refuse a wrong rate, and make the first estimate."""
        self._fill(1)
        now = self._clock.now_ns()
        self._lost_at_open = self._check(self._new_messages())
        if self._lost_at_open:  # a start-up burst: the gap is after the audio waiting now
            self._mark_gap(self._lost_at_open, self._waiting_bytes())
        captured = len(self._pending) // self._format.bytes_for(1)
        self._anchor = now - self._format.ns_at(captured)
        self._anchor_at = now

    @property
    def format(self) -> AudioFormat:
        """The stream's format."""
        return self._format

    @property
    def device(self) -> str:
        """The ALSA device recorded from."""
        return self._device

    def read(self, samples: int) -> AudioFrame:
        """Return the next ``samples`` samples, blocking until they have arrived.

        Raises:
            MicrophoneError: The microphone is closed, arecord ended or reported a wrong rate, or no
                audio came for ``timeout_ns``.
            ValueError: ``samples`` is not a positive whole number.
        """
        if self._closed:
            raise MicrophoneError("The arecord microphone is closed.")
        check_positive_int("A read's", "sample count", samples)
        size = self._format.bytes_for(samples)
        # arecord keeps the pipe full while ALSA's ring holds a backlog: it blocks only when less
        # than a period's room is left. A pipe with room for a period when the read begins means
        # arecord had nothing more to give, whatever the clocks say.
        at_start = self._waiting_bytes()
        room_at_start = at_start is not None and at_start <= self._pipe_bytes - self._period_bytes
        self._fill(size)
        now = self._clock.now_ns()
        pcm = bytes(self._pending[:size])
        del self._pending[:size]
        position = self._delivered
        self._delivered = position + samples
        reported = self._check(self._new_messages())
        waiting = self._waiting_bytes()  # read after stderr: it holds all audio from before a line
        if reported:
            self._mark_gap(reported, waiting)
        while self._gaps and self._gaps[0][0] <= position:
            self._offset += self._gaps.pop(0)[1]
        first = position + self._offset
        arrived = self._delivered + len(self._pending) // self._format.bytes_for(1)
        lost_before = self._offset + sum(lost for at, lost in self._gaps if at <= arrived)
        # Caught up: nothing waited behind a full pipe when the read began, and less than a period
        # is left waiting now (arecord writes a period at a time), whatever the read's size.
        left = len(self._pending) + (waiting if waiting is not None else self._period_bytes)
        caught_up = room_at_start and left < self._period_bytes
        dropped = reported + self._update_anchor(now, arrived + lost_before, caught_up)
        dropped += self._lost_at_open
        self._lost_at_open = 0
        if position < self._uncertain_until:
            dropped = max(dropped, 1)
        return AudioFrame(
            pcm,
            samples,
            self._anchor + self._format.ns_at(first),
            self._anchor + self._format.ns_at(first + samples),
            self._clock.clock_id,
            dropped,
        )

    def _waiting_bytes(self) -> int | None:
        """The bytes waiting in the pipe, or None where Linux will not say."""
        import fcntl
        import termios

        try:
            answer = fcntl.ioctl(self._stdout, termios.FIONREAD, bytes(4))
        except OSError:
            return None
        return int(struct.unpack("i", answer)[0])

    def _mark_gap(self, lost: int, waiting: int | None) -> None:
        """Place ``lost`` samples after all the audio that had arrived when the line was read;
        where that is unknown, after as much as the pipe can hold, with every frame up to there
        reporting audio lost."""
        import fcntl

        known = waiting is not None
        if waiting is None:
            try:
                waiting = fcntl.fcntl(self._stdout, fcntl.F_GETPIPE_SZ)
            except (AttributeError, OSError):
                waiting = _DEFAULT_PIPE_BYTES
        boundary = self._delivered + (len(self._pending) + waiting) // self._format.bytes_for(1)
        if not known:
            self._uncertain_until = max(self._uncertain_until, boundary)
        self._gaps.append((boundary, lost))

    def _update_anchor(self, now: int, arrived: int, caught_up: bool) -> int:
        """Fold a read into the start-of-stream estimate, given the stream index after the audio
        that has arrived by ``now`` and whether the read left less than a period waiting (only then
        may the estimate rise); returns the samples counted as lost when they arrived further ahead of the
        timeline than :data:`UNREPORTED_JUMP_NS`."""
        estimate = now - self._format.ns_at(arrived)
        rise = (now - self._anchor_at) * MAX_DRIFT_PPM // 1_000_000 if caught_up else 0
        bound = self._anchor + rise
        jump = bound - estimate
        self._anchor = min(bound, estimate)
        self._anchor_at = now
        if jump <= UNREPORTED_JUMP_NS:
            return 0
        return max(1, jump * self._format.sample_rate // _NS_PER_S)

    def _fill(self, size: int) -> None:
        """Read until at least ``size`` bytes are pending, waiting at most ``timeout_ns`` each
        time no data comes.

        Raises:
            MicrophoneError: arecord ended, or sent nothing for ``timeout_ns``.
        """
        while len(self._pending) < size:
            if not self._poll.poll(self._timeout_s * 1000):
                raise MicrophoneError(
                    f"No audio from arecord ({self._device}) for {self._timeout_s:g} s."
                )
            chunk = os.read(self._stdout, max(size - len(self._pending), PIPE_BYTES))
            if not chunk:
                raise self._ended()
            self._pending += chunk

    def _ended(self) -> MicrophoneError:
        """The error for arecord having closed its output: its exit code and last messages."""
        try:
            code: int | None = self._process.wait(_TERMINATE_WAIT_S)
        except subprocess.TimeoutExpired:
            code = None
        self._new_messages(final=True)
        said = " | ".join(self._tail) or "no message"
        return MicrophoneError(f"arecord ({self._device}) stopped (exit code {code}): {said}")

    def _new_messages(self, *, final: bool = False) -> list[str]:
        """The complete lines arecord has written to stderr since the last call (with ``final``,
        the incomplete last one too); each is kept for an error's text."""
        while True:
            try:
                chunk = os.read(self._stderr, PIPE_BYTES)
            except BlockingIOError:
                break
            if not chunk:
                final = True
                break
            self._stderr_buffer += chunk
        *lines, self._stderr_buffer = self._stderr_buffer.split(b"\n")
        if final and self._stderr_buffer:
            lines.append(self._stderr_buffer)
            self._stderr_buffer = b""
        text = [line.decode(errors="replace").strip() for line in lines]
        self._tail.extend(line for line in text if line)
        return text

    def _check(self, lines: list[str]) -> int:
        """The samples arecord reports lost in ``lines``.

        Raises:
            MicrophoneError: arecord records at another rate than asked for.
        """
        lost = 0
        for line in lines:
            if _RATE_WARNING in line:
                raise MicrophoneError(
                    f"arecord cannot record {self._device} at {self._format.sample_rate} Hz "
                    f"({line}): use a plughw:CARD,DEV device, which converts the rate "
                    "(list_capture_devices names them)."
                )
            if line.startswith("overrun"):
                found = _OVERRUN.search(line)
                lost += _samples_in(found.group(1), self._format.sample_rate) if found else 1
        return lost

    def close(self) -> None:
        """Stop arecord (terminate, wait, kill if needed, reap) and close its pipes; reading
        afterwards raises. Calling it again does nothing."""
        self._closed = True
        self._finalizer()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


@dataclass(frozen=True)
class CaptureDevice:
    """A capture device ``arecord -l`` lists.

    Attributes:
        card: The card's number.
        device: The device's number on the card.
        card_name: The card's long name.
        device_name: The device's name.
    """

    card: int
    device: int
    card_name: str
    device_name: str

    @property
    def alsa_name(self) -> str:
        """``plughw:CARD,DEV``: the device through ALSA's plug layer, which converts the rate."""
        return f"plughw:{self.card},{self.device}"


def parse_capture_devices(text: str) -> list[CaptureDevice]:
    """The devices in ``arecord -l``'s output (C locale)."""
    return [
        CaptureDevice(int(found[1]), int(found[3]), found[2], found[4])
        for found in map(_DEVICE_LINE.match, text.splitlines())
        if found
    ]


def list_capture_devices() -> list[CaptureDevice]:
    """The capture devices ALSA knows, from ``arecord -l``.

    Raises:
        MicrophoneError: arecord is not installed, could not be run, did not answer within
            :data:`LIST_TIMEOUT_S`, or failed.
    """
    arecord = _arecord()
    try:
        # An argument list with an absolute path, never a shell.
        result = subprocess.run(  # nosec B603
            [arecord, "-l"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=_c_locale(),
            timeout=LIST_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise MicrophoneError(f"arecord -l did not answer within {LIST_TIMEOUT_S:g} s.") from error
    except OSError as error:
        raise MicrophoneError(f"arecord -l could not be run: {error}") from error
    if result.returncode != 0:
        raise MicrophoneError(
            f"arecord -l failed (exit code {result.returncode}): {result.stderr.strip()}"
        )
    return parse_capture_devices(result.stdout)

"""The real speaker: ALSA's ``aplay`` as a child process, one per clip, fed without blocking.

:class:`AplaySpeaker` implements :class:`~rl_hardware.audio.speaker.Speaker` by running ``aplay``
(alsa-utils) to read a clip's raw 16-bit mono PCM from a pipe; no audio library is needed. Use a
``plughw:CARD,DEV`` device (``aplay -l`` lists the cards and their devices): the plug layer converts
the clip's rate to one the card plays, where a ``hw:`` device that cannot do it plays at another
rate, which the speaker refuses.

**The process.** ``aplay`` is found on PATH and run by its absolute path from an argument list, never
through a shell; the device is one ``--device=NAME`` argument, and only the names
:func:`~rl_hardware.audio.alsa.check_device` takes are passed (``default``, ``hw``, ``plughw`` and a
few more, with plain arguments). It runs in the C locale (``LC_ALL=C``); its stdout is discarded.

**Opening** plays 10 ms of silence and waits for aplay to end (``timeout_ns`` at most), so a device
that is missing or busy raises before the robot runs, with aplay's message.

**Playing.** :meth:`~AplaySpeaker.play` starts a process and writes what its pipe takes;
:meth:`~AplaySpeaker.poll` writes the rest, closes the pipe and says True until the process has
ended, which is after the card has played the clip out. A process that ends with another exit code
than 0, or before it was given the whole clip, a rate it cannot play, and every :class:`OSError`
raise :class:`~rl_hardware.audio.speaker.SpeakerError` with aplay's last messages.

**A cut** (:meth:`~AplaySpeaker.stop`, or a new clip) kills the process, which drops the audio ALSA
holds, and waits 20 ms at most: it never holds a tick. A child not dead by then is given nothing
more, is reaped by a later poll, and counts as playing until then, so that the gate voice keeps on
the robot's own sounds stays shut while it may still be heard. With four processes not yet ended, a
clip is refused rather than a fifth started. :meth:`~AplaySpeaker.close` (or a
``with`` block, or the speaker being garbage-collected) terminates what is left, waits 0.5 s, kills
it if it is still running and reaps it; a process that outlives SIGKILL by 2 s is left with a
:class:`RuntimeWarning`.

Linux (ALSA). Standard library only; it imports on Windows.
"""

import collections
import contextlib
import functools
import os
import subprocess  # nosec B404
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import IO, Protocol, Self

from rl_hardware.audio.alsa import (
    ChildProcess,
    c_locale,
    check_device,
    close_pipes,
    find_tool,
    stop_process,
)
from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat
from rl_hardware.audio.speaker import Clip, SpeakerError
from rl_hardware.closing import run_all
from rl_hardware.values import check_positive_int

# How long a cut waits for the killed process to be reaped: less than a control period.
_CUT_WAIT_S = 0.02
_PROBE_NS = 10_000_000
# Messages kept for an error's text, and the most read at once: a whole pipe.
_TAIL_LINES = 5
_READ_BYTES = 65536
# The most of an unfinished line kept, and the most processes left running at once.
_LINE_BYTES = 4096
_MAX_LIVE = 4
_RATE_WARNING = "rate is not accurate"
_NS_PER_S = 1_000_000_000


class PlayerProcess(ChildProcess, Protocol):
    """What the speaker needs of a child process: :class:`subprocess.Popen` is one. Its pipes are
    raw and non-blocking: a write returns how much was taken, None for nothing, and a read returns
    None when there is nothing to read."""

    @property
    def stdin(self) -> IO[bytes] | None:
        """The process's input, raw PCM."""
        ...

    @property
    def stderr(self) -> IO[bytes] | None:
        """The process's messages."""
        ...


#: Starts a process from an argument list and an environment.
Spawn = Callable[[Sequence[str], Mapping[str, str]], PlayerProcess]


def start_player(argv: Sequence[str], env: Mapping[str, str]) -> subprocess.Popen[bytes]:
    """Start ``argv`` with ``env``: stdin and stderr raw, non-blocking pipes, stdout discarded, no
    shell. The default ``spawn`` of :class:`AplaySpeaker`."""
    # An argument list with an absolute path, never a shell.
    process = subprocess.Popen(  # nosec B603
        list(argv),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=dict(env),
        bufsize=0,
    )
    try:
        for stream in (process.stdin, process.stderr):
            if stream is not None:
                os.set_blocking(stream.fileno(), False)
    except BaseException:  # nothing owns the child yet
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait(_CUT_WAIT_S)
        close_pipes(process)
        raise
    return process


def _stop_all(live: list[PlayerProcess]) -> None:
    """Stop and reap every process left, each whatever happens to the others."""
    outcome = run_all([functools.partial(stop_process, process, "aplay") for process in live])
    live.clear()
    outcome.raise_first()


class AplaySpeaker:
    """A playback device played through aplay child processes; see the module's notes.

    Opening plays a short silence.

    Args:
        device: The ALSA device, ``plughw:CARD,DEV`` recommended; ``default`` is the system's.
        fmt: The format of the clips it plays.
        timeout_ns: How long, in wall time, the open waits for the silence to have played.
        spawn: Starts a process (default :func:`start_player`); tests pass a fake.

    Raises:
        ValueError: ``device`` is not a name :func:`~rl_hardware.audio.alsa.check_device` takes, or
            ``timeout_ns`` is not a positive whole number.
        SpeakerError: aplay is not installed, cannot open the device or play at the rate asked for,
            or has not ended ``timeout_ns`` after it was started.
    """

    def __init__(
        self,
        device: str = "default",
        fmt: AudioFormat = DEFAULT_FORMAT,
        *,
        timeout_ns: int = 2_000_000_000,
        spawn: Spawn | None = None,
    ) -> None:
        check_device(device)
        check_positive_int("AplaySpeaker", "timeout_ns", timeout_ns)
        self._argv = [
            find_tool("aplay", SpeakerError),
            "-t",
            "raw",
            "-f",
            "S16_LE",
            "-c",
            str(fmt.channels),
            "-r",
            str(fmt.sample_rate),
            f"--device={device}",
        ]
        self._device = device
        self._format = fmt
        self._spawn = spawn or start_player
        self._closed = False
        self._current: PlayerProcess | None = None  # the one being fed or heard
        self._live: list[PlayerProcess] = []  # every one not reaped yet, the current one too
        self._pending = memoryview(b"")  # what the current one has not taken
        self._said = b""  # its messages: an incomplete line
        self._tail: collections.deque[str] = collections.deque(maxlen=_TAIL_LINES)
        self._finalizer = weakref.finalize(self, _stop_all, self._live)
        try:
            self._probe(timeout_ns / _NS_PER_S)
        except BaseException:
            self.close()
            raise

    def _probe(self, timeout_s: float) -> None:
        """Play a short silence and wait for it, so that a device that cannot play says so now."""
        samples = self._format.sample_rate * _PROBE_NS // _NS_PER_S
        self.play(Clip(bytes(self._format.bytes_for(max(1, samples))), self._format))
        process = self._current
        if process is not None:
            try:
                process.wait(timeout_s)
            except subprocess.TimeoutExpired as error:
                with contextlib.suppress(SpeakerError):  # a line it refuses is in the tail too
                    self._hear(process)
                said = " | ".join(self._tail) or "no message"
                raise SpeakerError(
                    f"aplay ({self._device}) did not play a short silence within {timeout_s:g} s: "
                    f"{said}"
                ) from error
        self.poll()

    @property
    def format(self) -> AudioFormat:
        """The format of the clips it plays."""
        return self._format

    @property
    def device(self) -> str:
        """The ALSA device played to."""
        return self._device

    def play(self, clip: Clip) -> None:
        """Start ``clip`` without blocking, cutting the one playing.

        Raises:
            ValueError: The clip is in another format than :attr:`format`.
            SpeakerError: The speaker is closed, aplay could not be run or failed, or four aplay
                processes are still not ending.
        """
        self._check_open()
        if clip.format != self._format:
            raise ValueError(
                f"The speaker plays {self._format.sample_rate} Hz clips, got "
                f"{clip.format.sample_rate} Hz: make it with load_clip(path, speaker.format)."
            )
        self.stop()
        self._reap()
        if len(self._live) >= _MAX_LIVE:
            raise SpeakerError(f"aplay ({self._device}): aplay processes are not ending")
        self._said = b""
        self._tail.clear()
        self._pending = memoryview(clip.pcm)
        try:
            process = self._spawn(self._argv, c_locale())
        except OSError as error:
            raise SpeakerError(f"aplay ({self._device}) could not be run: {error}") from error
        self._live.append(process)
        self._current = process
        self._feed(process)

    def poll(self) -> bool:
        """Give aplay more of the clip, without blocking; True while it still runs. False once on
        the poll that finds it ended; with no clip, True while a process a cut left has not ended.

        Raises:
            SpeakerError: The speaker is closed, or aplay failed.
        """
        self._check_open()
        self._reap()
        process = self._current
        if process is not None:
            self._hear(process)
            self._feed(process)
            code = process.poll()
            if code is not None:
                self._finish(process, code)
                return False  # this clip has ended; what a cut left shows at the next poll
            return True
        return bool(self._live)

    def stop(self) -> None:
        """Cut the clip playing, waiting 20 ms at most for its process; with none, do nothing.

        Raises:
            SpeakerError: The process could not be killed.
        """
        process = self._current
        if process is None:
            return
        self._current = None
        try:
            process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(_CUT_WAIT_S)
        except OSError as error:
            raise SpeakerError(f"aplay ({self._device}) could not be stopped: {error}") from error
        finally:
            close_pipes(process)
            self._reap()

    def close(self) -> None:
        """Stop every aplay left (terminate, wait, kill if needed, reap); playing afterwards raises.
        Calling it again does nothing.

        Raises:
            SpeakerError: A process could not be signalled.
        """
        self._closed = True
        self._current = None
        try:
            self._finalizer()
        except OSError as error:
            raise SpeakerError(f"aplay ({self._device}) could not be stopped: {error}") from error

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise SpeakerError("The aplay speaker is closed.")

    def _reap(self) -> None:
        """Forget the processes that have ended, the current one aside."""
        self._live[:] = [p for p in self._live if p is self._current or p.poll() is None]

    def _feed(self, process: PlayerProcess) -> None:
        """Write what the pipe takes of the clip, and close it behind the last byte."""
        stdin = process.stdin
        if stdin is None or stdin.closed:
            return
        try:
            while self._pending:
                taken = stdin.write(self._pending)
                if not taken:
                    return  # the pipe is full: the next poll goes on
                self._pending = self._pending[taken:]
            stdin.close()
        except OSError as error:  # aplay has gone: its own words say why
            self._hear(process, final=True)
            self._fail(f"took no more audio ({error})")

    def _hear(self, process: PlayerProcess, *, final: bool = False) -> None:
        """Keep what aplay has said since the last call (with ``final``, an incomplete last line
        too), and refuse a rate it cannot play."""
        if process.stderr is None:
            return
        try:
            self._said += process.stderr.read(_READ_BYTES) or b""
        except OSError as error:
            self._fail(f"could not be read ({error})")
        *lines, self._said = self._said.split(b"\n")
        self._said = self._said[-_LINE_BYTES:]  # a line that never ends is not kept whole
        if final:
            lines.append(self._said)
            self._said = b""
        text = [line.decode(errors="replace").strip() for line in lines]
        self._tail.extend(line for line in text if line)
        for line in text:
            if _RATE_WARNING in line:
                self._fail(
                    f"cannot play at {self._format.sample_rate} Hz ({line}): use a plughw:CARD,DEV "
                    "device, which converts the rate"
                )

    def _finish(self, process: PlayerProcess, code: int) -> None:
        """aplay has ended with ``code``: release it, and raise if it did not play the clip."""
        self._hear(process, final=True)
        if code != 0 or self._pending:
            said = " | ".join(self._tail) or "no message"
            self._fail(f"failed (exit code {code}): {said}")
        self._current = None
        close_pipes(process)
        self._reap()

    def _fail(self, what: str) -> None:
        """Cut the clip and raise a :class:`SpeakerError` saying ``what``, with aplay's messages."""
        said = " | ".join(self._tail)
        if said and said not in what:
            what = f"{what}: {said}"
        error = SpeakerError(f"aplay ({self._device}) {what}")
        try:
            self.stop()
        except SpeakerError as also:
            error.add_note(f"Also failed: {also!r}")
        raise error

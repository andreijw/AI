"""Test doubles for the voice tests: a silent microphone on a clock, a real-time clock that skips
the process's pauses, and the ``listen`` tool's listener in the runner's wait; standard library and
the portable voice modules only.

The virtual microphone with clips and motor noise is NumPy and comes with the audio backends; the
voice layer's tests need only frames that arrive on time, late or with audio lost.
"""

import threading
import time
from collections.abc import Callable
from typing import Self

from rl_hardware.audio.microphone import (
    DEFAULT_FORMAT,
    AudioFormat,
    AudioFrame,
    Microphone,
    MicrophoneError,
)
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.gpio import Clock
from rl_hardware.voice.listener import ListeningClock, VoiceListener, listening_clock
from rl_hardware.voice.speech import SpeechRecognizer

MS = 1_000_000


class PauseSkippingClock:
    """Real time for code with threads, with the pauses of a busy machine left out.

    A gap between two readings longer than :attr:`MAX_GAP_NS` counts as that much: the threads read
    it every 20 ms or so, so a longer gap is the whole process stalled (a garbage collection of a
    large test session takes 0.5 s), not time the code under test spent. A sleep on the clock counts
    in full. Waits that do not read it, such as a lock's timeout, stay real.

    Its limit: time is left out only when no thread reads the clock for more than 50 ms. While the
    drive's control thread ticks, a loop that is really slow is measured in real time and still
    halts. The lock keeps two threads from counting one gap twice. Implements
    :class:`~rl_hardware.gpio.Clock`.
    """

    MAX_GAP_NS = 50 * MS
    clock_id = "pause-skipping"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._real_ns = time.monotonic_ns()
        self._now_ns = 0

    def now_ns(self) -> int:
        """The real time since the clock was made, less what pauses took beyond the gap."""
        with self._lock:
            real_ns = time.monotonic_ns()
            self._now_ns += min(real_ns - self._real_ns, self.MAX_GAP_NS)
            self._real_ns = real_ns
            return self._now_ns

    def sleep_ns(self, duration_ns: int) -> None:
        """Wait ``duration_ns`` of this clock's time, in steps no longer than the gap.

        Raises:
            ValueError: ``duration_ns`` is negative.
        """
        if duration_ns < 0:
            raise ValueError(f"Cannot sleep a negative duration, {duration_ns} ns.")
        end_ns = self.now_ns() + duration_ns
        while (left_ns := end_ns - self.now_ns()) > 0:
            time.sleep(min(left_ns, self.MAX_GAP_NS // 2) / 1e9)


class ClockMicrophone:
    """Silent frames on a timeline from the clock's time at construction, as a real microphone
    delivers them: a read waits until its last sample is captured, a late reader gets buffered audio
    at once, and :meth:`lose` marks the next frame as following an overrun.

    Implements :class:`~rl_hardware.audio.microphone.Microphone`.
    """

    def __init__(self, clock: VirtualClock, fmt: AudioFormat = DEFAULT_FORMAT) -> None:
        self._clock = clock
        self._format = fmt
        self._start_ns = clock.now_ns()
        self._position = 0
        self._lost = 0
        self.closed = False

    @property
    def format(self) -> AudioFormat:
        return self._format

    def lose(self, samples: int) -> None:
        """Drop ``samples`` before the next frame, as an overrun does."""
        self._lost += samples

    def read(self, samples: int) -> AudioFrame:
        if self.closed:
            raise MicrophoneError("The microphone is closed.")
        self._position += self._lost
        first = self._position
        self._position += samples
        end_ns = self._start_ns + self._format.ns_at(self._position)
        if end_ns > self._clock.now_ns():
            self._clock.sleep_ns(end_ns - self._clock.now_ns())
        dropped, self._lost = self._lost, 0
        return AudioFrame(
            pcm=bytes(self._format.bytes_for(samples)),
            sample_count=samples,
            timestamp_ns=self._start_ns + self._format.ns_at(first),
            end_ns=end_ns,
            clock_id=self._clock.clock_id,
            dropped=dropped,
        )

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class InTheWait:
    """The ``listen`` tool's listener in the runner's wait, as :func:`listen_in_the_wait` starts it:
    always alive (an error comes out of the wait, and ends the run), and stopped by closing every
    microphone it read. So the run's end one tick after the listener dies (``cli._ending``'s
    drain) and the error read from ``listening.error`` after the run are exercised only by the
    tests on the listener's own thread (:func:`~rl_hardware.voice.cli.listen_on_a_thread`)."""

    def __init__(self, mic: Microphone) -> None:
        self.mics = [mic]
        self.alive = True
        self.error: BaseException | None = None

    def stop(self) -> bool:
        for mic in self.mics:
            mic.close()
        return True


def listen_in_the_wait(
    mic: Microphone,
    recognizer: SpeechRecognizer,
    listener: VoiceListener,
    reopen: Callable[[], Microphone] | None,
    clock: Clock,
) -> tuple[ListeningClock, InTheWait]:
    """``rl_hardware.voice.cli.main``'s ``start_listening`` for a virtual clock: the listener hears
    the frames in the runner's wait, on its thread
    (:func:`~rl_hardware.voice.listener.listening_clock`), as on the virtual robot, since a thread
    cannot share a :class:`VirtualClock`."""
    started = InTheWait(mic)

    def reopened() -> Microphone:
        assert reopen is not None
        started.mics.append(reopen())
        return started.mics[-1]

    waiting = listening_clock(
        clock, mic, recognizer, listener, reopen=None if reopen is None else reopened
    )
    return waiting, started

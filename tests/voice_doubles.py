"""Test doubles for the voice tests: a silent microphone on a clock, standard library only.

The virtual microphone with clips and motor noise is NumPy and comes with the audio backends; the
voice layer's tests need only frames that arrive on time, late or with audio lost.
"""

from typing import Self

from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat, AudioFrame, MicrophoneError
from rl_hardware.fake_gpio import VirtualClock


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

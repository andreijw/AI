"""A microphone on a virtual clock: clips placed on a timeline, plus noise, read in real-time frames.

:class:`VirtualMicrophone` implements :class:`~rl_hardware.audio.microphone.Microphone` on any
:class:`~rl_hardware.gpio.Clock`. Its stream starts when it is made and is silence until something is
played: :meth:`~VirtualMicrophone.play` places a clip of float samples (full scale ``[-1, 1)``, at
the microphone's sample rate) at a time on the stream's timeline, and clips that overlap add up. Each
read returns the timeline's samples for its interval plus a :class:`NoiseSource`'s, converted with
:func:`~rl_hardware.audio.pcm.to_pcm`, so a loud mix saturates as an ADC does
(:attr:`~VirtualMicrophone.clipped` counts it).

**Time.** A read of ``n`` samples covers the next ``n`` of the stream, and its capture ends when the
last of them has been heard. If that is still ahead, the read sleeps the clock until then: on the
virtual robot's :class:`~rl_hardware.fake_gpio.VirtualClock` that steps the physics and ticks the
drive, as a sonar's measurement does, so the microphone is a driver and is never read from an action
scheduled on the clock. A reader that is behind gets buffered audio at once; one further behind than
``buffer_ns`` loses the oldest audio, and the next frame's ``dropped`` says how many samples.

:class:`MotorNoise` is the noise of the robot's own motors: a hum whose pitch follows each wheel's
speed and a hiss that grows with it. Its gains are **placeholders** until the real motors are
recorded.

NumPy.
"""

import math
from collections.abc import Callable
from typing import Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat, AudioFrame, MicrophoneError
from rl_hardware.audio.pcm import to_pcm
from rl_hardware.gpio import Clock
from rl_hardware.values import check_non_negative, check_positive, check_positive_int

_NS_PER_S = 1_000_000_000


@runtime_checkable
class NoiseSource(Protocol):
    """Noise added to a :class:`VirtualMicrophone`'s frames, asked for once each frame is captured."""

    def __call__(self, start_ns: int, n: int, fmt: AudioFormat) -> NDArray[np.float32]:
        """``n`` float samples of noise at ``fmt``'s rate, the first heard at ``start_ns``."""
        ...


class VirtualMicrophone:
    """A microphone whose stream is clips on a timeline plus noise, read on ``clock``.

    Args:
        clock: The clock the stream is timed on and a read sleeps on; the stream starts at its time
            now.
        fmt: The stream's format.
        noise: Added to every frame; None for none.
        buffer_ns: How much captured audio waits for a late reader before the oldest is lost.

    Raises:
        ValueError: ``buffer_ns`` is not a positive whole number, or holds not one sample.
    """

    def __init__(
        self,
        clock: Clock,
        fmt: AudioFormat = DEFAULT_FORMAT,
        *,
        noise: NoiseSource | None = None,
        buffer_ns: int = 1_000_000_000,
    ) -> None:
        check_positive_int("VirtualMicrophone", "buffer_ns", buffer_ns)
        self._capacity = buffer_ns * fmt.sample_rate // _NS_PER_S
        if self._capacity < 1:
            raise ValueError(f"A buffer of {buffer_ns} ns holds no sample at {fmt.sample_rate} Hz.")
        self._clock = clock
        self._format = fmt
        self._noise = noise
        self._start_ns = clock.now_ns()
        self._position = 0  # the next sample to read, counted from the stream's start
        self._clips: list[tuple[int, NDArray[np.float32]]] = []
        self._closed = False
        #: Samples saturated so far because the mix was out of full scale.
        self.clipped = 0

    @property
    def format(self) -> AudioFormat:
        """The stream's format."""
        return self._format

    def _first_index_at(self, time_ns: int) -> int:
        """The first sample that starts at or after ``time_ns``."""
        return -(-(time_ns - self._start_ns) * self._format.sample_rate // _NS_PER_S)

    def _captured_by(self, time_ns: int) -> int:
        """How many samples have been heard in full by ``time_ns``."""
        elapsed = time_ns - self._start_ns
        return ((elapsed + 1) * self._format.sample_rate - 1) // _NS_PER_S

    def play(self, clip: ArrayLike, at_ns: int | None = None) -> None:
        """Place ``clip``, float samples at the microphone's rate, on the timeline from ``at_ns``
        (default: the clock's time now). The part of it that falls before the next sample to be read
        is never heard.

        Raises:
            ValueError: ``clip`` is not one channel of finite samples.
        """
        samples = np.array(clip, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError(f"A clip must be one channel of samples, got shape {samples.shape}.")
        if not np.all(np.isfinite(samples)):
            raise ValueError("A clip's samples must be finite.")
        start = self._first_index_at(self._clock.now_ns() if at_ns is None else at_ns)
        self._clips.append((start, samples))  # the next read forgets it if it is already past

    def read(self, samples: int) -> AudioFrame:
        """Return the next ``samples`` samples, sleeping the clock until the last is captured.

        Raises:
            MicrophoneError: The microphone is closed.
            ValueError: ``samples`` is not a positive whole number.
        """
        if self._closed:
            raise MicrophoneError("The virtual microphone is closed.")
        check_positive_int("A read's", "sample count", samples)
        now = self._clock.now_ns()
        oldest = self._captured_by(now) - self._capacity
        dropped = max(0, oldest - self._position)
        first = self._position + dropped
        self._position = first + samples
        start_ns = self._start_ns + self._format.ns_at(first)
        end_ns = self._start_ns + self._format.ns_at(self._position)
        if end_ns > now:
            self._clock.sleep_ns(end_ns - now)
        signal = self._timeline(first, samples)
        if self._noise is not None:
            signal += self._noise(start_ns, samples, self._format)
        pcm, clipped = to_pcm(signal)
        self.clipped += clipped
        return AudioFrame(pcm, samples, start_ns, end_ns, self._clock.clock_id, dropped)

    def _timeline(self, first: int, n: int) -> NDArray[np.float32]:
        """The clips' samples ``[first, first + n)``, summed; forgets the clips that end in it."""
        out = np.zeros(n, dtype=np.float32)
        end = first + n
        for start, clip in self._clips:
            low, high = max(first, start), min(end, start + clip.size)
            if low < high:
                out[low - first : high - first] += clip[low - start : high - start]
        self._clips = [(start, clip) for start, clip in self._clips if start + clip.size > end]
        return out

    def close(self) -> None:
        """Stop the stream; reading afterwards raises."""
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class MotorNoise:
    """The motors' noise, from the wheels' speeds: a hum and a hiss.

    Each wheel hums at ``hum_hz_per_mps`` Hz per m/s of rim speed, with peak ``hum_gain`` per m/s and
    harmonics falling as 1/h (those at or above half the sample rate are left out, as an
    anti-aliasing filter would); a broadband hiss has an RMS of ``noise_gain`` per m/s of the
    wheels' mean speed. At rest it is silent.

    ``speeds`` is sampled once per frame, when the frame has been captured, and the level moves in a
    straight line from the previous frame's sample to this one's across the frame (the drive's
    acceleration limit changes a wheel by little in 20 ms; a halt falls silent within a frame). A
    frame read late from the buffer gets the speeds at the time it is read.

    **The gains are placeholders**, chosen to be audible over silence, not measured: they are to be
    replaced by a recording of the real motors.

    Args:
        speeds: The wheels' rim speeds in m/s, any sign (the virtual robot's
            :meth:`~rl_hardware.virtual.robot.VirtualRobot.wheel_rim_speeds`). Called from the
            microphone's read after its sleep, never from an action scheduled on the clock.
        rng: The hiss's random stream.
        hum_hz_per_mps: The hum's fundamental per m/s of a wheel's speed.
        hum_gain: The hum's peak per m/s.
        noise_gain: The hiss's RMS per m/s.
        harmonics: How many harmonics the hum has, the fundamental included.

    Raises:
        ValueError: A setting out of range.
    """

    def __init__(
        self,
        speeds: Callable[[], ArrayLike],
        rng: np.random.Generator,
        *,
        hum_hz_per_mps: float = 400.0,
        hum_gain: float = 0.2,
        noise_gain: float = 0.05,
        harmonics: int = 4,
    ) -> None:
        check_positive("MotorNoise", "hum_hz_per_mps", hum_hz_per_mps)
        check_non_negative("MotorNoise", "hum_gain", hum_gain)
        check_non_negative("MotorNoise", "noise_gain", noise_gain)
        check_positive_int("MotorNoise", "harmonics", harmonics)
        self._speeds = speeds
        self._rng = rng
        self.hum_hz_per_mps = hum_hz_per_mps
        self.hum_gain = hum_gain
        self.noise_gain = noise_gain
        self.harmonics = harmonics
        self._last: NDArray[np.float64] | None = None
        self._phase: NDArray[np.float64] | None = None  # each wheel's fundamental, in radians

    def __call__(self, start_ns: int, n: int, fmt: AudioFormat) -> NDArray[np.float32]:
        """``n`` samples of the motors' noise at ``fmt``'s rate (``start_ns`` is not needed: the
        noise follows the speeds as they are sampled)."""
        now = np.abs(np.asarray(self._speeds(), dtype=np.float64))
        last = now if self._last is None else self._last
        phase0 = np.zeros_like(now) if self._phase is None else self._phase
        rate = fmt.sample_rate
        level = last[:, None] + (now - last)[:, None] * (np.arange(1, n + 1) / n)
        frequency = self.hum_hz_per_mps * level
        phase = phase0[:, None] + 2 * math.pi * np.cumsum(frequency, axis=1) / rate
        hum = np.zeros(n)
        for h in range(1, self.harmonics + 1):
            audible = h * frequency < rate / 2
            hum += np.sum(self.hum_gain * level / h * np.sin(h * phase) * audible, axis=0)
        hiss = self.noise_gain * level.mean(axis=0) * self._rng.standard_normal(n)
        self._last = now
        self._phase = phase[:, -1] % (2 * math.pi)
        return (hum + hiss).astype(np.float32)

"""rl_hardware.audio.virtual_microphone.MotorNoise: a hum and a hiss that follow the wheels' speeds."""

import numpy as np
import pytest

from rl_hardware.audio.microphone import DEFAULT_FORMAT, FRAME_SAMPLES
from rl_hardware.audio.virtual_microphone import MotorNoise, NoiseSource

RATE = DEFAULT_FORMAT.sample_rate


def rms(signal):
    return float(np.sqrt(np.mean(np.asarray(signal, dtype=np.float64) ** 2)))


class Wheels:
    """Wheel speeds a test sets, read by the noise as the robot's would be."""

    def __init__(self, left=0.0, right=0.0):
        self.speeds = (left, right)

    def __call__(self):
        return self.speeds


def frames(noise, count, n=FRAME_SAMPLES):
    """``count`` successive frames of ``noise``, joined."""
    return np.concatenate(
        [noise(DEFAULT_FORMAT.ns_at(k * n), n, DEFAULT_FORMAT) for k in range(count)]
    )


def test_motor_noise_is_a_noise_source_and_silent_at_rest():
    noise = MotorNoise(Wheels(), np.random.default_rng(0))
    assert isinstance(noise, NoiseSource)
    signal = frames(noise, 5)
    assert signal.dtype == np.float32 and signal.size == 5 * FRAME_SAMPLES
    assert rms(signal) == 0.0


def test_motor_noise_grows_louder_with_speed():
    def level(speed):
        return rms(frames(MotorNoise(Wheels(speed, speed), np.random.default_rng(0)), 25))

    assert 0.0 < level(0.1) < level(0.2) < level(0.4)
    assert level(-0.2) == pytest.approx(level(0.2), rel=0.05), "backward is as loud as forward"


def test_a_turn_on_the_spot_is_as_loud_as_driving_straight_and_hisses_as_much():
    def level(left, right, **gains):
        noise = MotorNoise(Wheels(left, right), np.random.default_rng(0), **gains)
        return rms(frames(noise, 25))

    assert level(-0.2, 0.2) == pytest.approx(level(0.2, 0.2), rel=0.05)
    assert level(-0.2, 0.2, hum_gain=0.0) == pytest.approx(level(0.2, 0.2, hum_gain=0.0))


@pytest.mark.parametrize("speed", [0.1, 0.2, 0.4])
def test_the_hums_pitch_is_proportional_to_wheel_speed(speed):
    noise = MotorNoise(Wheels(speed, speed), np.random.default_rng(0), noise_gain=0.0)
    signal = frames(noise, 50)  # 1 s: 1 Hz bins
    peak_hz = np.argmax(np.abs(np.fft.rfft(signal))) * RATE / signal.size
    assert peak_hz == pytest.approx(noise.hum_hz_per_mps * speed, abs=1.0)


def test_the_hum_keeps_its_phase_across_frames():
    # One 1 s frame and fifty 20 ms frames make the same hum: no click at a frame's edge.
    wheels = Wheels(0.2, 0.2)
    whole = MotorNoise(wheels, np.random.default_rng(0), noise_gain=0.0)
    pieces = MotorNoise(wheels, np.random.default_rng(0), noise_gain=0.0)
    np.testing.assert_allclose(frames(pieces, 50), whole(0, RATE, DEFAULT_FORMAT), atol=1e-5)


def test_the_level_moves_from_the_last_reads_speed_to_this_ones_across_the_frame():
    wheels = Wheels()
    noise = MotorNoise(wheels, np.random.default_rng(0), hum_gain=0.0)
    noise(0, 1600, DEFAULT_FORMAT)  # sampled at rest
    wheels.speeds = (0.4, 0.4)
    ramp = noise(DEFAULT_FORMAT.ns_at(1600), 1600, DEFAULT_FORMAT)
    quarters = [rms(part) for part in np.split(ramp, 4)]
    assert quarters == sorted(quarters), "rising across the frame, not a step at its start"
    assert quarters[0] < 0.4 * quarters[-1]
    steady = noise(DEFAULT_FORMAT.ns_at(3200), 1600, DEFAULT_FORMAT)
    assert rms(steady[:400]) == pytest.approx(rms(steady[-400:]), rel=0.15), "then steady"


def test_a_halt_falls_silent_within_one_frame():
    wheels = Wheels(0.3, 0.3)
    noise = MotorNoise(wheels, np.random.default_rng(0))
    noise(0, FRAME_SAMPLES, DEFAULT_FORMAT)
    wheels.speeds = (0.0, 0.0)
    noise(20_000_000, FRAME_SAMPLES, DEFAULT_FORMAT)  # falling to zero across this frame
    assert rms(noise(40_000_000, FRAME_SAMPLES, DEFAULT_FORMAT)) == 0.0


def test_motor_noise_is_reproducible_from_its_generator():
    wheels = Wheels(0.2, 0.1)
    first = frames(MotorNoise(wheels, np.random.default_rng(3)), 10)
    again = frames(MotorNoise(wheels, np.random.default_rng(3)), 10)
    other = frames(MotorNoise(wheels, np.random.default_rng(4)), 10)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_harmonics_above_the_nyquist_frequency_are_left_out():
    # A 3 kHz fundamental: the third and fourth harmonics would alias below 8 kHz.
    speed = 1.0
    noise = MotorNoise(
        Wheels(speed, speed), np.random.default_rng(0), hum_hz_per_mps=3000.0, noise_gain=0.0
    )
    signal = frames(noise, 50)
    spectrum = np.abs(np.fft.rfft(signal))
    fundamental = noise.hum_hz_per_mps * speed
    allowed = [h * fundamental for h in range(1, noise.harmonics + 1) if h * fundamental < RATE / 2]
    assert len(allowed) < noise.harmonics, "the test needs a harmonic past Nyquist"
    loud = np.flatnonzero(spectrum > 0.01 * spectrum.max())
    assert all(min(abs(bin_ - hz) for hz in allowed) <= 2 for bin_ in loud)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hum_hz_per_mps": 0.0},
        {"hum_gain": -0.1},
        {"noise_gain": float("nan")},
        {"harmonics": 0},
    ],
)
def test_motor_noise_refuses_impossible_settings(kwargs):
    with pytest.raises(ValueError):
        MotorNoise(Wheels(), np.random.default_rng(0), **kwargs)

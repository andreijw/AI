"""rl_hardware.audio.arecord_microphone: the real microphone, an arecord child process read in frames.

The microphone's own code runs on real pipes: a fake process (:class:`FakeArecord`) hands it the
read ends of two ``os.pipe()`` pairs and the test writes PCM and arecord's messages into the other
ends, on a :class:`~rl_hardware.fake_gpio.VirtualClock` the test advances. A few tests run a real
child process, and one reads the robot's microphone when ``RL_AUDIO_DEVICE`` names it.
"""

import gc
import os
import subprocess
import sys
import threading
import time

import pytest

from rl_hardware.audio.microphone import (
    DEFAULT_FORMAT,
    FRAME_SAMPLES,
    AudioFormat,
    Microphone,
    MicrophoneError,
)
from rl_hardware.fake_gpio import VirtualClock
from tests.helpers import AUDIO_DEVICE_ENV, NEEDS_AUDIO_DEVICE_REASON, needs_audio_device

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="arecord is ALSA's: the backend is Linux only"
)

if sys.platform != "win32":
    from rl_hardware.audio.arecord_microphone import (
        ArecordMicrophone,
        CaptureDevice,
        list_capture_devices,
        parse_capture_devices,
        start_process,
    )
    from rl_hardware.drive import DifferentialDrive, DriveParams
    from rl_hardware.fake_motors import FakeMotorBoard
    from rl_hardware.linux_gpio import MonotonicClock
    from rl_hardware.voice.events import VoiceFault
    from rl_hardware.voice.fake_speech import ScriptedRecognizer
    from rl_hardware.voice.listener import VoiceListener, listen
    from rl_navigation.sim.odometry import WheelOdometry

MS = 1_000_000
PERIOD_NS = 20 * MS
FRAME_BYTES = DEFAULT_FORMAT.bytes_for(FRAME_SAMPLES)
# The microphone shrinks its pipe to one page.
FAKE_PIPE_BYTES = 4096
# arecord 1.2.9's messages in the C locale, as recorded on the Jetson Orin Nano (2026-12-11).
OPEN_ERROR = "ALSA lib confmisc.c:165:(snd_config_get_card) Cannot get card index for 9\n" + (
    "arecord: main:834: audio open error: No such file or directory\n"
)
RATE_WARNING = (
    "Warning: rate is not accurate (requested = 7000Hz, got = 8000Hz)\n"
    "         please, try the plug plugin \n"
)
RECORDING = "Recording raw data 'stdin' : Signed 16 bit Little Endian, Rate 16000 Hz, Mono\n"
READ_ERROR = "arecord: pcm_read:2240: read error: Input/output error\n"


def _pcm(frame_number, samples=FRAME_SAMPLES):
    """``samples`` samples whose bytes say which frame they are."""
    return bytes([frame_number % 256, 0]) * samples


class FakeArecord:
    """A process like arecord's: stdout and stderr are real pipes the test writes.

    ``capture`` queues PCM as ALSA's ring would and writes what the pipe takes, a period at a time;
    ``flush`` writes more as the reader makes room.
    """

    def __init__(self, *, obeys_terminate=True, obeys_kill=True):
        out_read, self._out = os.pipe()
        err_read, self._err = os.pipe()
        os.set_blocking(self._out, False)
        self.stdout = open(out_read, "rb", buffering=0)  # noqa: SIM115 - the microphone closes it
        self.stderr = open(err_read, "rb", buffering=0)  # noqa: SIM115
        self.returncode = None
        self.obeys_terminate = obeys_terminate
        self.obeys_kill = obeys_kill
        self.signals = []
        self.ring = bytearray()

    def capture(self, pcm):
        self.ring += pcm
        self.flush()

    def flush(self):
        while self.ring and self._out is not None:
            try:
                written = os.write(self._out, self.ring[:FRAME_BYTES])
            except BlockingIOError:
                return
            del self.ring[:written]

    def say(self, text):
        os.write(self._err, text.encode())

    def exit(self, code):
        for fd in (self._out, self._err):
            if fd is not None:
                os.close(fd)
        self._out = self._err = None
        self.returncode = code

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("arecord", timeout)
        return self.returncode

    def terminate(self):
        self.signals.append("terminate")
        if self.obeys_terminate and self.returncode is None:
            self.exit(-15)

    def kill(self):
        self.signals.append("kill")
        if self.obeys_kill and self.returncode is None:
            self.exit(-9)


def _arecord_script(path, body):
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


@pytest.fixture
def arecord_path(tmp_path, monkeypatch):
    """A stand-in arecord executable, alone on PATH: the microphone looks it up by name."""
    path = tmp_path / "arecord"
    _arecord_script(path, "exit 0")
    monkeypatch.setenv("PATH", str(tmp_path))
    return str(path)


class Rig:
    """A microphone on a fake arecord and a virtual clock; the fake has captured one period."""

    def __init__(self, clock, fake, **kwargs):
        self.clock = clock
        self.fake = fake
        self.spawned = []
        self.captured = 0
        self.mic = ArecordMicrophone(clock=clock, spawn=self._spawn, **kwargs)

    def _spawn(self, argv, env):
        self.spawned.append((list(argv), dict(env)))
        self.deliver()
        return self.fake

    def deliver(self, frames=1, *, period_ns=PERIOD_NS):
        """Advance the clock and capture ``frames`` periods, one by one."""
        for _ in range(frames):
            self.clock.sleep_ns(period_ns)
            self.fake.capture(_pcm(self.captured))
            self.captured += 1

    def read(self, samples=FRAME_SAMPLES):
        self.fake.flush()
        if DEFAULT_FORMAT.bytes_for(samples) <= FAKE_PIPE_BYTES:
            return self.mic.read(samples)
        # More than the shrunk pipe holds: arecord keeps writing while the read waits.
        done = threading.Event()

        def keep_writing():
            while not done.is_set():
                self.fake.flush()
                time.sleep(0.0002)

        writer = threading.Thread(target=keep_writing)
        writer.start()
        try:
            return self.mic.read(samples)
        finally:
            done.set()
            writer.join()


@pytest.fixture
def make_rig(arecord_path):
    rigs = []

    def make(*, fake=None, clock=None, **kwargs):
        rig = Rig(clock or VirtualClock(), fake or FakeArecord(), **kwargs)
        rigs.append(rig)
        return rig

    yield make
    for rig in rigs:
        rig.mic.close()


# --- The process ----------------------------------------------------------------------------------


def test_arecord_is_spawned_with_an_argument_list_an_absolute_path_and_one_device_argument(
    make_rig, arecord_path
):
    rig = make_rig(device="plughw:2,0", buffer_ns=400 * MS)
    assert isinstance(rig.mic, Microphone)
    assert rig.mic.format == DEFAULT_FORMAT
    [(argv, env)] = rig.spawned
    assert argv == [
        arecord_path,
        "-t",
        "raw",
        "-f",
        "S16_LE",
        "-c",
        "1",
        "-r",
        "16000",
        "--device=plughw:2,0",
        "--buffer-time=400000",
        "--period-time=20000",
    ]
    assert os.path.isabs(argv[0])


def test_arecord_runs_in_the_c_locale_so_its_messages_parse(make_rig, arecord_path):
    rig = make_rig()
    [(argv, env)] = rig.spawned
    assert env["LC_ALL"] == "C"
    assert env["PATH"] == os.path.dirname(arecord_path), "the rest of the environment is kept"


def test_another_rate_is_asked_of_arecord(make_rig):
    rig = make_rig(fmt=AudioFormat(48_000))
    assert "48000" in rig.spawned[0][0]
    assert rig.mic.format == AudioFormat(48_000)


@pytest.mark.parametrize("device", ["-Dhw:0,0", "--help", "", 3, None])
def test_a_device_that_could_pass_as_an_option_is_refused_before_spawning(arecord_path, device):
    def spawn(argv, env):
        raise AssertionError("not spawned")

    with pytest.raises(ValueError, match="device"):
        ArecordMicrophone(device, clock=VirtualClock(), spawn=spawn)


@pytest.mark.parametrize("device", ["file:'|x'", "tee:default,'/tmp/x',raw", "plughw:/tmp/x"])
def test_a_device_name_that_could_run_a_command_or_write_a_file_is_refused(arecord_path, device):
    with pytest.raises(ValueError, match="ALSA device"):
        ArecordMicrophone(device, clock=VirtualClock(), spawn=None)


@pytest.mark.parametrize(
    "setting, value",
    [("buffer_ns", 0), ("buffer_ns", 39 * MS), ("buffer_ns", 0.5e9), ("timeout_ns", 0)],
)
def test_settings_out_of_range_are_refused(arecord_path, setting, value):
    with pytest.raises(ValueError, match=setting):
        ArecordMicrophone(clock=VirtualClock(), spawn=None, **{setting: value})


def test_without_arecord_on_path_the_error_names_alsa_utils(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(MicrophoneError, match="alsa-utils"):
        ArecordMicrophone(clock=VirtualClock())


def test_an_arecord_found_through_a_relative_path_entry_is_refused(tmp_path, monkeypatch):
    _arecord_script(tmp_path / "arecord", "exit 0")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", ".")
    with pytest.raises(MicrophoneError, match="relative"):
        ArecordMicrophone(clock=VirtualClock())
    with pytest.raises(MicrophoneError, match="relative"):
        list_capture_devices()


def test_the_clock_is_a_required_keyword(arecord_path):
    with pytest.raises(TypeError):
        ArecordMicrophone("default")


# --- Opening --------------------------------------------------------------------------------------


def test_a_process_that_exits_before_any_audio_fails_the_open_with_its_message(arecord_path):
    fake = FakeArecord()

    def spawn(argv, env):
        fake.say(OPEN_ERROR)
        fake.exit(1)
        return fake

    with pytest.raises(MicrophoneError, match=r"exit code 1.*audio open error"):
        ArecordMicrophone(clock=VirtualClock(), spawn=spawn)
    assert fake.stdout.closed and fake.stderr.closed


def test_a_device_silent_past_the_timeout_fails_the_open_and_stops_arecord(arecord_path):
    fake = FakeArecord()
    with pytest.raises(MicrophoneError, match="No audio"):
        ArecordMicrophone(clock=VirtualClock(), spawn=lambda argv, env: fake, timeout_ns=50 * MS)
    assert fake.signals == ["terminate"] and fake.returncode is not None
    assert fake.stdout.closed and fake.stderr.closed


def test_a_device_that_records_at_another_rate_is_refused_recommending_plughw(arecord_path):
    fake = FakeArecord()

    def spawn(argv, env):
        fake.say(RATE_WARNING + RECORDING)
        fake.capture(_pcm(0))
        return fake

    with pytest.raises(MicrophoneError, match="plughw") as error:
        ArecordMicrophone("hw:1,0", clock=VirtualClock(), spawn=spawn)
    assert "rate is not accurate (requested = 7000Hz, got = 8000Hz)" in str(error.value)
    assert fake.signals == ["terminate"]


def test_an_endless_line_on_stderr_is_not_kept_whole(make_rig):
    rig = make_rig()
    for _ in range(3):
        rig.fake.say("x" * 5000)
        rig.deliver()
        rig.read()
    rig.fake.exit(1)
    with pytest.raises(MicrophoneError) as raised:
        rig.read(2 * FRAME_SAMPLES)
    assert str(raised.value).count("x") <= 4096 + 1  # "exit code 1" holds one


def test_the_banner_arecord_prints_at_open_is_not_an_error(make_rig):
    fake = FakeArecord()
    fake.say(RECORDING)
    rig = make_rig(fake=fake)
    rig.deliver()
    assert rig.read().dropped == 0


# --- Reading and timestamps -----------------------------------------------------------------------


def test_reads_return_exact_frames_on_contiguous_timestamps_without_drift(make_rig):
    rig = make_rig()
    frames = []
    for _ in range(50):
        frames.append(rig.read())
        rig.deliver()
    for k, frame in enumerate(frames):
        assert frame.pcm == _pcm(k), "each frame's own samples, in order"
        assert (frame.timestamp_ns, frame.end_ns) == (k * PERIOD_NS, (k + 1) * PERIOD_NS)
        assert frame.sample_count == FRAME_SAMPLES and frame.dropped == 0
        assert frame.clock_id == rig.clock.clock_id
    for before, after in zip(frames, frames[1:], strict=False):
        assert after.timestamp_ns == before.end_ns


def test_reads_on_time_follow_the_capture_one_period_at_a_time(make_rig):
    rig = make_rig()
    for k in range(100):
        frame = rig.read()
        assert frame.end_ns == (k + 1) * PERIOD_NS == rig.clock.now_ns()
        rig.deliver()


def test_a_read_returns_exactly_its_samples_across_short_pipe_writes(make_rig):
    rig = make_rig()
    payload = bytes(range(256)) * 5  # 1280 bytes: two frames, written 64 bytes at a time
    rig.read()

    def trickle():
        for start in range(0, len(payload), 64):
            rig.fake.capture(payload[start : start + 64])
            time.sleep(0.001)

    writer = threading.Thread(target=trickle)
    writer.start()
    try:
        first = rig.mic.read(FRAME_SAMPLES)
        second = rig.mic.read(FRAME_SAMPLES)
    finally:
        writer.join()
    assert first.pcm + second.pcm == payload


def test_a_late_reader_gets_earlier_timestamps_not_the_time_it_reads(make_rig):
    rig = make_rig()
    for _ in range(5):
        rig.read()
        rig.deliver()
    rig.deliver(9)  # the reader stalls for 180 ms more: ten periods wait in the pipe and the ring
    stamps = [rig.read().timestamp_ns for _ in range(10)]
    # Within 0.1 ms: the estimate may rise by 200 ppm of the time since the last read.
    assert stamps == pytest.approx([k * PERIOD_NS for k in range(5, 15)], abs=MS // 10), (
        "buffered frames keep their capture times; a frame stamped when read would hide the lag"
    )


def test_a_card_running_100_ppm_slow_is_followed(make_rig):
    """Over 60 s the slow card's samples fall 6 ms behind nominal; the estimate rises with them."""
    rig = make_rig()
    true_end = PERIOD_NS
    for k in range(3000):
        frame = rig.read()
        assert abs(frame.end_ns - true_end) <= MS, f"frame {k} is off by {frame.end_ns - true_end}"
        true_end = (k + 2) * PERIOD_NS * 10_001 // 10_000
        rig.clock.sleep_ns(true_end - rig.clock.now_ns())
        rig.fake.capture(_pcm(k))
    assert true_end - 3001 * PERIOD_NS > 5 * MS, "the drift the estimate had to follow"


def test_a_card_running_fast_is_followed_at_once(make_rig):
    rig = make_rig()
    true_end = PERIOD_NS
    for k in range(3000):
        frame = rig.read()
        assert abs(frame.end_ns - true_end) <= MS, f"frame {k} is off by {frame.end_ns - true_end}"
        true_end = (k + 2) * PERIOD_NS * 9_999 // 10_000
        rig.clock.sleep_ns(true_end - rig.clock.now_ns())
        rig.fake.capture(_pcm(k))


@pytest.mark.parametrize(
    "periods, stall, reads",
    [(1, 3, 15_000), (1, 11, 15_000), (5, 11, 1_000), (10, 28, 500)],
    ids=[
        "60 ms behind, 20 ms frames for 300 s",
        "20 ms frames for 300 s",
        "100 ms frames for 100 s",
        "200 ms frames for 100 s",
    ],
)
@pytest.mark.parametrize("noise", [False, True], ids=["quiet", "scheduling noise"])
def test_a_lasting_backlog_does_not_melt_away(make_rig, monkeypatch, periods, stall, reads, noise):
    """A stall of 60 ms, 200 ms or 540 ms, then a loop at exactly real time: it stays that far
    behind, and the measured lag must stay there. 60 ms behind, the pipe has room when each read
    begins, and the read ahead of it counts as arrived, so the estimate stays true. A start
    estimate that rose by its drift allowance on reads that found audio waiting would shrink it by
    60 ms over 300 s (20 ms over 100 s). After a 100 ms frame read behind, less than a frame but
    more than a period is left waiting: not caught up. A 200 ms frame is larger than the pipe and
    is read in several gulps, each refilled at once, and may leave it empty: but the pipe was full
    when the read began, so not caught up either. The module reads no clock to decide this; the
    scheduling-noise cases (every wait looks 2 ms long, as on a loaded machine) keep it that way,
    failing if a wall-clock test of "the read waited" comes back."""
    if noise:
        ticks = iter(range(0, 1 << 62, 2 * MS))
        monkeypatch.setattr(time, "monotonic_ns", lambda: next(ticks))
    rig = make_rig()
    samples = periods * FRAME_SAMPLES
    rig.deliver(periods - 1)
    rig.read(samples)
    rig.deliver(stall)
    lags = []
    for k in range(reads):
        frame = rig.read(samples)
        rig.deliver(periods)
        if k in (0, reads - 1):
            lags.append(rig.clock.now_ns() - frame.end_ns)
    assert lags[0] >= stall * PERIOD_NS
    assert lags[1] >= lags[0] - MS, f"the lag fell from {lags[0] / MS} to {lags[1] / MS} ms"


def test_the_estimate_rises_at_most_200_ppm(make_rig):
    """A card 1000 ppm slow for 10 s, read on time: its samples fall 10 ms behind nominal, and the
    estimate may follow only 200 ppm of it, so the frames end about 8 ms before the truth."""
    rig = make_rig()
    true_end = PERIOD_NS
    for k in range(500):
        frame = rig.read()
        true_end = (k + 2) * PERIOD_NS * 1_001 // 1_000
        rig.clock.sleep_ns(true_end - rig.clock.now_ns())
        rig.fake.capture(_pcm(k))
    frame = rig.read()
    assert 7 * MS < true_end - frame.end_ns < 9 * MS


# --- Lost audio -----------------------------------------------------------------------------------


def test_an_overrun_arecord_reports_marks_the_next_frame_and_moves_the_timeline_on(make_rig):
    rig = make_rig()
    rig.read()
    rig.fake.say("overrun!!! (at least 12.5 ms long)\n")
    rig.deliver(period_ns=PERIOD_NS + 12_500_000)  # 12.5 ms passed with no audio captured
    before = rig.read()
    assert before.dropped == 200, "12.5 ms at 16 kHz, on the frame read when the line is seen"
    rig.deliver()
    after = rig.read()
    assert after.dropped == 0, "reported once"
    assert after.timestamp_ns == before.end_ns + 12_500_000, (
        "the timeline jumps after the audio that was waiting when the line was seen (that frame "
        "came after the gap, so it looked 12.5 ms older: the safe direction)"
    )


def test_the_overrun_count_is_rounded_up_and_overruns_add_up(make_rig):
    rig = make_rig()
    rig.read()
    rig.fake.say("overrun!!! (at least 1845.165 ms long)\noverrun!!! (at least 0.001 ms long)\n")
    rig.deliver(period_ns=PERIOD_NS + 1_845_166_000)
    assert rig.read().dropped == 29_523 + 1, "ceil(1845.165 * 16) + ceil(0.016)"


def test_an_overrun_without_a_length_still_counts_as_lost_audio(make_rig):
    rig = make_rig()
    rig.fake.say("overrun!!!\n")
    assert rig.read().dropped >= 1


def test_samples_arriving_100_ms_ahead_of_the_timeline_count_as_lost_audio(make_rig):
    """arecord said nothing, but 100 ms more audio arrived than time passed: the timeline is
    broken, so the loop must halt."""
    rig = make_rig()
    for _ in range(5):
        rig.read()
        rig.deliver()
    for frame_number in range(5):  # five more periods with no time passing
        rig.fake.capture(_pcm(frame_number))
    assert rig.read(6 * FRAME_SAMPLES).dropped == 1600, "100 ms at 16 kHz"
    rig.deliver()
    assert rig.read().dropped == 0, "the estimate restarts from the new timeline"


def test_a_20_ms_jitter_ahead_of_the_timeline_is_not_lost_audio(make_rig):
    rig = make_rig()
    for _ in range(5):
        rig.read()
        rig.deliver()
    rig.fake.capture(_pcm(9))  # one period early
    assert rig.read(2 * FRAME_SAMPLES).dropped == 0


def test_audio_written_before_the_overrun_line_keeps_its_capture_times(make_rig):
    """arecord writes the audio it captured before an overrun, then prints the line, then the audio
    after the gap. Frames from before the gap, read ahead or still in the pipe, must not be moved a
    gap later (that would hide how old they are); the first frame read after the line says audio
    was lost."""
    rig = make_rig()
    for _ in range(3):
        rig.read()
        rig.deliver()
    rig.read()
    true_ends = []
    for _ in range(12):  # the reader stalls for twelve periods
        rig.deliver()
        true_ends.append(rig.clock.now_ns())
    assert abs(rig.read().end_ns - true_ends.pop(0)) <= MS // 10, "this read reads ahead"
    rig.fake.flush()  # arecord refills the pipe behind it
    rig.clock.sleep_ns(1000 * MS)  # the ring overruns: 1 s is lost
    rig.fake.say("overrun!!! (at least 1000.000 ms long)\n")
    frames = [rig.mic.read(FRAME_SAMPLES)]  # eleven periods from before the gap are waiting
    for _ in range(2):  # audio after the gap
        rig.deliver()
        true_ends.append(rig.clock.now_ns())
    frames += [rig.read() for _ in range(12)]
    assert frames[0].dropped == 16_000, "the loop halts at once"
    assert [frame.dropped for frame in frames[1:]] == [0] * 12
    for k, frame in enumerate(frames):
        assert abs(frame.end_ns - true_ends[k]) <= MS // 10, f"frame {k} is stamped off its time"
    assert frames[11].timestamp_ns == frames[10].end_ns + 1000 * MS, (
        "the gap after the waiting audio"
    )


def test_an_overrun_reported_before_the_first_read_is_counted(arecord_path):
    """A start-up burst: arecord overran before the open read anything. The first frame says so,
    the audio that was waiting keeps its times, and the timeline jumps after it."""
    clock = VirtualClock()
    fake = FakeArecord()

    def spawn(argv, env):
        clock.sleep_ns(PERIOD_NS)
        fake.capture(_pcm(0))
        fake.say("overrun!!! (at least 100.000 ms long)\n")
        return fake

    with ArecordMicrophone(clock=clock, spawn=spawn) as mic:
        true_ends = [clock.now_ns()]
        clock.sleep_ns(100 * MS)
        for k in range(2):
            clock.sleep_ns(PERIOD_NS)
            fake.capture(_pcm(k + 1))
            true_ends.append(clock.now_ns())
        frames = [mic.read(FRAME_SAMPLES) for _ in range(3)]
    assert [frame.dropped for frame in frames] == [1600, 0, 0]
    for k, frame in enumerate(frames):
        assert abs(frame.end_ns - true_ends[k]) <= MS // 10, f"frame {k} is stamped off its time"


def test_where_the_pipe_cannot_be_measured_frames_until_its_capacity_report_lost_audio(
    make_rig, monkeypatch
):
    import fcntl

    def no_fionread(*args):
        raise OSError("FIONREAD is not supported here")

    rig = make_rig()
    rig.read()
    monkeypatch.setattr(fcntl, "ioctl", no_fionread)
    rig.fake.say("overrun!!! (at least 20.000 ms long)\n")
    rig.deliver(period_ns=2 * PERIOD_NS)
    dropped = []
    for _ in range(12):
        dropped.append(rig.read().dropped)
        rig.deliver()
    assert dropped[0] == 320
    # The shrunk pipe holds 4096 bytes, 6.4 periods: the frames up to there may be from before
    # the gap or after it, and each says audio was lost.
    assert all(count >= 1 for count in dropped[1:6]), dropped
    assert dropped[8:] == [0] * 4, dropped


def test_audio_lost_without_a_message_raises_the_measured_lag(make_rig):
    """100 ms of samples vanish and arecord says nothing: no frame can say so, but the frames after
    look 100 ms older, and stay so for a minute (the estimate may not rise faster than 200 ppm)."""
    rig = make_rig()
    for _ in range(5):
        rig.read()
        rig.deliver()
    rig.clock.sleep_ns(100 * MS)  # time passes, no samples come
    lags = []
    for _ in range(3_000):
        frame = rig.read()
        assert frame.dropped == 0
        lags.append(rig.clock.now_ns() - frame.end_ns)
        rig.deliver()
    assert lags[0] == pytest.approx(100 * MS, abs=MS)
    assert lags[-1] >= 85 * MS, "200 ppm of 60 s is 12 ms"


# --- Failures and closing -------------------------------------------------------------------------


def test_a_process_that_dies_fails_the_read_with_its_exit_code_and_message(make_rig):
    rig = make_rig()
    rig.read()
    rig.fake.say(READ_ERROR)
    rig.fake.exit(1)
    with pytest.raises(MicrophoneError, match=r"exit code 1.*Input/output error"):
        rig.read()


def test_a_device_that_stops_sending_fails_the_read_after_the_timeout(make_rig):
    rig = make_rig(timeout_ns=50 * MS)
    rig.read()
    started = time.monotonic()
    with pytest.raises(MicrophoneError, match="No audio"):
        rig.read()
    assert 0.04 <= time.monotonic() - started < 1.0, "the timeout asked for, 50 ms"


def test_a_read_of_no_samples_is_refused(make_rig):
    with pytest.raises(ValueError, match="sample count"):
        make_rig().read(0)


def test_close_terminates_and_waits_and_is_idempotent(make_rig):
    rig = make_rig()
    rig.mic.close()
    rig.mic.close()
    assert rig.fake.signals == ["terminate"] and rig.fake.returncode == -15
    assert rig.fake.stdout.closed and rig.fake.stderr.closed
    with pytest.raises(MicrophoneError, match="closed"):
        rig.mic.read(FRAME_SAMPLES)


def test_close_kills_a_process_that_ignores_terminate(make_rig):
    rig = make_rig(fake=FakeArecord(obeys_terminate=False))
    rig.mic.close()
    assert rig.fake.signals == ["terminate", "kill"] and rig.fake.returncode == -9


def test_close_gives_up_on_a_process_that_survives_kill_with_a_warning(make_rig):
    rig = make_rig(fake=FakeArecord(obeys_terminate=False, obeys_kill=False))
    with pytest.warns(RuntimeWarning, match="still running"):
        rig.mic.close()
    assert rig.fake.signals == ["terminate", "kill"]
    assert rig.fake.stdout.closed and rig.fake.stderr.closed


def test_a_with_block_closes_on_an_exception(make_rig):
    rig = make_rig()
    with pytest.raises(RuntimeError), rig.mic:
        raise RuntimeError("boom")
    assert rig.fake.returncode == -15


# --- A real child process -------------------------------------------------------------------------

# Writes a period of silence every 20 ms, forever; optionally deaf to SIGTERM.
CHILD = (
    "import signal, sys, time\n"
    "if len(sys.argv) > 1: signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "while True:\n"
    "    sys.stdout.buffer.write(bytes(640)); sys.stdout.buffer.flush(); time.sleep(0.02)\n"
)


def _open_fds():
    return set(os.listdir("/proc/self/fd"))


@pytest.fixture
def real_child(arecord_path):
    """A spawn that starts a real Python child in arecord's place, through the real start_process,
    and the processes it started."""
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("needs /proc to count open files")
    children = []

    def spawn_with(*extra):
        def spawn(argv, env):
            child = start_process([sys.executable, "-c", CHILD, *extra], env)
            children.append(child)
            return child

        return spawn

    return spawn_with, children


def test_a_real_child_is_read_then_closed_leaving_no_process_or_file_open(real_child):
    spawn_with, children = real_child
    fds = _open_fds()
    with ArecordMicrophone(clock=MonotonicClock(), spawn=spawn_with()) as mic:
        frames = [mic.read(FRAME_SAMPLES) for _ in range(3)]
    [child] = children
    assert all(len(frame.pcm) == FRAME_BYTES for frame in frames)
    assert child.poll() is not None, "terminated and reaped: no zombie"
    assert _open_fds() == fds, "both pipes closed"


def test_a_real_child_deaf_to_terminate_is_killed(real_child):
    spawn_with, children = real_child
    mic = ArecordMicrophone(clock=MonotonicClock(), spawn=spawn_with("deaf"))
    mic.read(FRAME_SAMPLES)
    mic.close()
    assert children[0].returncode == -9


def test_a_forgotten_microphone_stops_its_child(real_child):
    spawn_with, children = real_child
    ArecordMicrophone(clock=MonotonicClock(), spawn=spawn_with()).read(FRAME_SAMPLES)
    gc.collect()
    assert children[0].poll() is not None


# --- The listener ---------------------------------------------------------------------------------


@pytest.fixture
def drive():
    drives = []

    def make(clock):
        params = DriveParams(
            max_wheel_speed=0.5,
            max_accel=1000.0,
            watchdog_ns=500 * MS,
            period_ns=PERIOD_NS,
            odometry=WheelOdometry(wheel_base=0.2),
        )
        made = DifferentialDrive.on_board(FakeMotorBoard(clock, channels=2), 0, 1, clock, params)
        drives.append(made)
        return made

    yield make
    for made in drives:
        made.close()


def test_an_overrun_halts_the_drive_through_the_listener(make_rig, drive):
    rig = make_rig()
    posted = []
    halting = drive(rig.clock)
    listener = VoiceListener(halting, rig.clock, post=posted.append)
    listen(rig.mic, ScriptedRecognizer([]), listener)
    assert not halting.halted
    rig.fake.say("overrun!!! (at least 40.000 ms long)\n")
    rig.deliver(period_ns=PERIOD_NS + 40 * MS)
    listen(rig.mic, ScriptedRecognizer([]), listener)
    assert halting.halted
    (fault,) = [event for event in posted if isinstance(event, VoiceFault)]
    assert fault.reason == "audio lost: 640 samples dropped" and fault.halted


class RealTimeArecord(FakeArecord):
    """arecord on a card that captures a period every 20 ms of the clock into a ring of ``ring_ns``,
    written to the pipe as it takes it; a period that finds the ring full is lost and reported as
    arecord reports an overrun."""

    def __init__(self, clock, ring_ns):
        super().__init__()
        self.clock = clock
        self.ring_bytes = DEFAULT_FORMAT.bytes_for(ring_ns * 16_000 // 1_000_000_000)

    def spawn(self, argv, env):
        self.clock.schedule(self.clock.now_ns() + PERIOD_NS, self._tick)
        self.clock.sleep_ns(PERIOD_NS)
        return self

    def _tick(self):
        self.flush()
        if len(self.ring) + FRAME_BYTES > self.ring_bytes:
            self.say("overrun!!! (at least 20.000 ms long)\n")
        else:
            self.capture(bytes(FRAME_BYTES))
        self.clock.schedule(self.clock.now_ns() + PERIOD_NS, self._tick)


def test_a_reader_slower_than_real_time_halts_on_lag_before_any_audio_is_lost(arecord_path, drive):
    """The critical case: a loop at 0.95x real time. Its backlog grows by 1 ms a frame; the frames
    must keep their capture times, so the measured lag grows with it and passes 250 ms (after
    about 4.6 s) well before the 500 ms ring overruns (after about 12 s)."""
    clock = VirtualClock()
    fake = RealTimeArecord(clock, ring_ns=500 * MS)
    mic = ArecordMicrophone(clock=clock, spawn=fake.spawn)
    halting = drive(clock)
    posted = []
    listener = VoiceListener(halting, clock, post=posted.append)
    recognizer = ScriptedRecognizer([], clock=clock, delay_ns=PERIOD_NS * 100 // 95)
    lost_before_halt = []
    try:
        while clock.now_ns() < 30_000 * MS:
            frame = listen(mic, recognizer, listener)
            if not halting.halted and frame.dropped:
                lost_before_halt.append(frame)
    finally:
        mic.close()
    halts = [event for event in posted if isinstance(event, VoiceFault) and event.halted]
    assert halts, "a loop slower than real time must halt"
    assert "behind the microphone" in halts[0].reason, halts[0].reason
    assert 4_000 * MS < halts[0].time_ns < 6_000 * MS
    assert lost_before_halt == []
    assert any(seen.dropped for seen in recognizer.frames), "the ring did overrun later"


# --- Devices --------------------------------------------------------------------------------------

# arecord -l on the Jetson Orin Nano (2026-12-11), first two devices of twenty.
JETSON_LIST = """\
**** List of CAPTURE Hardware Devices ****
card 1: APE [NVIDIA Jetson Orin Nano APE], device 0: fe.admaif@290f000.ADMAIF1 (*) []
  Subdevices: 1/1
  Subdevice #0: subdevice #0
card 1: APE [NVIDIA Jetson Orin Nano APE], device 1: fe.admaif@290f000.ADMAIF2 (*) []
  Subdevices: 1/1
  Subdevice #0: subdevice #0
"""
# A USB microphone's line (a typical one; none was attached when this was written).
USB_LIST = """\
**** List of CAPTURE Hardware Devices ****
card 2: Device [USB PnP Sound Device], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
  Subdevice #0: subdevice #0
"""


def test_the_jetson_capture_list_parses_to_plughw_names():
    devices = parse_capture_devices(JETSON_LIST)
    assert devices == [
        CaptureDevice(1, 0, "NVIDIA Jetson Orin Nano APE", "fe.admaif@290f000.ADMAIF1 (*)"),
        CaptureDevice(1, 1, "NVIDIA Jetson Orin Nano APE", "fe.admaif@290f000.ADMAIF2 (*)"),
    ]
    assert [device.alsa_name for device in devices] == ["plughw:1,0", "plughw:1,1"]


def test_a_usb_microphone_parses_to_its_plughw_name():
    [device] = parse_capture_devices(USB_LIST)
    assert device == CaptureDevice(2, 0, "USB PnP Sound Device", "USB Audio")
    assert device.alsa_name == "plughw:2,0"


def test_no_sound_card_parses_to_no_device():
    assert parse_capture_devices("") == []


def test_listing_runs_arecord_l_in_the_c_locale(arecord_path, tmp_path):
    _arecord_script(
        tmp_path / "arecord",
        f"[ \"$1\" = -l ] && [ \"$LC_ALL\" = C ] && printf '%s' '{USB_LIST}' && exit 0\nexit 3",
    )
    assert [device.alsa_name for device in list_capture_devices()] == ["plughw:2,0"]


def test_a_listing_that_hangs_fails_as_a_microphone_error(arecord_path, tmp_path, monkeypatch):
    import rl_hardware.audio.arecord_microphone as backend

    monkeypatch.setattr(backend, "LIST_TIMEOUT_S", 0.2)
    _arecord_script(tmp_path / "arecord", "exec /bin/sleep 5")
    with pytest.raises(MicrophoneError, match="did not answer"):
        list_capture_devices()


def test_listing_fails_with_arecords_message(arecord_path, tmp_path):
    _arecord_script(tmp_path / "arecord", 'echo "arecord: no soundcards found..." >&2\nexit 1')
    with pytest.raises(MicrophoneError, match="no soundcards found"):
        list_capture_devices()


# --- The robot's microphone (TESTING.md VOICE-2) --------------------------------------------------


def test_ci_has_no_audio_device():
    """CI has no robot: the variable that switches the device test on may not be set there."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        pytest.skip("only asserted on CI")
    assert AUDIO_DEVICE_ENV not in os.environ


def test_the_skip_reason_says_what_to_set():
    assert AUDIO_DEVICE_ENV in NEEDS_AUDIO_DEVICE_REASON


@needs_audio_device
def test_one_second_from_the_robots_microphone_arrives_in_real_time():
    clock = MonotonicClock()
    with ArecordMicrophone(os.environ[AUDIO_DEVICE_ENV], clock=clock) as mic:
        mic.read(FRAME_SAMPLES)  # the stream is running
        started = clock.now_ns()
        frames = [mic.read(FRAME_SAMPLES) for _ in range(50)]
        elapsed = clock.now_ns() - started
    for before, after in zip(frames, frames[1:], strict=False):
        assert after.timestamp_ns - before.end_ns in range(-2 * MS, 2 * MS + 1)
    assert all(frame.dropped == 0 for frame in frames)
    assert elapsed == pytest.approx(1e9, rel=0.05), "50 periods take 1 s of the monotonic clock"
    assert 0 <= clock.now_ns() - frames[-1].end_ns < 100 * MS, "the last frame is recent"

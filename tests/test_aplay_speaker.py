"""rl_hardware.audio.aplay_speaker: the real speaker, an aplay child process per clip.

The speaker's own code runs on a fake process (:class:`FakeAplay`), so these tests run on every
platform: its stdin takes as much as the test lets it, its stderr gives what the test says, and it
ends when the test ends it. Tests that start a real child process need POSIX, and one plays on the
robot's speaker when ``RL_SPEAKER_DEVICE`` names it.
"""

import gc
import os
import subprocess
import sys
import time

import pytest

import rl_hardware.audio.aplay_speaker as backend
from rl_hardware.audio import alsa
from rl_hardware.audio.aplay_speaker import AplaySpeaker, start_player
from rl_hardware.audio.clips import tone_clip
from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat
from rl_hardware.audio.speaker import SoundLog, Speaker, SpeakerError
from rl_hardware.runtime import SoundPlayer
from tests.helpers import NEEDS_SPEAKER_DEVICE_REASON, SPEAKER_DEVICE_ENV, needs_speaker_device
from tests.runtime_helpers import MS, S, clip

APLAY = os.path.abspath("aplay")  # where the fake PATH lookup finds it
PROBE_BYTES = DEFAULT_FORMAT.bytes_for(DEFAULT_FORMAT.sample_rate // 100)  # 10 ms
BUSY = "aplay: main:831: audio open error: Device or resource busy\n"
NO_DEVICE = "aplay: main:831: audio open error: No such file or directory\n"
RATE_WARNING = "Warning: rate is not accurate (requested = 16000Hz, got = 48000Hz)\n"


class FakeStdin:
    def __init__(self):
        self.data = bytearray()
        self.room = None  # bytes the pipe takes before it is full; None for no limit
        self.error = None
        self.closed = False

    def write(self, view):
        assert not self.closed, "written after it was closed"
        if self.error is not None:
            raise self.error
        taken = len(view) if self.room is None else min(self.room, len(view))
        if not taken:
            return None  # a non-blocking raw file's answer to a full pipe
        self.data += bytes(view[:taken])
        if self.room is not None:
            self.room -= taken
        return taken

    def close(self):
        self.closed = True


class FakeStderr:
    def __init__(self):
        self.chunks = []
        self.error = None
        self.closed = False

    def read(self, size=-1):
        assert not self.closed, "read after it was closed"
        if self.error is not None:
            raise self.error
        return self.chunks.pop(0) if self.chunks else None

    def close(self):
        self.closed = True


class FakeAplay:
    """A process like aplay's. ``ends`` is the exit code :meth:`wait` finds (None: it never ends
    by itself); ``dies_on`` names the signals it obeys."""

    def __init__(self, *, ends=None, says="", dies_on=("terminate", "kill")):
        self.stdin = FakeStdin()
        self.stderr = FakeStderr()
        self.stdout = None
        self.returncode = None
        self.ends = ends
        self.dies_on = dies_on
        self.signals = []
        self.waits = []
        self.errors = {}
        if says:
            self.say(says)

    def say(self, text):
        self.stderr.chunks.append(text.encode())

    def exit(self, code):
        self.returncode = code

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.returncode is None:
            self.returncode = self.ends
        if self.returncode is None:
            raise subprocess.TimeoutExpired("aplay", timeout)
        return self.returncode

    def _signal(self, name, code):
        self.signals.append(name)
        if name in self.errors:
            raise self.errors[name]
        if name in self.dies_on and self.returncode is None:
            self.returncode = code

    def terminate(self):
        self._signal("terminate", -15)

    def kill(self):
        self._signal("kill", -9)


class Rig:
    """A speaker on fake processes: ``next`` holds those the coming spawns return."""

    def __init__(self, **kwargs):
        self.next = []
        self.spawned = []
        self.processes = []
        self.probe = kwargs.pop("probe", None) or FakeAplay(ends=0)
        self.next.append(self.probe)
        self.speaker = AplaySpeaker(spawn=self._spawn, **kwargs)

    def _spawn(self, argv, env):
        self.spawned.append((list(argv), dict(env)))
        process = self.next.pop(0) if self.next else FakeAplay()
        if isinstance(process, BaseException):
            raise process
        self.processes.append(process)
        return process

    def play(self, sound=None, **kwargs):
        """Play ``sound`` (1 s by default) on a new fake process, and return the process."""
        process = FakeAplay(**kwargs)
        self.next.append(process)
        self.speaker.play(clip(1.0) if sound is None else sound)
        return process


@pytest.fixture(autouse=True)
def on_path(monkeypatch):
    monkeypatch.setattr(alsa.shutil, "which", lambda name: os.path.abspath(name))


@pytest.fixture
def make_rig():
    rigs = []

    def make(**kwargs):
        rig = Rig(**kwargs)
        rigs.append(rig)
        return rig

    yield make
    for rig in rigs:
        for process in rig.processes:
            process.errors.clear()
            process.dies_on = ("terminate", "kill")
        rig.speaker.close()


# --- Opening --------------------------------------------------------------------------------------


def test_aplay_is_spawned_with_an_argument_list_an_absolute_path_and_one_device_argument(make_rig):
    rig = make_rig(device="plughw:1,0")
    assert isinstance(rig.speaker, Speaker)
    assert rig.speaker.format == DEFAULT_FORMAT and rig.speaker.device == "plughw:1,0"
    [(argv, env)] = rig.spawned
    assert argv == [
        APLAY,
        "-t",
        "raw",
        "-f",
        "S16_LE",
        "-c",
        "1",
        "-r",
        "16000",
        "--device=plughw:1,0",
    ]
    assert env["LC_ALL"] == "C"


def test_the_rate_asked_of_aplay_is_the_formats(make_rig):
    rig = make_rig(fmt=AudioFormat(48_000))
    assert rig.spawned[0][0][7:9] == ["-r", "48000"]


def test_opening_plays_a_short_silence_and_waits_for_aplay_to_end(make_rig):
    rig = make_rig(timeout_ns=3 * S)
    assert bytes(rig.probe.stdin.data) == bytes(PROBE_BYTES) and rig.probe.stdin.closed
    assert rig.probe.waits == [3.0] and rig.probe.stderr.closed
    assert rig.probe.signals == [] and not rig.speaker.poll()


@pytest.mark.parametrize("device", ["", "-D", None, 3])
def test_a_device_that_is_not_a_name_is_refused_before_anything_runs(device):
    with pytest.raises(ValueError, match="ALSA device"):
        AplaySpeaker(device, spawn=lambda argv, env: pytest.fail("spawned"))


@pytest.mark.parametrize(
    "device",
    [
        "file:'|x'",
        "file:/tmp/x",
        "file:x",
        "tee:default,'/tmp/x',raw",
        "tee:default",
        "|sh",
        "null",
        "plughw:'1'",
        'hw:"0"',
        "hw:/dev/x",
        "hw:1 0",
        "hw:",
        "hw:1,",
        "hw:CARD=",
        "hw:{card 0}",
        "plughw:1,0\n",
        "hw:١",  # a digit, but not an ASCII one
        "-hw:0",
    ],
)
def test_a_name_that_is_not_a_plain_alsa_device_is_refused_before_anything_runs(device):
    with pytest.raises(ValueError, match="ALSA device"):
        AplaySpeaker(device, spawn=lambda argv, env: pytest.fail("spawned"))


@pytest.mark.parametrize(
    "device",
    [
        "default",
        "sysdefault",
        "sysdefault:CARD=X",
        "hw:0",
        "hw:1,0,2",
        "plughw:1,0",
        "plughw:CARD=Device,DEV=0",
        "dmix:0,0",
        "dsnoop:CARD=Device_1",
        "front:CARD=Device",
    ],
)
def test_the_names_of_alsas_own_devices_are_taken(make_rig, device):
    assert make_rig(device=device).spawned[0][0][-1] == f"--device={device}"


@pytest.mark.parametrize("timeout_ns", [0, -1, 1.5])
def test_a_timeout_that_is_not_a_positive_whole_number_is_refused(timeout_ns):
    with pytest.raises(ValueError, match="timeout_ns"):
        AplaySpeaker(timeout_ns=timeout_ns, spawn=lambda argv, env: pytest.fail("spawned"))


@pytest.mark.parametrize(
    ("found", "message"),
    [
        (None, r"aplay was not found on PATH: install alsa-utils \(sudo apt install alsa-utils\)"),
        (os.path.join("bin", "aplay"), "relative PATH entry"),
    ],
)
def test_an_aplay_that_is_not_on_path_or_only_relatively_is_refused(monkeypatch, found, message):
    monkeypatch.setattr(alsa.shutil, "which", lambda name: found)
    with pytest.raises(SpeakerError, match=message):
        AplaySpeaker(spawn=lambda argv, env: pytest.fail("spawned"))


@pytest.mark.parametrize("says", [BUSY, NO_DEVICE], ids=["busy", "no device"])
def test_a_device_that_does_not_open_fails_with_aplays_message(says):
    probe = FakeAplay(ends=1, says=says)
    with pytest.raises(SpeakerError, match="exit code 1.*audio open error"):
        AplaySpeaker(spawn=lambda argv, env: probe)
    assert probe.stdin.closed and probe.stderr.closed


def test_a_device_that_never_takes_the_silence_is_given_up_on_and_aplay_stopped():
    probe = FakeAplay()
    with pytest.raises(SpeakerError, match="did not play a short silence within 2 s"):
        AplaySpeaker(spawn=lambda argv, env: probe)
    assert probe.returncode is not None and probe.stderr.closed


def test_a_device_that_never_takes_the_silence_fails_with_what_aplay_said():
    probe = FakeAplay(says=f"ALSA lib: waiting for the card\n{RATE_WARNING}")
    with pytest.raises(SpeakerError, match="within 2 s.*waiting for the card.*rate is not"):
        AplaySpeaker(spawn=lambda argv, env: probe)


def test_an_interrupt_while_opening_stops_aplay():
    probe = FakeAplay()

    def interrupted(timeout=None):
        probe.wait = FakeAplay.wait.__get__(probe)
        raise KeyboardInterrupt

    probe.wait = interrupted
    with pytest.raises(KeyboardInterrupt):
        AplaySpeaker(spawn=lambda argv, env: probe)
    assert probe.signals == ["terminate"]


def test_an_aplay_that_cannot_be_started_is_a_speaker_error():
    def vanished(argv, env):
        raise FileNotFoundError("gone")

    with pytest.raises(SpeakerError, match="could not be run.*gone"):
        AplaySpeaker(spawn=vanished)


def test_a_rate_the_device_cannot_play_is_refused_at_open():
    probe = FakeAplay(ends=0, says=RATE_WARNING)
    with pytest.raises(SpeakerError, match="plughw"):
        AplaySpeaker("hw:1,0", spawn=lambda argv, env: probe)


# --- Playing --------------------------------------------------------------------------------------


def test_a_clip_is_written_whole_and_plays_until_aplay_has_ended(make_rig):
    rig = make_rig()
    sound = tone_clip(DEFAULT_FORMAT, (440.0, 0.2))
    process = rig.play(sound)
    assert bytes(process.stdin.data) == sound.pcm and process.stdin.closed
    assert rig.speaker.poll(), "stdin closed, aplay still draining the card"
    assert rig.speaker.poll()
    process.exit(0)
    assert not rig.speaker.poll()
    assert process.stderr.closed and process.signals == []
    assert not rig.speaker.poll()


def test_what_the_pipe_does_not_take_is_written_by_later_polls(make_rig):
    rig = make_rig()
    sound = tone_clip(DEFAULT_FORMAT, (440.0, 0.1))
    process = FakeAplay()
    process.stdin.room = 1000
    rig.next.append(process)
    rig.speaker.play(sound)
    assert len(process.stdin.data) == 1000 and not process.stdin.closed
    assert rig.speaker.poll()  # still full
    assert len(process.stdin.data) == 1000
    process.stdin.room = 500
    assert rig.speaker.poll()
    assert len(process.stdin.data) == 1500 and not process.stdin.closed
    process.stdin.room = None
    assert rig.speaker.poll()
    assert bytes(process.stdin.data) == sound.pcm and process.stdin.closed


def test_a_new_clip_cuts_the_one_playing(make_rig):
    rig = make_rig()
    first = rig.play()
    second = rig.play()
    assert first.signals == ["kill"] and first.stderr.closed and first.stdin.closed
    assert second.signals == [] and rig.speaker.poll()


def test_stop_kills_at_once_and_waits_only_briefly(make_rig):
    rig = make_rig()
    process = FakeAplay()
    process.stdin.room = 10
    rig.next.append(process)
    rig.speaker.play(clip(1.0))
    rig.speaker.stop()
    assert process.signals == ["kill"] and process.waits == [0.02]
    assert process.stdin.closed and process.stderr.closed
    assert not rig.speaker.poll()
    rig.speaker.stop()
    assert process.signals == ["kill"]


def test_stop_with_nothing_playing_does_nothing(make_rig):
    rig = make_rig()
    rig.speaker.stop()
    assert rig.probe.signals == []


def test_a_child_that_has_not_died_yet_counts_as_playing_until_it_is_reaped(make_rig):
    rig = make_rig()
    process = rig.play(dies_on=())
    rig.speaker.stop()  # returns: a cut never waits out a child
    assert process.waits == [0.02]
    assert rig.speaker.poll() and rig.speaker.poll()
    process.exit(-9)
    assert not rig.speaker.poll()


def test_a_child_not_yet_reaped_does_not_hide_the_next_clips_end_or_failure(make_rig):
    rig = make_rig()
    stuck = rig.play(dies_on=())
    second = rig.play()
    second.exit(0)
    assert not rig.speaker.poll(), "the second clip has ended, whatever the first does"
    assert rig.speaker.poll(), "the first is still there"
    third = rig.play()
    third.exit(1)
    with pytest.raises(SpeakerError, match="exit code 1"):
        rig.speaker.poll()
    stuck.exit(-9)
    assert not rig.speaker.poll()


def test_processes_that_do_not_end_are_not_piled_up(make_rig):
    rig = make_rig()
    stuck = [rig.play(dies_on=()) for _ in range(4)]
    with pytest.raises(SpeakerError, match="aplay processes are not ending"):
        rig.play()
    assert len(rig.spawned) == 5, "the probe and four: no fifth was started"
    stuck[0].exit(-9)
    rig.next.clear()
    rig.play()
    assert len(rig.spawned) == 6


def test_an_endless_line_on_stderr_is_not_kept_whole(make_rig):
    rig = make_rig()
    process = rig.play()
    for _ in range(3):
        process.say("x" * 5000)
        assert rig.speaker.poll()
    process.exit(1)
    with pytest.raises(SpeakerError) as raised:
        rig.speaker.poll()
    assert str(raised.value).count("x") == 4096 + 1  # "exit code 1" holds one


def test_a_clip_in_another_format_is_refused_and_the_one_playing_goes_on(make_rig):
    rig = make_rig()
    process = rig.play()
    with pytest.raises(ValueError, match="16000 Hz"):
        rig.speaker.play(clip(1.0, AudioFormat(48_000)))
    assert process.signals == [] and len(rig.spawned) == 2


# --- Failures -------------------------------------------------------------------------------------


def test_a_broken_pipe_is_a_speaker_error_with_aplays_message(make_rig):
    rig = make_rig()
    process = FakeAplay(says=BUSY)
    process.stdin.error = BrokenPipeError("epipe")
    rig.next.append(process)
    with pytest.raises(SpeakerError, match="Device or resource busy"):
        rig.speaker.play(clip(1.0))
    assert process.signals == ["kill"] and process.stderr.closed
    assert not rig.speaker.poll()


def test_aplay_ending_with_an_error_is_reported_once_with_its_last_words(make_rig):
    rig = make_rig()
    process = rig.play()
    process.say("aplay: pcm_write:2127: write error: Input/out")
    assert rig.speaker.poll()
    process.say("put error\n")
    assert rig.speaker.poll()
    process.say("unplugged")  # no newline: aplay ended mid-line
    process.exit(1)
    with pytest.raises(SpeakerError, match="write error: Input/output error . unplugged"):
        rig.speaker.poll()
    assert process.stderr.closed and not rig.speaker.poll()


def test_a_failure_with_no_message_says_so(make_rig):
    rig = make_rig()
    rig.play().exit(1)
    with pytest.raises(SpeakerError, match="exit code 1.: no message"):
        rig.speaker.poll()


def test_aplay_ending_before_it_was_given_the_whole_clip_is_an_error(make_rig):
    rig = make_rig()
    process = FakeAplay()
    process.stdin.room = 10
    rig.next.append(process)
    rig.speaker.play(clip(1.0))
    process.exit(0)
    with pytest.raises(SpeakerError, match="exit code 0"):
        rig.speaker.poll()


def test_a_rate_warning_during_a_clip_is_refused_and_the_clip_cut(make_rig):
    rig = make_rig()
    process = rig.play(says=RATE_WARNING)
    with pytest.raises(SpeakerError, match="plughw"):
        rig.speaker.poll()
    assert process.signals == ["kill"]


@pytest.mark.parametrize("stream", ["stdin", "stderr"])
def test_an_os_error_on_a_pipe_is_a_speaker_error(make_rig, stream):
    rig = make_rig()
    process = FakeAplay()
    process.stdin.room = 10
    rig.next.append(process)
    rig.speaker.play(clip(1.0))
    pipes = {"stdin": process.stdin, "stderr": process.stderr}
    pipes[stream].error = OSError("broken")
    process.stdin.room = None
    with pytest.raises(SpeakerError, match="broken"):
        rig.speaker.poll()
    assert process.signals == ["kill"]


def test_an_aplay_that_vanished_is_a_speaker_error_at_play(make_rig):
    rig = make_rig()
    rig.next.append(FileNotFoundError("gone"))
    with pytest.raises(SpeakerError, match="gone"):
        rig.speaker.play(clip(1.0))
    assert not rig.speaker.poll()


def test_a_kill_that_fails_is_a_speaker_error_and_the_child_is_fed_no_more(make_rig):
    rig = make_rig()
    process = FakeAplay()
    process.stdin.room = 10
    rig.next.append(process)
    rig.speaker.play(clip(1.0))
    process.errors["kill"] = PermissionError("not yours")
    with pytest.raises(SpeakerError, match="not yours"):
        rig.speaker.stop()
    assert process.stdin.closed and process.stderr.closed
    assert rig.speaker.poll(), "it may still be playing"
    assert len(process.stdin.data) == 10
    process.exit(0)
    assert not rig.speaker.poll()


def test_a_kill_that_fails_after_a_failure_is_noted_on_it(make_rig):
    rig = make_rig()
    process = rig.play()
    process.errors["kill"] = PermissionError("not yours")
    process.say(RATE_WARNING)
    with pytest.raises(SpeakerError, match="plughw") as raised:
        rig.speaker.poll()
    [note] = raised.value.__notes__
    assert "not yours" in note


# --- The gate ------------------------------------------------------------------------------------


def test_the_players_log_stays_open_while_a_cut_child_is_not_reaped(make_rig):
    rig = make_rig()
    log = SoundLog(tail_ns=500 * MS)
    player = SoundPlayer(rig.speaker, log)
    process = FakeAplay(dies_on=())
    rig.next.append(process)
    player.start(clip(1.0), 0)
    player.stop(100 * MS)
    player.tick(200 * MS)
    player.tick(2 * S)
    assert log.covers(2 * S)
    process.exit(-9)
    player.tick(3 * S)
    assert log.covers(3 * S + 500 * MS) and not log.covers(3 * S + 500 * MS + 1)


# --- Closing --------------------------------------------------------------------------------------


def test_close_terminates_and_reaps_and_is_idempotent(make_rig):
    rig = make_rig()
    process = rig.play()
    rig.speaker.close()
    rig.speaker.close()
    assert process.signals == ["terminate"] and process.stderr.closed
    for call in (rig.speaker.poll, lambda: rig.speaker.play(clip(1.0))):
        with pytest.raises(SpeakerError, match="closed"):
            call()
    rig.speaker.stop()
    assert len(rig.spawned) == 2


def test_close_also_ends_a_child_a_cut_left_behind(make_rig):
    rig = make_rig()
    stuck = rig.play(dies_on=())
    second = rig.play()
    stuck.dies_on = ("kill",)
    rig.speaker.close()
    assert stuck.signals == ["kill", "terminate", "kill"] and second.signals == ["terminate"]


def test_close_gives_up_on_a_child_that_survives_kill_with_a_warning(make_rig):
    rig = make_rig()
    process = rig.play(dies_on=())
    with pytest.warns(RuntimeWarning, match="aplay is still running 2 s after SIGKILL"):
        rig.speaker.close()
    assert process.signals == ["terminate", "kill"] and process.stderr.closed


def test_a_close_that_cannot_signal_one_child_still_ends_the_others(make_rig):
    rig = make_rig()
    first = rig.play(dies_on=())
    second = rig.play()
    first.errors["terminate"] = PermissionError("not yours")
    with pytest.raises(SpeakerError, match="not yours"):
        rig.speaker.close()
    assert second.signals == ["terminate"]


def test_a_with_block_closes_on_an_exception(make_rig):
    rig = make_rig()
    with pytest.raises(RuntimeError), rig.speaker:
        process = rig.play()
        raise RuntimeError("boom")
    assert process.signals == ["terminate"]


def test_a_forgotten_speaker_stops_its_child():
    processes = [FakeAplay(ends=0), FakeAplay()]
    spawning = iter(processes)
    AplaySpeaker(spawn=lambda argv, env: next(spawning)).play(clip(1.0))
    gc.collect()
    assert processes[1].signals == ["terminate"]


# --- The default spawn and a real child ------------------------------------------------------------


def test_the_default_spawn_runs_no_shell_and_does_not_block_on_its_pipes(monkeypatch):
    seen = {}
    blocking = []

    class Stream:
        def __init__(self, fd):
            self.fd = fd

        def fileno(self):
            return self.fd

    class Process:
        stdin, stderr = Stream(7), Stream(9)

    def popen(argv, **kwargs):
        seen.update(kwargs, argv=argv)
        return Process()

    monkeypatch.setattr(backend.subprocess, "Popen", popen)
    monkeypatch.setattr(backend.os, "set_blocking", lambda fd, value: blocking.append((fd, value)))
    start_player((APLAY, "-t"), {"LC_ALL": "C"})
    assert seen == {
        "argv": [APLAY, "-t"],
        "stdin": subprocess.PIPE,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "env": {"LC_ALL": "C"},
        "bufsize": 0,
    }
    assert blocking == [(7, False), (9, False)]


def test_a_child_whose_pipes_cannot_be_set_up_is_killed_and_closed(monkeypatch):
    process = FakeAplay(ends=-9)
    process.stdin.fileno = lambda: 7
    process.stderr.fileno = lambda: 9

    def refused(fd, value):
        raise OSError("no such pipe")

    monkeypatch.setattr(backend.subprocess, "Popen", lambda argv, **kwargs: process)
    monkeypatch.setattr(backend.os, "set_blocking", refused)
    with pytest.raises(SpeakerError, match="no such pipe"):
        AplaySpeaker()
    assert process.signals == ["kill"] and process.returncode == -9 and process.waits == [0.02]
    assert process.stdin.closed and process.stderr.closed


def _open_fds():
    return set(os.listdir("/proc/self/fd"))


# Reads stdin to its end, slowly enough for the pipe to fill, then says how much it got and fails.
CHILD = (
    "import sys, time\n"
    "time.sleep(0.2)\n"
    "got = len(sys.stdin.buffer.read())\n"
    "sys.stderr.write(f'got {got}\\n')\n"
    "sys.exit(int(sys.argv[1]))\n"
)


def _real_spawn(children, *extra):
    def spawn(argv, env):
        child = start_player([sys.executable, "-c", CHILD, *extra], env)
        children.append(child)
        return child

    return spawn


def _poll_to_the_end(speaker):
    deadline = time.monotonic() + 30
    while speaker.poll():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.mark.skipif(sys.platform == "win32", reason="aplay's pipes are POSIX ones")
def test_a_real_child_is_fed_a_clip_larger_than_its_pipe_and_reaped():
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("needs /proc to count open files")
    children = []
    fds = _open_fds()
    with AplaySpeaker(spawn=_real_spawn(children, "0"), timeout_ns=30 * S) as speaker:
        speaker.play(clip(10.0))  # 320 kB: more than a pipe holds
        assert speaker.poll()
        _poll_to_the_end(speaker)
    assert [child.returncode for child in children] == [0, 0]
    assert _open_fds() == fds, "every pipe closed"


@pytest.mark.skipif(sys.platform == "win32", reason="aplay's pipes are POSIX ones")
def test_a_real_child_that_fails_is_reported_with_its_message_and_one_cut_is_reaped():
    children = []
    speaker = AplaySpeaker(spawn=_real_spawn(children, "0"), timeout_ns=30 * S)
    with speaker:
        speaker.play(clip(10.0))
        speaker.stop()
        _poll_to_the_end(speaker)
        assert children[-1].returncode == -9
    with pytest.raises(SpeakerError, match="got 320"):
        AplaySpeaker(spawn=_real_spawn(children, "3"), timeout_ns=30 * S)


# --- The robot's speaker (TESTING.md AUD-1) --------------------------------------------------------


def test_ci_has_no_speaker_device():
    """CI has no robot: the variable that switches the device test on may not be set there."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        pytest.skip("only asserted on CI")
    assert SPEAKER_DEVICE_ENV not in os.environ


def test_the_skip_reason_says_what_to_set():
    assert SPEAKER_DEVICE_ENV in NEEDS_SPEAKER_DEVICE_REASON


@needs_speaker_device
def test_a_half_second_tone_plays_on_the_robots_speaker_in_about_real_time():
    with AplaySpeaker(os.environ[SPEAKER_DEVICE_ENV]) as speaker:
        started = time.monotonic()
        speaker.play(tone_clip(speaker.format, (880.0, 0.5)))
        _poll_to_the_end(speaker)
        assert 0.45 <= time.monotonic() - started <= 1.5

"""rl_hardware.voice.cli: `devices`, `transcribe` and the `listen` dry run, with fake recognisers and
microphones in CI, and over the recorded clips where RL_VOICE_CLIPS and RL_VOSK_MODEL name them.

The dry runs run on a virtual clock, the listener in the runner's wait (``listen_in_the_wait``);
those of the listener's own thread in real time, on ``PauseSkippingClock``.
"""

import io
import re
import time
from pathlib import Path

import numpy as np
import pytest

from rl_hardware.audio.arecord_microphone import CaptureDevice
from rl_hardware.audio.microphone import MicrophoneError
from rl_hardware.audio.pcm import samples, tone
from rl_hardware.audio.virtual_microphone import MotorNoise
from rl_hardware.audio.wav import write_wav
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.voice import cli
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.intents import Direction, Lights, Move, Resume, Stop
from rl_hardware.voice.settings import VoiceSettings
from rl_hardware.voice.speech import Transcript
from rl_hardware.voice.vosk_recognizer import open_vosk
from tests.helpers import (
    VOSK_MODEL_ENV,
    needs_voice_clips,
    needs_vosk_model,
    voice_clips_dir,
    vosk_model_dir,
)
from tests.voice_doubles import ClockMicrophone, PauseSkippingClock, listen_in_the_wait

MS = 1_000_000
S = 1_000_000_000
DRIVE_TOML = """
[drive]
max_wheel_speed = 0.4
max_accel = 1.0
watchdog_ms = 200
period_ms = 20

[odometry]
wheel_base = 0.2

[motorplate]
left_channel = 2
right_channel = 3
"""


@pytest.fixture
def drive_config(tmp_path):
    path = tmp_path / "robot.toml"
    path.write_text(DRIVE_TOML)
    return path


@pytest.fixture
def model(tmp_path, monkeypatch):
    path = tmp_path / "model"
    monkeypatch.setenv(VOSK_MODEL_ENV, str(path))
    return path


def run(argv, **deps):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(argv, out=out, err=err, **deps)
    return code, out.getvalue(), err.getvalue()


class ClipScripts:
    """A recogniser that hears one script per clip: transcribe resets it before each."""

    def __init__(self, scripts, *, keep_pcm=False):
        self.scripts = list(scripts)
        self.keep_pcm = keep_pcm
        self.heard = []  # one ScriptedRecognizer per clip
        self.settings = None

    def __call__(self, model_dir, settings):
        self.model_dir, self.settings = model_dir, settings
        return self

    def reset(self):
        self.heard.append(ScriptedRecognizer(self.scripts.pop(0), keep_pcm=self.keep_pcm))

    def accept(self, frame):
        return self.heard[-1].accept(frame)

    def finish(self):
        return []


# --- devices ------------------------------------------------------------------------------------


def test_devices_lists_the_capture_devices_by_their_plughw_names():
    devices = [CaptureDevice(2, 0, "USB PnP Sound Device", "USB Audio")]
    code, out, _ = run(["devices"], list_devices=lambda: devices)
    assert code == 0
    assert "plughw:2,0" in out and "USB PnP Sound Device" in out


def test_devices_reports_arecords_failure():
    def fail():
        raise MicrophoneError("arecord was not found on PATH: install alsa-utils")

    code, _, err = run(["devices"], list_devices=fail)
    assert code == 1 and "alsa-utils" in err


def test_devices_says_when_there_is_none():
    code, out, _ = run(["devices"], list_devices=list)
    assert code == 0 and "no capture device" in out


# --- transcribe ---------------------------------------------------------------------------------


def clip(directory, name, seconds=1.0, rate=16_000):
    path = Path(directory) / name
    write_wav(path, np.zeros(round(seconds * rate), dtype=np.float32), rate)
    return path


def test_each_clip_says_what_was_heard_and_what_it_means(tmp_path, model):
    forward = clip(tmp_path, "robot_forward__01.wav")
    heard = Transcript("robot forward", 0.9, True, 1700 * MS, 1000 * MS)
    recognizer = ClipScripts([[heard]])
    code, out, _ = run(["transcribe", str(forward)], open_recognizer=recognizer)
    assert code == 0, out
    assert recognizer.model_dir == model, "the model from RL_VOSK_MODEL"
    assert "robot_forward__01.wav" in out
    assert '"robot forward"' in out and "move forward" in out
    assert "0.70 s after the speech ended" in out


def test_the_summary_scores_clips_by_their_names(tmp_path, model):
    paths = [
        clip(tmp_path, "robot_forward__01.wav"),
        clip(tmp_path, "robot_lights_on__01.wav"),
        clip(tmp_path, "stop__01.wav"),
        clip(tmp_path, "unknown__01.wav"),
        clip(tmp_path, "motors_0.2.wav"),
    ]
    scripts = [
        [Transcript("robot forward", 0.9, True, 1700 * MS, 1000 * MS)],
        [Transcript("robot lights on", 0.4, True, 1700 * MS, 1000 * MS)],  # not confident
        [
            Transcript("stop", None, False, 900 * MS),
            Transcript("stop", 1.0, True, 1600 * MS, 800 * MS),
        ],
        [
            Transcript("halt", None, False, 700 * MS),  # a stop where none was said
            Transcript("robot left", 0.9, True, 1500 * MS, 900 * MS),  # a false accept
        ],
        [Transcript("halt", None, False, 800 * MS)],  # noise heard as a stop, not scored
    ]
    code, out, _ = run(["transcribe", *map(str, paths)], open_recognizer=ClipScripts(scripts))
    assert code == 0
    assert "Commands recognised: 2 of 3" in out
    assert "False accepts: 1" in out
    assert "Stops heard where none was said: 1" in out, "only the scored clips count"
    assert "Not scored (no __ in the name): 1" in out
    assert "Stops heard in unscored clips: 1" in out
    assert "median 0.75 s, max 0.80 s" in out, "speech end to final, over the recognised clips"


def test_a_clip_expects_the_intent_its_name_spells():
    settings = VoiceSettings()
    assert cli.expected_intent(Path("robot_turn_left__03.wav"), settings) == (
        True,
        Move(Direction.LEFT),
    )
    assert cli.expected_intent(Path("robot_lights_off__1.wav"), settings) == (True, Lights(False))
    assert cli.expected_intent(Path("robot_resume__1.wav"), settings) == (True, Resume())
    assert cli.expected_intent(Path("halt__02.wav"), settings) == (True, Stop())
    assert cli.expected_intent(Path("unknown__07.wav"), settings) == (True, None)
    assert cli.expected_intent(Path("motors_rest.wav"), settings) == (False, None)


def test_an_utterance_that_never_endpointed_is_heard_at_the_clips_end(tmp_path, model):
    class Unended(ClipScripts):
        def finish(self):
            return [Transcript("[unk]", 1.0, True, 2500 * MS, 1100 * MS)]

    path = clip(tmp_path, "unknown__01.wav")
    code, out, _ = run(["transcribe", str(path)], open_recognizer=Unended([[]]))
    assert code == 0
    assert '2.50 s  final   "[unk]" conf 1.00  -> nothing  1.40 s after the speech ended' in out


def test_noise_is_mixed_into_every_clip(tmp_path, model):
    speech = clip(tmp_path, "robot_forward__01.wav")
    noise = tmp_path / "motors_0.2.wav"
    write_wav(noise, tone(440.0, 5.0, 48_000, amplitude=0.25), 48_000)  # resampled to 16 kHz
    recognizer = ClipScripts([[]], keep_pcm=True)
    code, _, _ = run(["transcribe", "--noise", str(noise), str(speech)], open_recognizer=recognizer)
    assert code == 0
    peaks = [int(np.abs(samples(pcm)).max()) for pcm in recognizer.heard[0].pcm]
    assert min(peaks) > 0.2 * 32768, "the silent clip carries the noise in every frame"
    seconds = len(peaks) * 0.02
    assert seconds == pytest.approx(1.0 + cli.PAD_NS / S, abs=0.021), "the clip and the pad"


def test_the_settings_reach_the_recogniser(tmp_path, model):
    recognizer = ClipScripts([[]])
    argv = ["transcribe", "--wake-word", "hey rover", "--stop-word", "whoa"]
    argv += ["--min-confidence", "0.8", str(clip(tmp_path, "a.wav"))]
    assert run(argv, open_recognizer=recognizer)[0] == 0
    assert recognizer.settings == VoiceSettings(
        wake_word="hey rover", stop_words=frozenset({"whoa"}), min_confidence=0.8
    )


def test_settings_voice_would_refuse_are_a_usage_error(tmp_path, model):
    with pytest.raises(SystemExit) as error:
        run(["transcribe", "--stop-word", "back", str(clip(tmp_path, "a.wav"))])
    assert error.value.code == 2


def test_without_a_model_the_command_says_where_to_name_one(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(VOSK_MODEL_ENV, raising=False)
    with pytest.raises(SystemExit) as error:
        cli.main(["transcribe", str(clip(tmp_path, "a.wav"))])
    assert error.value.code == 2
    assert VOSK_MODEL_ENV in capsys.readouterr().err


def test_a_model_that_cannot_be_opened_is_reported(tmp_path, model):
    code, _, err = run(["transcribe", str(clip(tmp_path, "a.wav"))], open_recognizer=open_vosk)
    assert code == 1 and "no Vosk model's directory" in err


def test_a_clip_that_cannot_be_read_is_reported(tmp_path, model):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a wav")
    code, _, err = run(["transcribe", str(bad)], open_recognizer=ClipScripts([[]]))
    assert code == 1 and "bad.wav" in err


# --- listen, the dry run -------------------------------------------------------------------------


class Microphones:
    """Opens ClockMicrophones on the run's clock; ``drop_at`` frames into the first, an overrun, and
    ``drops`` frames into every one. The reads in ``paced`` also take a real frame's time, so the
    drive's thread ticks."""

    def __init__(self, drop_at=None, fail_at=None, interrupt_at=None, paced=(), drops=()):
        self.opened = []
        self.drop_at, self.fail_at, self.interrupt_at = drop_at, fail_at, interrupt_at
        self.paced, self.drops = paced, drops

    def __call__(self, args, clock):
        outer = self
        reads = 0

        class Mic(ClockMicrophone):
            def read(self, n):
                nonlocal reads
                reads += 1
                if reads in outer.paced:
                    time.sleep(0.025)
                if (len(outer.opened) == 1 and reads == outer.drop_at) or reads in outer.drops:
                    self.lose(4000)
                if reads == outer.fail_at:
                    raise MicrophoneError("arecord exited (code 1): device unplugged")
                if reads == outer.interrupt_at:
                    raise KeyboardInterrupt
                return super().read(n)

        mic = Mic(clock)
        self.opened.append(mic)
        return mic


def listen(argv, script=(), mics=None, clock=None, start_listening=None):
    """``listen`` on a virtual clock with the listener in the runner's wait, or, given another
    clock, on the listener's own thread; ``start_listening`` replaces either."""
    clock = clock or VirtualClock()
    mics = mics or Microphones()
    waits = {"start_listening": listen_in_the_wait} if isinstance(clock, VirtualClock) else {}
    if start_listening is not None:
        waits = {"start_listening": start_listening}
    order = []

    class Recognizer(ScriptedRecognizer):
        def reset(self):
            order.append("reset")

    recognizer = Recognizer(script)

    def open_recognizer(model_dir, settings):
        order.append("model")
        return recognizer

    def open_microphone(args, clock):
        order.append("microphone")
        return mics(args, clock)

    code, out, err = run(
        ["listen", *argv],
        open_recognizer=open_recognizer,
        open_microphone=open_microphone,
        clock=clock,
        **waits,
    )
    return code, out, err, mics, order


def test_a_dry_run_prints_what_voice_did_and_the_boards_duties(drive_config, model):
    script = [
        Transcript("robot forward", 0.9, True, 500 * MS, 300 * MS),
        Transcript("stop", None, False, 1500 * MS),
    ]
    code, out, err, mics, order = listen(
        ["--drive-config", str(drive_config), "--seconds", "2"], script
    )
    assert code == 0, err
    assert order == ["model", "microphone"], "the model loads before the microphone starts"
    assert out.splitlines()[0].startswith("DRY RUN: no motor is driven")
    lines = [line for line in out.splitlines() if " move " in line or " halt " in line]
    move, halt = lines
    assert "forward for 3 s" in move and "0.20 s after the speech ended" in move
    assert "stop heard" in halt and "left +0.00 right +0.00" in halt, "a halt zeroes at once"
    assert all(mic.closed for mic in mics.opened)


def test_a_dry_run_prints_the_arbiters_decisions_and_its_ticks(drive_config, model):
    clock = VirtualClock()
    clock.sleep_ns(7 * S)  # lines are timed from the run's start, not the clock's
    script = [
        Transcript("robot forward", 0.9, True, 7 * S + 500 * MS),
        Transcript("stop", None, False, 7 * S + 1500 * MS),
    ]
    argv = ["--drive-config", str(drive_config), "--seconds", "2"]
    code, out, err, _, _ = listen(argv, script, clock=clock)
    assert code == 0, err
    assert [line for line in out.splitlines() if " s  voice " in line] == [
        "   0.50 s  voice drive accepted: took the drive",
        "   1.50 s  voice stop accepted: halted",
        "   1.50 s  voice drive ended: stopped by voice",
    ], "timed from the start, as voice's lines; voice's own halt comes with its stop"
    assert out.splitlines()[-1] == "40 ticks of 50 ms: the longest 0.0 ms, 0 overran", (
        "virtual time: a tick takes none"
    )


def test_a_stop_heard_again_while_halted_prints_its_delay_after_the_speech(drive_config, model):
    script = [
        Transcript("stop", None, False, 500 * MS),  # the partial halts
        Transcript("stop", 0.95, True, 1360 * MS, 500 * MS),  # its final, while voice's stop holds
    ]
    code, out, err, _, _ = listen(["--drive-config", str(drive_config), "--seconds", "2"], script)
    assert code == 0, err
    halts = [line for line in out.splitlines() if " halt " in line]
    assert [line.split("  |")[0] for line in halts] == [
        '   0.50 s  halt      stop heard  ("stop")',
        '   1.36 s  halt      stop heard again: already halted  ("stop" conf 0.95)'
        "  0.86 s after the speech ended",
    ], "the final's line is how a stop's delay after the speech is read (VOICE-4)"
    assert halts[1].endswith("| left +0.00 right +0.00, light off")


def test_a_failure_while_voices_stop_holds_prints_its_halt_once(drive_config, model):
    """The listener failing while voice's stop holds is no new halt for voice, but it is printed:
    on the robot it is how a stall or lost audio while halted is seen (one line a run of them)."""
    # 0.5 s into each microphone: a run of two failures, voice's stop holding.
    mics = Microphones(drops=(25,))
    script = [Transcript("stop", 0.9, True, 200 * MS, 100 * MS)]
    code, out, err, _, _ = listen(
        ["--drive-config", str(drive_config), "--seconds", "2"], script, mics=mics
    )
    assert code == 0, err
    halts = [line.split("  |")[0] for line in out.splitlines() if " halt " in line]
    assert len(halts) == 2 and "stop heard" in halts[0], halts
    assert halts[1].endswith("halt      audio lost: 4000 samples dropped: already halted"), halts
    assert out.count("audio lost") == 1, "the second loss came before voice recovered: one run"


def test_a_listener_that_does_not_end_is_a_failure(drive_config, model):
    class Stuck:
        def __init__(self, listening):
            self.listening = listening
            self.alive, self.error = True, None

        def stop(self):
            self.listening.stop()  # the fake microphones close; the real thread would not
            return False

    def start_stuck(mic, recognizer, listener, reopen, clock):
        waiting, listening = listen_in_the_wait(mic, recognizer, listener, reopen, clock)
        return waiting, Stuck(listening)

    argv = ["--drive-config", str(drive_config), "--seconds", "1"]
    code, out, err, _, _ = listen(argv, start_listening=start_stuck)
    assert code == 1, "a thread left in the recogniser, its microphone open, is no clean exit"
    assert "the listener did not end: it is stuck, its microphone still open" in out


def test_a_dry_run_has_a_light_to_switch(drive_config, model):
    script = [
        Transcript("robot lights on", 0.9, True, 300 * MS),
        Transcript("robot lights off", 0.9, True, 700 * MS),
    ]
    code, out, _, _, _ = listen(["--drive-config", str(drive_config), "--seconds", "1"], script)
    assert code == 0
    on, off = [line for line in out.splitlines() if " lights " in line]
    assert "lights on" in on and "light on" in on.split("|")[1]
    assert "light off" in off.split("|")[1]


def test_listen_needs_the_robots_drive_settings(model):
    with pytest.raises(SystemExit) as error:
        run(["listen"], open_recognizer=pytest.fail, open_microphone=pytest.fail)
    assert error.value.code == 2


def test_a_watchdog_under_two_ticks_is_a_usage_error(tmp_path, model, capsys):
    """The runner commands the drive every 50 ms: a shorter watchdog would stop it between two."""
    path = tmp_path / "robot.toml"
    path.write_text(DRIVE_TOML.replace("watchdog_ms = 200", "watchdog_ms = 99"))
    with pytest.raises(SystemExit) as error:
        run(["listen", "--drive-config", str(path)], open_recognizer=pytest.fail)
    assert error.value.code == 2
    assert "at least 100 ms" in capsys.readouterr().err


def test_drive_settings_that_cannot_be_read_are_a_usage_error(tmp_path, model):
    bad = tmp_path / "robot.toml"
    bad.write_text("[drive]\n")
    with pytest.raises(SystemExit) as error:
        run(["listen", "--drive-config", str(bad)], open_recognizer=pytest.fail)
    assert error.value.code == 2


def _duties(line):
    """The (left, right) duties a line of ``listen`` prints, or None."""
    found = re.search(r"left ([-+]\d+\.\d+) right ([-+]\d+\.\d+)", line)
    return None if found is None else (float(found[1]), float(found[2]))


def test_after_lost_audio_the_microphone_is_reopened(drive_config, model):
    """arecord under-reports an overrun, so the frames after it look older than they are until the
    estimate catches up: a new microphone starts a fresh estimate. The drive is already halted."""
    mics = Microphones(drop_at=40, paced=range(30, 40))  # 0.8 s in, the drive running
    script = [Transcript("robot forward", 0.9, True, 100 * MS)]
    code, out, _, _, order = listen(
        ["--drive-config", str(drive_config), "--seconds", "2"], script, mics=mics
    )
    assert code == 0
    assert order == ["model", "microphone", "microphone", "reset"], "the cut utterance is dropped"
    assert len(mics.opened) == 2 and mics.opened[0].closed and mics.opened[1].closed
    lines = out.splitlines()
    halt = next(i for i, line in enumerate(lines) if "audio lost: 4000 samples dropped" in line)
    reopened = next(i for i, line in enumerate(lines) if "microphone reopened" in line)
    assert " halt " in lines[halt] and halt < reopened, "halted before the new microphone"
    assert any(d != (0.0, 0.0) for d in map(_duties, lines[:halt]) if d), "it was driving"
    assert _duties(lines[reopened]) == (0.0, 0.0)
    after = [d for d in map(_duties, lines[reopened:]) if d is not None]
    assert after and all(d == (0.0, 0.0) for d in after), "nothing drives after the reopen"


def test_wav_clips_are_not_replayed_after_lost_audio(drive_config, model, tmp_path):
    """Only arecord is reopened: a new virtual microphone would play the clips again."""
    speech = tmp_path / "beep.wav"
    write_wav(speech, tone(1000.0, 0.5, 16_000, amplitude=0.5), 16_000)
    mics = Microphones(drop_at=10)
    code, out, _, _, order = listen(
        ["--drive-config", str(drive_config), "--wav", str(speech), "--seconds", "1"], mics=mics
    )
    assert code == 0
    assert "audio lost: 4000 samples dropped" in out
    assert order == ["model", "microphone"] and "microphone reopened" not in out


@pytest.mark.parametrize("clock", [VirtualClock, PauseSkippingClock], ids=["wait", "thread"])
def test_an_interrupt_exits_130_and_closes_the_microphone(drive_config, model, clock):
    mics = Microphones(interrupt_at=5)
    code, _, _, _, _ = listen(["--drive-config", str(drive_config)], mics=mics, clock=clock())
    assert code == cli.INTERRUPTED == 130
    assert mics.opened[0].closed


def test_a_microphone_failure_on_the_listeners_thread_ends_the_run_after_its_halt(
    drive_config, model
):
    """Voice alone: the listener dying ends the run, which then reports its error, as the old loop
    did (the maintainer's decision, 2026-12-23)."""
    mics = Microphones(fail_at=5)
    started = time.monotonic()
    code, out, err, _, _ = listen(
        ["--drive-config", str(drive_config), "--seconds", "20"],
        mics=mics,
        clock=PauseSkippingClock(),
    )
    assert time.monotonic() - started < 5, "it ended with the listener, not at --seconds"
    assert code == 1 and "device unplugged" in err
    lines = out.splitlines()
    halt = next(i for i, line in enumerate(lines) if " halt " in line)
    assert "error: MicrophoneError" in lines[halt]
    ended = next(i for i, line in enumerate(lines) if "voice not listening:" in line)
    assert halt < ended and "device unplugged" in lines[ended], "both drained before the end"
    assert re.fullmatch(r"\d+ ticks of 50 ms: the longest \d+\.\d ms, \d+ overran", lines[-1])
    assert mics.opened[0].closed


def test_a_device_and_wav_clips_are_alternatives(drive_config, model, tmp_path):
    with pytest.raises(SystemExit) as error:
        run(
            ["listen", "--drive-config", str(drive_config), "--device", "plughw:2,0", "--wav", "a"],
            open_recognizer=pytest.fail,
        )
    assert error.value.code == 2


def test_listen_plays_wav_clips_through_the_virtual_microphone(drive_config, model, tmp_path):
    speech = tmp_path / "beep.wav"
    write_wav(speech, tone(1000.0, 0.5, 16_000, amplitude=0.5), 16_000)
    recognizer = ScriptedRecognizer([], keep_pcm=True)
    code, out, _ = run(
        ["listen", "--drive-config", str(drive_config), "--wav", str(speech)],
        open_recognizer=lambda model_dir, settings: recognizer,
        clock=VirtualClock(),
        start_listening=listen_in_the_wait,
    )
    assert code == 0
    loud = [i for i, pcm in enumerate(recognizer.pcm) if np.abs(samples(pcm)).max() > 8000]
    assert loud[0] == 0 and loud[-1] == 24, "the clip's 0.5 s, from the start"
    assert len(recognizer.pcm) == round((0.5 * S + cli.PAD_NS) / (20 * MS)), (
        "then the pad, then the end"
    )


def test_the_default_microphone_is_arecord_on_the_named_device(monkeypatch, drive_config):
    opened = []

    class Arecord(ClockMicrophone):
        def __init__(self, device, *, clock):
            opened.append(device)
            super().__init__(clock)

    monkeypatch.setattr(cli, "ArecordMicrophone", Arecord)
    args = cli.parser().parse_args(["listen", "--drive-config", "x", "--device", "plughw:2,0"])
    cli.open_microphone(args, VirtualClock())
    assert opened == ["plughw:2,0"]


# --- The recorded clips (TESTING.md VOICE-3) ------------------------------------------------------

CLIPS = sorted(Path(voice_clips_dir() or ".").glob("*__*.wav")) if voice_clips_dir() else []


@pytest.fixture(scope="module")
def real_recognizer():
    return open_vosk(Path(vosk_model_dir() or ""))


@needs_voice_clips
@needs_vosk_model
@pytest.mark.parametrize("motors", [False, True], ids=["quiet", "motor_noise"])
@pytest.mark.parametrize("path", CLIPS, ids=lambda p: p.name)
def test_each_recorded_clip_means_what_it_says(real_recognizer, path, motors):
    """The roadmap's acceptance: quiet, each command clip maps to its intent and unknown speech to
    none (no move, lights or resume). With the motors' noise (placeholder gains, 0.2 m/s) a command
    may be missed, which VOICE-3 measures, but nothing is ever acted on as another command."""
    settings = VoiceSettings()
    noise = None
    if motors:
        noise = MotorNoise(lambda: (0.2, 0.2), np.random.default_rng(0))
    _, expected = cli.expected_intent(path, settings)
    run_ = cli.transcribe_clip(real_recognizer, path, noise_source=noise)
    acted = {settings.intent_of(t) for t in run_.transcripts} - {None}
    heard = [t.text for t in run_.transcripts]
    assert acted <= {expected, Stop()}, f"{path.name}: heard {heard}, acted on as {acted}"
    if expected is not None and not motors:
        assert expected in acted, f"{path.name}: heard {heard}"

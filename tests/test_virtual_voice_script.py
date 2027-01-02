"""The virtual robot's voice scripts and voice's parts for ``--voice``, without MuJoCo: the script's
format and refusals, the tick a phrase acts on, the note for a script that ends on a stop, the
arbiter's source order, voice's lines before the arbiter's, the captions, and voice heard on a
virtual clock (docs/usage.md, Voice on the virtual robot's command line)."""

import io
from types import SimpleNamespace

import pytest

from rl_hardware.audio.fake_speaker import FakeSpeaker
from rl_hardware.audio.microphone import DEFAULT_FORMAT
from rl_hardware.audio.speaker import Clip
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.runtime import HardwareBundle, Inbox, Outputs, RunParams, Sensors, run_virtual
from rl_hardware.runtime.arbiter import ArbiterStep, Priority, decision_line
from rl_hardware.virtual import cli, launch
from rl_hardware.virtual.cli import ArbiterLines, arbitrated_sources
from rl_hardware.virtual.voice import (
    DEFAULT_CONFIDENCE,
    Phrase,
    Speaking,
    VoiceLines,
    acting_tick_ns,
    ends_on_a_stop,
    parse_voice_script,
    play_captions,
    speaking,
)
from rl_hardware.voice.events import Heard
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.intents import Direction, Move
from rl_hardware.voice.listener import OWN_SOUND
from rl_hardware.voice.source import VoiceSource
from rl_hardware.voice.speech import Transcript
from tests.runtime_helpers import RecordingLight, SpyDrive
from tests.virtual_helpers import must_not_run, nothing_may_run

MS = 1_000_000
TICK_NS = 100 * MS  # the virtual command line's tick


# --- The script ------------------------------------------------------------------------------


def test_a_voice_script_gives_each_phrase_at_its_time_with_its_caption():
    phrases = parse_voice_script(
        "# a comment line\n"
        "\n"
        "0.5  robot lights on\n"
        "1    robot forward   # drive off\n"
        "2.5  stop @0.3 @partial\n"
        "7.5  robot forward @0.4\n"
    )
    assert phrases == [
        Phrase(
            Transcript("robot lights on", DEFAULT_CONFIDENCE, True, 500 * MS), '"robot lights on"'
        ),
        Phrase(Transcript("robot forward", 0.9, True, 1000 * MS), "drive off"),
        Phrase(Transcript("stop", 0.3, False, 2500 * MS), '"stop"'),
        Phrase(Transcript("robot forward", 0.4, True, 7500 * MS), '"robot forward"'),
    ]
    assert DEFAULT_CONFIDENCE == 0.9


@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("soon robot forward", "line 2: not a time: 'soon'."),
        ("-1 robot forward", "line 2: negative time, -1 s."),
        ("inf robot forward", "line 2: not a time: 'inf'."),
        ("0.5 robot forward", "line 2: 0.5 s is earlier than the line before (1 s)."),
        ("2", "line 2: no phrase after the time."),
        ("2 @0.5", "line 2: no phrase before the options."),
        ("2 robot forward @1.5", "line 2: a confidence is from 0 to 1, not '@1.5'."),
        (
            "2 robot forward @loud",
            "line 2: unknown option '@loud' (a confidence such as @0.8, or @partial).",
        ),
        (
            "2 robot @partial forward",
            "line 2: 'forward' after an option: the options come after the phrase.",
        ),
        ("2 robot forward @0.5 @0.8", "line 2: a second confidence, '@0.8'."),
        ("2 robot forward @partial @0.5 @partial", "line 2: @partial twice."),
    ],
)
def test_each_malformed_voice_line_is_refused_with_its_number(line, error):
    with pytest.raises(ValueError) as refused:
        parse_voice_script(f"1 robot resume\n{line}\n")
    assert str(refused.value) == error


# --- When a phrase acts, and a script that ends on a stop ------------------------------------


@pytest.mark.parametrize(
    ("said_ms", "acted_ms"),
    [(1000, 1000), (1050, 1100), (5030, 5100), (0, 100), (980, 1000), (1001, 1100)],
)
def test_a_phrase_acts_on_the_tick_after_the_frame_that_holds_it(said_ms, acted_ms):
    assert acting_tick_ns(said_ms * MS, TICK_NS) == acted_ms * MS


def phrases(text):
    return parse_voice_script(text)


def test_a_script_ending_on_a_stop_says_when():
    assert ends_on_a_stop(phrases("1 robot forward\n5 stop\n"), TICK_NS) == 5000 * MS


def test_a_stop_and_then_a_resume_does_not_end_on_a_stop():
    assert ends_on_a_stop(phrases("5 stop\n6 robot resume\n7 robot forward\n"), TICK_NS) is None


def test_a_resume_in_the_stops_tick_does_not_lift_it():
    # Heard at 5.04 and 5.08 s, both acted on at the 5.10 s tick: the stop in the tick wins.
    assert ends_on_a_stop(phrases("5.03 stop\n5.07 robot resume\n"), TICK_NS) == 5030 * MS


def test_an_unconfident_resume_does_not_lift_a_stop_and_an_unsure_partial_stop_holds():
    script = "2.5 stop @0.3 @partial\n3 robot resume @0.4\n"
    assert ends_on_a_stop(phrases(script), TICK_NS) == 2500 * MS


def test_a_script_without_a_stop_does_not_end_on_one():
    assert ends_on_a_stop(phrases("1 robot forward\n"), TICK_NS) is None
    assert ends_on_a_stop([], TICK_NS) is None


# --- The command line's refusals (before a robot is built) -----------------------------------


@pytest.fixture
def voice_file(tmp_path):
    def write(text, name="say.voice"):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    return write


@pytest.fixture(autouse=True)
def no_robot(monkeypatch):
    """Nothing here builds a virtual robot: an argument a refusal let through fails at once."""
    nothing_may_run(monkeypatch)


def refused(capsys, argv):
    with pytest.raises(SystemExit) as stopped:
        cli.main(argv)
    assert stopped.value.code == 2
    return capsys.readouterr().err


def test_voice_is_refused_with_check_model(capsys, voice_file):
    err = refused(capsys, ["--check-model", "--voice", voice_file("1 robot forward\n")])
    assert "--check-model runs nothing: drop --voice." in err


def test_a_phrase_after_the_run_is_refused(capsys, voice_file):
    path = voice_file("1 robot forward\n3 stop\n")
    err = refused(capsys, ["--headless", "--seconds", "2", "--voice", path])
    assert f"{path}: a phrase at 3 s, after the 2 s run." in err


def test_a_phrase_acted_on_after_the_runs_last_tick_is_refused(capsys, voice_file):
    # A 6 s run's last tick is at 5.9 s: the tail to 6 s hears nothing.
    last_tick = voice_file("1 robot forward\n5.9 stop\n", "last_tick.voice")
    with pytest.raises(AssertionError, match="a run started"):  # past every refusal
        cli.main(["--headless", "--seconds", "6", "--voice", last_tick])
    capsys.readouterr()
    one_frame_later = voice_file("1 robot forward\n5.92 stop\n")
    err = refused(capsys, ["--headless", "--seconds", "6", "--voice", one_frame_later])
    assert (
        f"{one_frame_later}: a phrase at 5.92 s is acted on at 6 s, after the run's last tick at "
        "5.9 s." in err
    )
    demo = refused(capsys, ["--demo", "--voice", voice_file("19.45 robot forward\n")])
    assert "after the run's last tick at 19.4 s." in demo, "--demo's 19.5 s"


def test_a_malformed_voice_script_is_refused_with_its_line(capsys, voice_file):
    path = voice_file("1 robot forward @2\n")
    err = refused(capsys, ["--headless", "--seconds", "2", "--voice", path])
    assert f"{path}: line 1: a confidence is from 0 to 1, not '@2'." in err


def test_a_voice_script_that_cannot_be_read_or_is_not_utf8_is_refused(capsys, tmp_path):
    missing = tmp_path / "none.voice"
    err = refused(capsys, ["--headless", "--seconds", "2", "--voice", str(missing)])
    assert f"--voice {missing}: " in err
    latin = tmp_path / "latin.voice"
    latin.write_bytes("1 robot café\n".encode("latin-1"))
    err = refused(capsys, ["--headless", "--seconds", "2", "--voice", str(latin)])
    assert f"--voice {latin}: not UTF-8 text." in err


@pytest.mark.parametrize(
    ("task", "flag"),
    [(["--explore"], "--explore"), (["--map", "m.npz", "--go-to", "dock"], "--map")],
)
def test_a_headless_task_with_voice_needs_seconds(capsys, voice_file, task, flag):
    err = refused(capsys, [*task, "--headless", "--voice", voice_file("1 stop\n")])
    assert (
        f"--headless {flag} --voice needs --seconds: a voice script can leave voice's stop holding."
        in err
    )


# --- The arbiter's sources and voice's lines -------------------------------------------------


class Asks:
    """A source that asks for ``command`` every tick."""

    def __init__(self, command):
        self.command = command

    def step(self, now_ns, sensors):
        return Outputs(command=self.command)


def test_voice_comes_after_the_keys_and_before_the_task():
    keys, voice, task = Asks((0.1, 0.0)), Asks((0.2, 0.0)), Asks((0.3, 0.0))
    sources = arbitrated_sources(keys, voice, {"explore": (Priority.AUTONOMY, task)})
    assert list(sources.items()) == [
        ("keys", (Priority.USER, keys)),
        ("voice", (Priority.USER, voice)),
        ("explore", (Priority.AUTONOMY, task)),
    ]
    step = ArbiterStep(sources)
    assert step.step(0, Sensors()).command == (0.2, 0.0), "voice wins a tie with the keys"
    lines = [decision_line(d) for d in step.arbiter.decisions()]
    assert "   0.00 s  voice drive accepted: took the drive" in lines


def test_without_voice_the_keys_come_before_the_task():
    keys, task = Asks((0.1, 0.0)), Asks((0.3, 0.0))
    sources = arbitrated_sources(keys, None, {"go_to": (Priority.AUTONOMY, task)})
    assert list(sources) == ["keys", "go_to"]


@pytest.mark.parametrize("name", ["keys", "voice"])
def test_a_source_may_not_take_the_keys_or_voices_name(name):
    with pytest.raises(ValueError, match=f"'{name}'"):
        arbitrated_sources(Asks(None), None, {name: (Priority.AUTONOMY, Asks(None))})


def test_a_voice_run_refuses_an_inbox_other_than_voices(monkeypatch):
    monkeypatch.setattr(launch, "run_virtual", must_not_run)
    robot = SimpleNamespace(params=SimpleNamespace(max_wheel_speed=0.4), clock=VirtualClock())
    hardware = SimpleNamespace(bundle=SimpleNamespace(lights={}), robot=robot)
    voice = Speaking(VoiceSource(), None, ScriptedRecognizer([]), Inbox())  # no world: never run
    with pytest.raises(ValueError, match="Voice posts to its own inbox"):
        cli.run_arbitrated(hardware, 1.0, inbox=Inbox(), voice=voice)


def test_voices_lines_come_before_the_arbiters_on_their_tick():
    source = VoiceSource()
    arbitrated = ArbiterStep({"voice": (Priority.USER, source)})
    out = io.StringIO()
    step = ArbiterLines(VoiceLines(arbitrated, source, out), arbitrated.arbiter, out)
    forward = Transcript("robot forward", 0.9, True, 960 * MS)
    step.step(1000 * MS, Sensors(events=(Heard(960 * MS, forward, Move(Direction.FORWARD)),)))
    assert out.getvalue().splitlines() == [
        '   0.96 s  move      forward for 3 s  ("robot forward" conf 0.90)',
        "   1.00 s  voice drive accepted: took the drive",
    ]


def test_each_phrase_sets_the_caption_at_its_time():
    clock = VirtualClock()
    clock.sleep_ns(200 * MS)  # the run starts at 0.2 s: the times are from there
    shown = []
    play_captions(
        clock,
        phrases("0.5 robot forward\n1 stop # halt\n"),
        lambda c: shown.append((clock.now_ns(), c)),
    )
    clock.sleep_ns(2000 * MS)
    assert shown == [(700 * MS, '"robot forward"'), (1200 * MS, "halt")]


# --- Voice heard on a virtual clock ----------------------------------------------------------


class Robot:
    """A robot that is only a virtual clock and a spy drive whose halts carry their time."""

    def __init__(self):
        self.clock = VirtualClock()
        self.drive = TimedHalts(self.clock)
        self.closed = False

    def advance(self, duration_ns):
        self.clock.sleep_ns(duration_ns)

    def close(self):
        self.closed = True


class TimedHalts(SpyDrive):
    def __init__(self, clock):
        super().__init__()
        self.clock = clock
        self.halted_at = []

    def halt(self):
        self.halted_at.append(self.clock.now_ns())
        return super().halt()


def run_voice(robot, said, seconds=2.0, lights=None, **kwargs):
    inbox = Inbox()
    voice = speaking(robot, inbox, said, **kwargs)
    step = ArbiterStep({"voice": (Priority.USER, voice.source)})
    run_virtual(
        step,
        HardwareBundle(drive=robot.drive, lights=lights or {}),
        voice.world,
        RunParams(),
        inbox=inbox,
        max_ns=round(seconds * 1e9),
    )
    return voice, [decision_line(d) for d in step.arbiter.decisions()]


def test_speaking_hears_the_script_from_the_runs_start_and_a_stop_halts_within_its_frame():
    robot = Robot()
    robot.clock.sleep_ns(1000 * MS)  # the run starts at 1 s: the script's times are from there
    said = [t.transcript for t in phrases("0.5 robot forward\n1.03 stop\n")]
    voice, lines = run_voice(robot, said)
    assert [(e.time_ns, e.action.value, e.reason) for e in voice.source.events] == [
        (1500 * MS, "move", "forward for 3 s"),
        (2040 * MS, "halt", "stop heard"),
    ]
    assert robot.drive.halted_at[0] == 2040 * MS, "the listener halts in the frame, not at a tick"
    assert lines == [
        "   1.50 s  voice drive accepted: took the drive",
        "   2.10 s  voice stop accepted: halted",
        "   2.10 s  voice drive ended: stopped by voice",
    ]
    assert voice.recognizer.frames == [], "a long run keeps no frames"


def test_speaking_takes_its_recogniser_and_light():
    robot = Robot()
    said = [Transcript("robot lights on", 0.9, True, 300 * MS)]
    recognizer = ScriptedRecognizer(said)
    light = RecordingLight(robot.clock)
    voice, _ = run_voice(
        robot, (), recognizer=recognizer, light="status", lights={"status": light}, seconds=0.5
    )
    # Ticks at 0 to 0.4 s, each wait but the last hearing five 20 ms frames.
    assert voice.recognizer is recognizer and len(recognizer.frames) == 20
    assert [(e.action.value, e.reason) for e in voice.source.events] == [("lights", "on")]
    assert light.writes[0] == (300 * MS, True), "lit at the tick at 0.3 s"


class Fails:
    def __init__(self, error):
        self.error = error

    def __call__(self):
        raise self.error


def test_an_error_in_the_world_during_a_microphone_read_closes_the_robot_and_ends_the_run():
    robot = Robot()
    robot.clock.schedule(310 * MS, Fails(OSError("No space left on device")))
    with pytest.raises(OSError, match="No space left"):
        run_voice(robot, [Transcript("robot forward", 0.9, True, 100 * MS)])
    assert robot.closed, "closed as VirtualRobot.advance closes it"
    assert robot.drive.halted_at and robot.drive.halted_at[0] == 310 * MS, (
        "the listener's failure halted the drive at the read"
    )


# --- The robot's own sounds -------------------------------------------------------------------


class Chimes:
    """A step that plays a one second clip on the tick at 1 s."""

    def step(self, now_ns, sensors):
        if now_ns != 1000 * MS:
            return Outputs()
        return Outputs(sound=Clip(bytes(32_000), DEFAULT_FORMAT))


def test_speaking_ignores_commands_during_the_robots_sound_and_its_tail_and_obeys_after():
    """The sound plays from 1 s to 2 s, and its tail lasts to 2.5 s."""
    robot = Robot()
    bundle = HardwareBundle(drive=robot.drive, speaker=FakeSpeaker(robot.clock))
    inbox = Inbox()
    said = [
        t.transcript for t in phrases("1.5 robot forward\n2.3 robot forward\n3 robot forward\n")
    ]
    voice = speaking(robot, inbox, said, own_sound=bundle.sound_log.covers)
    step = ArbiterStep(
        {"chime": (Priority.AUTONOMY, Chimes()), "voice": (Priority.USER, voice.source)}
    )
    run_virtual(step, bundle, voice.world, inbox=inbox, max_ns=3500 * MS)
    assert [(e.time_ns, e.action.value, e.reason) for e in voice.source.events] == [
        (1500 * MS, "ignore", OWN_SOUND),
        (2300 * MS, "ignore", OWN_SOUND),
        (3000 * MS, "move", "forward for 3 s"),
    ]
    assert robot.drive.halted_at == [3400 * MS], "only the run's end halts, as its last tick ends"


def test_speaking_halts_on_a_stop_heard_during_the_robots_own_sound():
    robot = Robot()
    bundle = HardwareBundle(drive=robot.drive, speaker=FakeSpeaker(robot.clock))
    inbox = Inbox()
    voice = speaking(
        robot,
        inbox,
        [t.transcript for t in phrases("1.5 stop\n")],
        own_sound=bundle.sound_log.covers,
    )
    step = ArbiterStep(
        {"chime": (Priority.AUTONOMY, Chimes()), "voice": (Priority.USER, voice.source)}
    )
    run_virtual(step, bundle, voice.world, inbox=inbox, max_ns=2000 * MS)
    assert robot.drive.halted_at[0] == 1500 * MS


def test_speaking_times_a_scripts_speech_end_from_the_runs_start_too():
    robot = Robot()
    robot.clock.sleep_ns(1000 * MS)
    asked = []

    def own_sound(time_ns):
        asked.append(time_ns)
        return False

    said = [
        Transcript("robot forward", 0.9, True, 500 * MS, 300 * MS),
        Transcript("robot back", 0.9, True, 600 * MS),
    ]
    run_voice(robot, said, own_sound=own_sound, seconds=1.0)
    assert asked == [1300 * MS, 1600 * MS]

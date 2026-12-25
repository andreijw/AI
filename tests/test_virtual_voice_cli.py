"""python -m rl_hardware.virtual --voice: phrases heard at set times through voice's listener
and step, beside the keys and the task, on one robot (docs/usage.md, Voice on the virtual robot's
command line; TESTING.md VR-12). What runs without MuJoCo is in
tests/test_virtual_voice_script.py."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from rl_hardware.virtual import cli, recording
from rl_hardware.virtual import voice as voice_module
from rl_hardware.virtual.hardware import SimHardware
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from tests.helpers import needs_mujoco, needs_video
from tests.test_virtual_teleop import built, raise_, viewer  # noqa: F401  (fixtures)
from tests.virtual_helpers import MS, TEST_MODEL

pytestmark = needs_mujoco

REPO_ROOT = Path(__file__).resolve().parent.parent

SONAR_LINE = re.compile(r" *\d+\.\d\d s  \w+ \d+\.\d\d m")

# VR-12's scripts (docs/usage.md shows the same).
SHARE_VOICE = """\
0.5  robot lights on
1    robot forward
2.5  robot turn left
5    stop
5.5  robot forward
6    robot resume
6.5  robot back
7.5  robot forward @0.4
9    robot forward
11   robot lights off
"""
SHARE_KEYS = """\
5.3  resume       # Home: refused, voice's stop holds
7    forward*2    # the keys take the drive from voice
8    back*2       # and let go: voice's lease is forfeited
"""
SHARE_LINES = [
    '   0.50 s  lights    on  ("robot lights on" conf 0.90)',
    '   1.00 s  move      forward for 3 s  ("robot forward" conf 0.90)',
    "   1.00 s  voice drive accepted: took the drive",
    '   2.50 s  move      left for 2 s  ("robot turn left" conf 0.90)',
    "   4.50 s  lease_end lease over",
    "   4.50 s  voice drive ended: stopped sending",
    '   5.00 s  halt      stop heard  ("stop" conf 0.90)',
    "   5.00 s  voice stop accepted: halted",
    "   5.30 s  keys resume refused: held by voice (user)",
    '   5.50 s  ignore    halted: say "robot resume" first  ("robot forward" conf 0.90)',
    '   6.00 s  resume    asked  ("robot resume" conf 0.90)',
    "   6.00 s  voice resume accepted: resumed",
    '   6.50 s  move      back for 3 s  ("robot back" conf 0.90)',
    "   6.50 s  voice drive accepted: took the drive",
    "   7.00 s  voice drive ended: taken by keys",
    "   7.00 s  keys drive accepted: took the drive from voice",
    "   7.00 s  voice drive refused: forfeited to keys: a new command takes it back",
    '   7.50 s  ignore    not confident enough  ("robot forward" conf 0.40)',
    "   8.00 s  keys drive ended: stopped sending",
    '   9.00 s  move      forward for 3 s  ("robot forward" conf 0.90)',
    "   9.00 s  voice drive accepted: took the drive",
    '  11.00 s  lights    off  ("robot lights off" conf 0.90)',
]
EXPLORE_VOICE = "2 robot turn left\n8 stop\n9 robot resume\n12 robot turn left\n"
EXPLORE_KEYS = "8.5 resume\n12.5 forward\n13 back\n"
EXPLORE_LINES = [
    "   0.00 s  explore drive accepted: took the drive",
    '   2.00 s  move      left for 2 s  ("robot turn left" conf 0.90)',
    "   2.00 s  explore drive ended: taken by voice",
    "   2.00 s  voice drive accepted: took the drive from explore",
    "   2.00 s  explore drive refused: voice (user) holds the drive",
    "   4.00 s  lease_end lease over",
    "   4.00 s  voice drive ended: stopped sending",
    "   4.00 s  explore drive accepted: took the drive",
    '   8.00 s  halt      stop heard  ("stop" conf 0.90)',
    "   8.00 s  voice stop accepted: halted",
    "   8.00 s  explore drive ended: stopped by voice",
    "   8.50 s  keys resume refused: held by voice (user)",
    '   9.00 s  resume    asked  ("robot resume" conf 0.90)',
    "   9.00 s  voice resume accepted: resumed",
    "   9.10 s  explore drive accepted: took the drive",
    '  12.00 s  move      left for 2 s  ("robot turn left" conf 0.90)',
    "  12.00 s  explore drive ended: taken by voice",
    "  12.00 s  voice drive accepted: took the drive from explore",
    "  12.00 s  explore drive refused: voice (user) holds the drive",
    "  12.50 s  voice drive ended: taken by keys",
    "  12.50 s  keys drive accepted: took the drive from voice",
    "  12.50 s  voice drive refused: forfeited to keys: a new command takes it back",
    "  12.50 s  explore drive refused: keys (user) holds the drive",
    "  13.00 s  keys drive ended: stopped sending",
    "  13.00 s  explore drive accepted: took the drive",
    "  14.00 s  lease_end lease over",
]


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def lines(out):
    """The output without its sonar lines."""
    return [line for line in out.splitlines() if not SONAR_LINE.match(line)]


class Frames:
    """A :class:`ScriptedRecognizer` for ``speaking`` that counts the frames it was given."""

    given = 0

    def __init__(self, monkeypatch):
        counts = self

        class Counting(ScriptedRecognizer):
            def accept(self, frame):
                counts.given += 1
                return super().accept(frame)

        monkeypatch.setattr(voice_module, "ScriptedRecognizer", Counting)


@pytest.mark.parametrize(
    ("argv", "seconds"),
    [
        (["--demo", "--headless"], 19.5),
        (["--explore", "--headless", "--seed", "1", "--seconds", "15"], 15.0),
    ],
    ids=["demo", "explore"],
)
def test_a_silent_voice_script_changes_nothing_and_voice_still_listens(
    argv, seconds, tmp_path, capsys, monkeypatch
):
    assert cli.main(argv) == 0
    without = capsys.readouterr().out
    frames = Frames(monkeypatch)
    silent = write(tmp_path, "silent.voice", "# nothing said\n")
    assert cli.main([*argv, "--voice", silent]) == 0
    assert capsys.readouterr().out == without, "the run is the same, line for line"
    ticks = round(seconds * 10)  # every 100 ms from 0; the wait after the last is the world's
    assert frames.given == 5 * (ticks - 1), "voice heard every 20 ms frame of the run"


#: What of rl_hardware.audio every virtual robot loads: its fake speaker and what that needs.
SPEAKER_MODULES = [
    "rl_hardware.audio",
    "rl_hardware.audio.fake_speaker",
    "rl_hardware.audio.microphone",
    "rl_hardware.audio.speaker",
]


def test_a_run_without_a_voice_script_loads_neither_voice_nor_a_microphone_backend():
    code = (
        "import sys; from rl_hardware.virtual import cli; "
        "assert cli.main(['--headless', '--seconds', '0.5']) == 0; "
        "print(sorted(m for m in sys.modules if m.startswith(('rl_hardware.voice', "
        "'rl_hardware.audio', 'rl_hardware.virtual.voice'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == str(SPEAKER_MODULES), result.stdout


def test_keys_and_voice_share_the_plain_robot(built, tmp_path, capsys):  # noqa: F811
    say = write(tmp_path, "share.voice", SHARE_VOICE)
    keys = write(tmp_path, "share.keys", SHARE_KEYS)
    argv = ["--headless", "--seconds", "12", "--seed", "3", "--keys", keys, "--voice", say]
    assert cli.main(argv) == 0
    assert lines(capsys.readouterr().out) == SHARE_LINES
    assert not built.at(0.4).lit and built.at(0.7).lit and built.at(10.9).lit
    assert not built.at(11.1).lit, "lights on at 0.5 s, off at 11 s"
    assert built.at(1.5).v == pytest.approx(0.2), "voice's forward lease"
    assert built.at(5.2).halted and not built.at(6.2).halted, "voice's stop until its resume"
    assert built.at(6.9).v == pytest.approx(-0.2), "voice's back lease"
    assert built.at(7.6).v == pytest.approx(0.1), "the keys took it over"
    assert built.at(8.6).v == pytest.approx(0.0), "and let go: the forfeited lease does not drive"
    assert built.at(9.6).v == pytest.approx(0.2), "a new command takes the drive back"
    assert built.samples[-1].halted, "the run ends halted"


def test_a_spoken_stop_halts_the_drive_within_its_frame(built, tmp_path, capsys):  # noqa: F811
    say = write(tmp_path, "stop.voice", "1 robot forward\n2.03 stop\n")
    assert cli.main(["--headless", "--seconds", "3", "--seed", "3", "--voice", say]) == 0
    out = capsys.readouterr().out
    assert '   2.04 s  halt      stop heard  ("stop" conf 0.90)' in out
    assert "   2.10 s  voice stop accepted: halted" in out
    assert not built.at(2.02).halted and built.at(2.06).halted, "halted in the frame, not at 2.1 s"


def test_keys_voice_and_the_explorer_share_the_robot_from_the_command_line(tmp_path, capsys):
    say = write(tmp_path, "explore.voice", EXPLORE_VOICE)
    keys = write(tmp_path, "explore.keys", EXPLORE_KEYS)
    argv = ["--explore", "--headless", "--seed", "1", "--seconds", "15"]
    assert cli.main([*argv, "--keys", keys, "--voice", say]) == 0
    assert lines(capsys.readouterr().out) == [
        *EXPLORE_LINES,
        "  15.00 s  explore task 1 of 1 (room) unfinished: the run ended",
        "exploration exploring at 15.0 s (139 steps)",
    ]


def test_voice_switches_the_led_end_blinks(built, tmp_path):  # noqa: F811
    say = write(tmp_path, "lights.voice", "0.3 robot lights on\n0.7 robot lights off\n")
    argv = ["--robot-xml", str(TEST_MODEL), "--headless", "--seconds", "1", "--voice", say]
    assert cli.main(argv) == 0
    assert not built.at(0.2).lit and built.at(0.5).lit and not built.at(0.9).lit, (
        "the model's first LED, as End's"
    )


def test_the_viewer_plays_the_voice_script(built, viewer, tmp_path):  # noqa: F811
    viewer(close_s=2.0)
    say = write(tmp_path, "go.voice", "0.5 robot forward\n")
    assert cli.main(["--seed", "1", "--voice", say]) == 0
    assert built.at(0.4).v == 0.0 and built.at(1.5).v == pytest.approx(0.2)


def test_a_script_ending_on_a_stop_is_noted_before_the_run(tmp_path, capsys):
    say = write(tmp_path, "stop.voice", "0.5 stop\n")
    assert cli.main(["--headless", "--seconds", "1", "--voice", say]) == 0
    assert capsys.readouterr().out.splitlines()[0] == (
        "note: the voice script ends on a stop at 0.5 s; only voice's resume lifts it, so the "
        "keys cannot."
    )
    lifted = write(tmp_path, "lifted.voice", "0.5 stop\n0.8 robot resume\n")
    assert cli.main(["--headless", "--seconds", "1", "--voice", lifted]) == 0
    assert "note:" not in capsys.readouterr().out


def test_ctrl_c_with_voice_ends_with_130_motors_released(built, tmp_path, capsys):  # noqa: F811
    # With voice every scheduled action runs inside a microphone read.
    built.scheduled.append((310 * MS, raise_(KeyboardInterrupt())))
    say = write(tmp_path, "go.voice", "0.1 robot forward\n")
    argv = ["--headless", "--seconds", "2", "--seed", "1", "--voice", say]
    assert cli.main(argv) == cli.INTERRUPTED == 130
    err = capsys.readouterr().err
    assert "interrupted" in err and "Traceback" not in err
    robot = built.robots[0]
    assert robot.closed and robot.board.held == frozenset(), "the motors were released"


def test_a_world_error_during_a_microphone_read_ends_the_run_with_it(built, tmp_path):  # noqa: F811
    # As a recording's writer that cannot write: the maintainer's decision 5a (2026-12-23).
    built.scheduled.append((310 * MS, raise_(OSError(28, "No space left on device"))))
    say = write(tmp_path, "go.voice", "0.1 robot forward\n")
    with pytest.raises(OSError, match="No space left"):
        cli.main(["--headless", "--seconds", "2", "--seed", "1", "--voice", say])
    robot = built.robots[0]
    assert robot.closed and robot.board.held == frozenset(), "the motors were released"
    assert built.samples[-1].time_s < 0.33, "nothing ran on after the error"


@needs_video
def test_a_recording_that_cannot_be_written_ends_the_run_with_its_error(
    built,  # noqa: F811
    mujoco_gl,
    tmp_path,
    monkeypatch,
):
    # The frame at 0.3 s is written inside a microphone read: the run ends with the writer's error.
    from rl_navigation import video

    closed = []
    real_append, real_close = video.VideoWriter.append, video.VideoWriter.close

    def append(writer, frame):
        if built.robots[0].clock.now_ns() >= 300 * MS:
            raise OSError(28, "No space left on device")
        real_append(writer, frame)

    def close(writer):
        closed.append(writer.count)
        real_close(writer)

    monkeypatch.setattr(video.VideoWriter, "append", append)
    monkeypatch.setattr(video.VideoWriter, "close", close)
    say = write(tmp_path, "go.voice", "0.1 robot forward\n")
    argv = ["--record", str(tmp_path / "full.mp4"), "--seconds", "1", "--fps", "10"]
    with pytest.raises(OSError, match="No space left") as raised:
        cli.main([*argv, "--size", "160x120", "--seed", "1", "--voice", say])
    read = [entry for entry in raised.traceback if entry.name == "read"]
    assert any("virtual_microphone" in str(entry.path) for entry in read), "in a microphone read"
    robot = built.robots[0]
    assert robot.closed and robot.board.held == frozenset(), "the motors were released"
    assert closed == [3], "the recording was closed, its three frames (0, 0.1, 0.2 s) kept"
    assert built.samples[-1].time_s < 0.33, "nothing ran on after the error"


@needs_video
def test_a_recording_captions_each_phrase(mujoco_gl, tmp_path, capsys, monkeypatch):
    captions = []

    class Capture(recording.Recorder):
        def __setattr__(self, name, value):
            if name == "caption":
                captions.append((self.robot.clock.now_ns(), value))
            super().__setattr__(name, value)

    monkeypatch.setattr(recording, "Recorder", Capture)
    say = write(tmp_path, "go.voice", "0.2 robot forward  # off it goes\n0.3 stop\n")
    path = tmp_path / "voice.mp4"
    argv = ["--record", str(path), "--seconds", "0.5", "--fps", "10", "--size", "160x120"]
    assert cli.main([*argv, "--voice", say]) == 0
    shown = [(time_ns, caption) for time_ns, caption in captions if caption]
    assert shown == [(200 * MS, "off it goes"), (300 * MS, '"stop"')]
    assert '   0.30 s  halt      stop heard  ("stop" conf 0.90)' in capsys.readouterr().out


def test_the_command_line_gives_voice_the_record_of_the_robots_own_sounds(
    built,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    """Without it voice would act on what the robot says itself, and nothing else would tell."""
    hardware, given = [], []
    build, speaking = SimHardware.build, voice_module.speaking

    def building(*args, **kwargs):
        hardware.append(build(*args, **kwargs))
        return hardware[-1]

    def speaking_as_asked(*args, **kwargs):
        given.append(kwargs.get("own_sound"))
        return speaking(*args, **kwargs)

    monkeypatch.setattr(cli.SimHardware, "build", building)
    monkeypatch.setattr(voice_module, "speaking", speaking_as_asked)
    silent = write(tmp_path, "silent.voice", "# nothing said\n")
    assert cli.main(["--headless", "--seconds", "0.5", "--voice", silent]) == 0
    assert given == [hardware[0].bundle.sound_log.covers]

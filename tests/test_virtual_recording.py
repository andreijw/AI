"""rl_hardware.virtual.key_script and .recording: an MP4 of the virtual robot driven by a key script, rendered
offscreen (no display).

The key script and the GL backend rule need no MuJoCo; the key timing needs MuJoCo's physics; the
frames need an offscreen GL context (the ``mujoco_gl`` fixture, which skips without one).
"""

import io
import sys

import numpy as np
import pytest

from rl_hardware.runtime import Inbox
from rl_hardware.virtual import cli, key_script, recording
from rl_hardware.virtual.key_script import KeyEvent, parse_key_script
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.render import FREE_COLOUR, OBSTACLE_COLOUR, ROBOT_COLOUR
from tests.helpers import needs_mujoco, needs_video
from tests.virtual_helpers import into

MS = 1_000_000
ROOM = Arena(3.0, 3.0)
START = (1.0, 1.5, 0.0)


def robot():
    from rl_hardware.virtual import VirtualRobot

    return VirtualRobot(ROOM, np.array(START), seed=0)


def hardware():
    """The robot of :func:`robot` as the runtime's hardware, on the built-in drive settings."""
    from rl_hardware.virtual.hardware import SimHardware
    from rl_hardware.virtual.robot import DEFAULT_PARAMS

    return SimHardware.build(ROOM, np.array(START), DEFAULT_PARAMS, seed=0)


def scripted(bot, text, on_caption=None):
    """An inbox that ``text``'s keys reach at their times on ``bot``'s clock."""
    inbox = Inbox()
    key_script.play_keys(bot, parse_key_script(text), into(inbox), on_caption)
    return inbox


# --- The key script ------------------------------------------------------------------------------


def test_a_key_script_has_a_time_keys_with_counts_and_a_caption_per_line():
    text = """
    # a comment line, and blank lines, are skipped

    0.5 forward*4            # Up x4
    3   blink
    3   left*2 right
    """
    assert parse_key_script(text) == [
        KeyEvent(500 * MS, ("forward",) * 4, "Up x4"),
        KeyEvent(3000 * MS, ("blink",), "blink"),
        KeyEvent(3000 * MS, ("left", "left", "right"), "left*2 right"),
    ]


@pytest.mark.parametrize(
    ("line", "complaint"),
    [
        ("1 jump", "unknown key 'jump'"),
        ("1 forward*0", "bad count in 'forward\\*0'"),
        ("1 forward*x", "bad count in 'forward\\*x'"),
        ("-1 forward", "negative time"),
        ("soon forward", "not a time: 'soon'"),
        ("nan forward", "not a time: 'nan'"),
        ("inf forward", "not a time: 'inf'"),
        ("1e400 forward", "not a time: '1e400'"),
        ("1   # only a caption", "no key"),
        ("0.5 forward", "0.5 s is earlier than the line before"),
    ],
)
def test_a_malformed_line_is_refused_naming_it(line, complaint):
    with pytest.raises(ValueError, match=f"line 3: {complaint}"):
        parse_key_script(f"# header\n1 forward\n{line}\n")


def test_the_unknown_key_message_lists_the_bound_keys():
    with pytest.raises(
        ValueError, match="forward, back, left, right, halt, resume, blink, explore"
    ):
        parse_key_script("1 jump")


def test_a_key_script_may_reset_the_robot_and_ask_to_explore_again():
    assert parse_key_script("1 reset\n2 explore  # Insert\n") == [
        KeyEvent(1000 * MS, ("reset",), "reset"),
        KeyEvent(2000 * MS, ("explore",), "Insert"),
    ]


def test_reset_takes_no_count():
    with pytest.raises(ValueError, match="line 1: 'reset' takes no count"):
        parse_key_script("1 reset*2")


def test_a_scripted_reset_resets_the_robot_at_its_time_and_explore_is_insert():
    from types import SimpleNamespace

    from rl_hardware.fake_gpio import VirtualClock

    clock, resets = VirtualClock(), []
    bot = SimpleNamespace(clock=clock, reset_to_start=lambda: resets.append(clock.now_ns()))
    inbox = Inbox()
    clock.sleep_ns(500 * MS)  # the script starts when it is played
    last = key_script.play_keys(bot, parse_key_script("1 reset\n2 explore\n"), into(inbox))
    clock.sleep_ns(3000 * MS)
    assert resets == [1500 * MS], "the robot is reset itself; nothing is posted for it"
    assert inbox.drain() == (key_script.EXPLORE_KEY,) and key_script.EXPLORE_KEY == 260
    assert last == 2500 * MS, "when the script's last event is due, on the robot's clock"
    assert key_script.play_keys(bot, [], into(inbox)) is None
    later_first = parse_key_script("1 halt\n2 halt\n")[::-1]  # events made by hand, not from a file
    assert key_script.play_keys(bot, later_first, into(inbox)) == clock.now_ns() + 2000 * MS


def test_the_packaged_demo_script_parses():
    events = parse_key_script(key_script.demo_script())
    assert events and events[-1].time_ns < key_script.DEMO_SECONDS * 1e9
    assert {key for event in events for key in event.keys} == set(cli.KEYS)


# --- The GL backend ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("environ", "platform", "backend"),
    [
        ({}, "linux", "egl"),
        ({"DISPLAY": ":0"}, "linux", "egl"),  # over ssh -X, GLX would go through the forwarding
        ({"MUJOCO_GL": "osmesa"}, "linux", None),  # the user's choice stands
        ({}, "darwin", None),
        ({}, "win32", None),
    ],
)
def test_recording_on_linux_renders_through_egl_unless_a_backend_is_chosen(
    environ, platform, backend
):
    assert recording.gl_backend(environ, platform) == backend


# --- The keys on the clock -----------------------------------------------------------------------


def test_last_line_keeps_the_latest_complete_line():
    out = recording.LastLine()
    assert out.last == ""
    print("first", file=out)
    print("second", file=out)
    out.write("partial")
    assert out.last == "second"
    out.write(" line\nthird\nfourth\n")
    assert out.last == "fourth"


def sampled(bot):
    """``(time s, left speed, halted)`` every 20 ms of ``bot``'s run: the run ends halted, so the
    drive is read while it runs."""
    samples = []
    bot.every(
        20 * MS,
        lambda: samples.append((bot.clock.now_ns() / 1e9, bot.drive.speeds[0], bot.drive.halted)),
    )
    return samples


@needs_mujoco
def test_scripted_keys_reach_the_drive_at_their_times():
    captions = []
    with hardware() as sim:
        bot = sim.robot
        inbox = scripted(
            bot, "0.2 forward*4 # go", lambda text: captions.append((bot.clock.now_ns(), text))
        )
        samples = sampled(bot)
        cli.run_arbitrated(sim, 0.7, inbox=inbox)
    assert all(speed == 0.0 for time_s, speed, _ in samples if time_s < 0.2), (
        "nothing before its time"
    )
    window = [speed for time_s, speed, _ in samples if 0.55 <= time_s <= 0.6]
    assert window, "sampled while driving"
    assert window == pytest.approx([0.2] * len(window))
    assert captions == [(200 * MS, "go")]


@needs_mujoco
def test_scripted_keys_take_the_pressed_keys_path_halt_drops_motion():
    with hardware() as sim:
        bot = sim.robot
        inbox = scripted(bot, "0.1 halt\n0.2 forward*4\n0.3 resume")
        samples = sampled(bot)
        cli.run_arbitrated(sim, 1.0, inbox=inbox)
    assert all(speed == 0.0 for _, speed, _ in samples), (
        "the arrows pressed while halted are dropped"
    )
    assert all(halted for time_s, _, halted in samples if 0.15 <= time_s <= 0.25), "Enter halted it"
    assert not any(halted for time_s, _, halted in samples if 0.35 <= time_s <= 0.85), (
        "Home resumed"
    )


# --- Frames --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("fps", "seconds", "count"), [(30, 0.5, 15), (24, 0.5, 12)])
def test_frames_come_at_exact_times_of_the_size_asked(mujoco_gl, fps, seconds, count):
    times, shapes = [], []
    with hardware() as sim:
        bot = sim.robot

        def sink(image):
            times.append(bot.clock.now_ns())
            shapes.append((image.shape, image.dtype))

        with recording.Recorder(bot, ROOM, sink, size=(160, 120), fps=fps) as recorder:
            start = bot.clock.now_ns()
            assert recorder.start(seconds) == count
            cli.run_arbitrated(sim, seconds, inbox=Inbox())
    assert times == [start + round(k * 1e9 / fps) for k in range(count)]
    assert set(shapes) == {((120, 160, 3), np.dtype(np.uint8))}


def test_a_frame_larger_than_mujocos_offscreen_default_is_rendered_whole(mujoco_gl):
    with robot() as bot, recording.Recorder(bot, ROOM, lambda image: None, size=(800, 600)) as rec:
        image = rec.frame()
    assert image.shape == (600, 800, 3)
    black = (image[:, 640:] == 0).all(axis=-1).mean()
    assert black < 0.01, f"{black:.0%} of the columns past 640 are unrendered (black)"


def test_the_map_inset_shows_the_robot_and_its_path(mujoco_gl):
    frames = []
    with (
        hardware() as sim,
        recording.Recorder(sim.robot, ROOM, frames.append, size=(320, 240), fps=10) as recorder,
    ):
        recorder.start(2.0)
        cli.run_arbitrated(sim, 2.0, inbox=scripted(sim.robot, "0 forward*6"))
    side = 240 // 3
    inset = frames[-1][: side + 20, -side - 20 :]
    assert (inset == ROBOT_COLOUR).all(axis=-1).sum() > 4
    assert (inset == recording.PATH_COLOUR).all(axis=-1).sum() > 4
    first = frames[0][: side + 20, -side - 20 :]
    assert (first == recording.PATH_COLOUR).all(axis=-1).sum() == 0, "no path before it moves"


def test_the_map_inset_shows_the_simulated_person(mujoco_gl):
    from rl_hardware.virtual.hardware import SimHardware
    from rl_hardware.virtual.person import WalkingPerson
    from rl_hardware.virtual.robot import DEFAULT_PARAMS

    frames = []
    person = WalkingPerson([(2.5, 2.5)])
    with (
        SimHardware.build(ROOM, np.array(START), DEFAULT_PARAMS, person=person) as sim,
        recording.Recorder(sim.robot, ROOM, frames.append, size=(320, 240), fps=10) as recorder,
    ):
        recorder.start(0.5)
        sim.robot.advance(500 * MS)
    side = 240 // 3
    inset = frames[-1][: side + 20, -side - 20 :]
    assert (inset == recording.PERSON_COLOUR).all(axis=-1).sum() > 4


def test_a_map_is_drawn_y_up_free_occupied_and_unknown_in_the_rooms_colours():
    # 1 x 1 m at 0.5 m cells, row 0 at y = 0: (row 0, col 1) occupied, (row 1, col 0) free, the
    # rest never seen; a seen cell at log-odds 0 is drawn as unknown
    log_odds = np.array([[0.0, 2.0], [-1.5, 0.0]])
    observed = np.array([[True, True], [True, False]])
    image = recording.map_image(log_odds, observed, (4, 5), pixels_per_metre=4.0, cell_size=0.5)
    expected = {
        (3, 3): OBSTACLE_COLOUR,  # bottom right: x 0.5-1, y 0-0.5
        (2, 2): OBSTACLE_COLOUR,
        (1, 1): FREE_COLOUR,  # top left: x 0-0.5, y 0.5-1
        (0, 0): FREE_COLOUR,
        (3, 0): recording.UNKNOWN_COLOUR,  # seen at 0
        (0, 3): recording.UNKNOWN_COLOUR,  # never seen
        (3, 4): OBSTACLE_COLOUR,  # past the map (x 1-1.25 m): its edge cell
        (0, 4): recording.UNKNOWN_COLOUR,
    }
    for (row, col), colour in expected.items():
        assert tuple(image[row, col]) == colour, f"pixel {row, col}: {image[row, col]}"
    assert image.shape == (4, 5, 3) and image.dtype == np.uint8


def test_the_inset_draws_slams_map_under_the_robot_and_its_path(mujoco_gl):
    frames = []
    unseen = (np.zeros((60, 60)), np.zeros((60, 60), dtype=bool))  # the room at 0.05 m
    with (
        hardware() as sim,
        recording.Recorder(sim.robot, ROOM, frames.append, size=(320, 240), fps=10) as recorder,
    ):
        recorder.slam_map = lambda: unseen
        recorder.start(2.0)
        cli.run_arbitrated(sim, 2.0, inbox=scripted(sim.robot, "0 forward*6"))
    side = 240 // 3
    inset = frames[-1][: side + 20, -side - 20 :]
    unknown = (inset == recording.UNKNOWN_COLOUR).all(axis=-1).sum()
    assert unknown > 0.8 * side * side, f"an unseen map is grey: {unknown} pixels"
    assert (inset == ROBOT_COLOUR).all(axis=-1).sum() > 4
    assert (inset == recording.PATH_COLOUR).all(axis=-1).sum() > 4


def test_without_slams_map_the_inset_draws_the_room(mujoco_gl):
    with robot() as bot, recording.Recorder(bot, ROOM, lambda image: None, size=(320, 240)) as rec:
        image = rec.frame()
    side = 240 // 3
    inset = image[: side + 20, -side - 20 :]
    assert (inset == recording.UNKNOWN_COLOUR).all(axis=-1).sum() == 0
    free = (inset == FREE_COLOUR).all(axis=-1).sum()
    assert free > 0.8 * side * side, f"the empty room is drawn free: {free} pixels"


def test_the_state_shows_the_wheels_the_drive_the_led_and_the_sonars(mujoco_gl):
    states = []
    with (
        hardware() as sim,
        recording.Recorder(sim.robot, ROOM, lambda image: None, size=(160, 120)) as rec,
    ):
        inbox = scripted(sim.robot, "0.1 forward*4 right*2\n1.2 blink\n2.5 halt")
        sim.robot.every(20 * MS, lambda: states.append(rec.status()))
        cli.run_arbitrated(sim, 3.0, inbox=inbox, out=rec.out, decisions=io.StringIO())
    assert states[0] == {
        "time": "0.02 s",
        "wheels": "+0.00 / +0.00 m/s",
        "drive": "running",
        "LED": "off",
        "sonars": "-",
    }
    driving = states[60]  # 1.2 s: v 0.2 m/s turning right, so the left wheel is the faster
    left, right = (float(v) for v in driving["wheels"].removesuffix(" m/s").split(" / "))
    assert left > right > 0
    assert driving["sonars"].startswith("1.") and "front" in driving["sonars"]
    assert any(state["LED"] == "on" for state in states[60:])
    assert states[-1]["drive"] == "halted" and states[-1]["wheels"] == "+0.00 / +0.00 m/s"


def test_the_caption_is_drawn_bottom_left(mujoco_gl):
    with robot() as bot, recording.Recorder(bot, ROOM, lambda image: None, size=(320, 240)) as rec:
        rec.caption = ""
        blank = rec.frame()
        rec.caption = "Up x4: forward"
        captioned = rec.frame()
    box = (slice(240 - 40, 240), slice(0, 160))
    assert not np.array_equal(blank[box], captioned[box])


# --- The CLI -------------------------------------------------------------------------------------


def test_record_needs_seconds(capsys, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["--record", str(tmp_path / "a.mp4")])
    assert "--record needs --seconds" in capsys.readouterr().err


def test_an_existing_output_is_refused_before_anything_runs(capsys, tmp_path, monkeypatch):
    path = tmp_path / "a.mp4"
    path.write_bytes(b"keep")
    monkeypatch.setattr(cli, "VirtualRobot", None)  # nothing may run
    with pytest.raises(SystemExit):
        cli.main(["--record", str(path), "--seconds", "1"])
    assert "already exists" in capsys.readouterr().err
    assert path.read_bytes() == b"keep"


def test_a_key_past_the_duration_is_refused(capsys, tmp_path, monkeypatch):
    script = tmp_path / "late.keys"
    script.write_text("0.5 forward\n2.5 halt\n")
    monkeypatch.setattr(cli, "VirtualRobot", None)
    with pytest.raises(SystemExit):
        cli.main(["--headless", "--seconds", "2", "--keys", str(script)])
    assert "2.5 s, after the 2 s run" in capsys.readouterr().err


def test_a_malformed_key_script_is_refused_naming_the_file_and_line(capsys, tmp_path, monkeypatch):
    script = tmp_path / "bad.keys"
    script.write_text("0.5 jump\n")
    monkeypatch.setattr(cli, "VirtualRobot", None)
    with pytest.raises(SystemExit):
        cli.main(["--headless", "--seconds", "2", "--keys", str(script)])
    assert f"{script}: line 1: unknown key 'jump'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("size", "complaint"),
    [("big", "WIDTHxHEIGHT"), ("161x120", "even"), ("160x121", "even"), ("12x12", "at least 64")],
)
def test_a_size_the_video_cannot_have_is_refused(capsys, tmp_path, size, complaint):
    with pytest.raises(SystemExit):
        cli.main(["--record", str(tmp_path / "a.mp4"), "--seconds", "1", "--size", size])
    assert complaint in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "value"),
    [("--seconds", "0"), ("--seconds", "inf"), ("--fps", "-5"), ("--fps", "nan"), ("--fps", "0")],
)
def test_a_duration_or_rate_that_is_not_positive_and_finite_is_refused(
    capsys, tmp_path, flag, value
):
    argv = ["--record", str(tmp_path / "a.mp4"), "--seconds", "1", flag, value]
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert "a positive finite number" in capsys.readouterr().err
    assert not (tmp_path / "a.mp4").exists()


def test_a_key_script_that_is_not_text_is_refused(capsys, tmp_path, monkeypatch):
    script = tmp_path / "binary.keys"
    script.write_bytes(b"\xff\xfe0 forward\n")
    monkeypatch.setattr(cli, "VirtualRobot", None)
    with pytest.raises(SystemExit):
        cli.main(["--headless", "--seconds", "2", "--keys", str(script)])
    assert f"--keys {script}: not UTF-8 text" in capsys.readouterr().err


def test_demo_and_keys_are_one_or_the_other(capsys, tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["--demo", "--keys", str(tmp_path / "a.keys"), "--headless"])
    assert "not allowed with argument" in capsys.readouterr().err


def test_recording_without_imageio_ffmpeg_names_the_extra(capsys, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    monkeypatch.setattr(cli, "VirtualRobot", None)
    with pytest.raises(SystemExit):
        cli.main(["--record", str(tmp_path / "a.mp4"), "--seconds", "1"])
    assert "rl-hardware's virtual extra" in capsys.readouterr().err


@needs_mujoco
@needs_video
def test_a_renderer_that_cannot_start_names_osmesa(capsys, tmp_path, monkeypatch):
    def no_gl(*args, **kwargs):
        raise recording.RenderError("no EGL device")

    monkeypatch.setattr(recording, "Recorder", no_gl)
    assert cli.main(["--record", str(tmp_path / "a.mp4"), "--seconds", "1"]) == 2
    err = capsys.readouterr().err
    assert "no EGL device" in err and "MUJOCO_GL=osmesa" in err
    assert not (tmp_path / "a.mp4").exists()


@needs_video
def test_record_writes_the_scripted_drive_to_an_mp4(mujoco_gl, capsys, tmp_path):
    import imageio_ffmpeg

    script = tmp_path / "drive.keys"
    script.write_text("0.1 forward*4 # go\n")
    path = tmp_path / "drive.mp4"
    argv = ["--record", str(path), "--seconds", "0.5", "--fps", "10", "--size", "160x120"]
    assert cli.main([*argv, "--keys", str(script), "--seed", "2"]) == 0
    assert f"wrote 5 frames to {path}" in capsys.readouterr().out
    reader = imageio_ffmpeg.read_frames(str(path))
    meta = next(reader)
    assert tuple(meta["size"]) == (160, 120) and meta["fps"] == pytest.approx(10)
    assert sum(1 for _ in reader) == 5


@needs_video
def test_exploring_records_slams_map_in_the_inset(mujoco_gl, capsys, tmp_path, monkeypatch):
    maps = []

    class Capture(recording.Recorder):
        def start(self, seconds):
            maps.append(self.slam_map)
            return super().start(seconds)

    monkeypatch.setattr(recording, "Recorder", Capture)
    path = tmp_path / "explore.mp4"
    argv = ["--record", str(path), "--seconds", "0.3", "--fps", "10", "--size", "160x120"]
    assert cli.main([*argv, "--explore", "--seed", "2"]) == 0
    assert len(maps) == 1 and maps[0] is not None, "--explore should hand SLAM's map to the inset"
    log_odds, observed = maps[0]()
    assert log_odds.shape == observed.shape == (200, 200), "the 5 x 5 m room at 0.025 m"
    assert observed.any(), "SLAM has seen part of the room after its first scans"


@needs_video
def test_exploring_with_a_key_script_prints_the_arbiters_decisions_not_in_the_caption(
    mujoco_gl, capsys, tmp_path, monkeypatch
):
    recorders = []

    class Capture(recording.Recorder):
        def start(self, seconds):
            recorders.append(self)
            return super().start(seconds)

    monkeypatch.setattr(recording, "Recorder", Capture)
    script = tmp_path / "takeover.keys"
    script.write_text("0.15 left*2\n", encoding="utf-8")
    path = tmp_path / "explore.mp4"
    argv = ["--record", str(path), "--seconds", "0.4", "--fps", "10", "--size", "160x120"]
    assert cli.main([*argv, "--explore", "--seed", "2", "--keys", str(script)]) == 0
    assert "keys drive accepted: took the drive from explore" in capsys.readouterr().out
    shown = recorders[0].status()["sonars"]
    assert " drive " not in shown, f"the caption shows the sonars, not the arbiter: {shown}"


@needs_video
@pytest.mark.parametrize(
    ("extra", "frames"),
    [([], round(key_script.DEMO_SECONDS * 2)), (["--seconds", "18"], 36)],
)
def test_demo_plays_for_its_own_duration_unless_given_one(
    mujoco_gl, capsys, tmp_path, extra, frames
):
    path = tmp_path / "demo.mp4"
    argv = ["--demo", "--record", str(path), "--fps", "2", "--size", "160x120", *extra]
    assert cli.main(argv) == 0
    assert f"wrote {frames} frames" in capsys.readouterr().out


def test_demo_with_too_short_a_run_is_refused(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "VirtualRobot", None)
    with pytest.raises(SystemExit):
        cli.main(["--demo", "--headless", "--seconds", "1"])
    assert "the demo script: a key at" in capsys.readouterr().err


@needs_mujoco
def test_demo_draws_its_own_room_unless_given_a_seed(capsys):
    def sonars(*argv):
        assert cli.main(["--demo", "--headless", "--seconds", "18", *argv]) == 0
        return capsys.readouterr().out

    demo = sonars()
    assert demo == sonars("--seed", str(key_script.DEMO_SEED))
    assert demo != sonars("--seed", "0")


@needs_mujoco
def test_keys_drive_the_headless_robot_too(capsys, tmp_path):
    script = tmp_path / "spin.keys"
    script.write_text("0 left*8\n")

    def sonars(*argv):
        assert cli.main(["--headless", "--seconds", "1", "--seed", "1", *argv]) == 0
        return capsys.readouterr().out

    assert sonars("--keys", str(script)) != sonars(), "the spin turns the sonars"


def test_sonar_lines_go_to_the_recorder_not_the_terminal(mujoco_gl, capsys):
    with (
        hardware() as sim,
        recording.Recorder(sim.robot, ROOM, lambda image: None, size=(160, 120)) as rec,
    ):
        cli.run_arbitrated(sim, 0.3, inbox=Inbox(), out=rec.out)
        assert " m" in rec.out.last
    assert capsys.readouterr().out == ""


@needs_video
def test_an_interrupted_recording_names_the_partial_file_it_kept(
    mujoco_gl, capsys, tmp_path, monkeypatch
):
    real_run = cli.run_arbitrated

    def interrupted(sim, seconds, **kwargs):
        real_run(sim, 0.3, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_arbitrated", interrupted)
    path = tmp_path / "cut.mp4"
    argv = ["--record", str(path), "--seconds", "2", "--fps", "10", "--size", "160x120"]
    assert cli.main(argv) == cli.INTERRUPTED
    assert path.exists()
    assert f"the recording so far is in {path}" in capsys.readouterr().err

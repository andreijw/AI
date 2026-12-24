"""The virtual robot spoken to: its wheels' rim speeds, the microphone's random stream, and voice
commands heard through the virtual microphone with motor noise (docs/usage.md, Voice commands)."""

import numpy as np
import pytest

from rl_hardware.audio.pcm import samples
from rl_hardware.audio.virtual_microphone import MotorNoise, VirtualMicrophone
from rl_hardware.led import Led
from rl_hardware.runtime import HardwareBundle, Inbox, RunParams, run_virtual
from rl_hardware.runtime.arbiter import ArbiterStep, Priority, decision_line
from rl_hardware.virtual import robot as robot_module
from rl_hardware.voice.dispatcher import Action, VoiceDispatcher, VoiceSettings, listen
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.listener import LISTENER_FAILING, VoiceListener, listening_world
from rl_hardware.voice.source import VoiceSource
from rl_hardware.voice.speech import Transcript
from tests.helpers import needs_mujoco
from tests.virtual_helpers import (
    MODELS,
    MS,
    drive_for,
    led_colour,
    model_robot,
    robot,
    seeded_room,
)

pytestmark = needs_mujoco


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS.keys())
def test_the_wheels_rim_speeds_match_the_drives_speeds_at_a_steady_speed(model):
    with model_robot(model) as bot:
        assert bot.wheel_rim_speeds() == pytest.approx([0.0, 0.0], abs=1e-6), "at rest"
        drive_for(bot, 0.3, 0.0, 600 * MS)
        np.testing.assert_allclose(bot.wheel_rim_speeds(), [0.3, 0.3], rtol=0.02)
        drive_for(bot, -0.2, 0.0, 600 * MS)
        np.testing.assert_allclose(bot.wheel_rim_speeds(), [-0.2, -0.2], rtol=0.02)


def test_a_left_turn_on_the_spot_runs_the_left_wheel_backward():
    with robot() as bot:
        drive_for(bot, 0.0, 1.0, 600 * MS)
        left, right = bot.wheel_rim_speeds()
    half_track = bot.geometry.wheel_base / 2
    assert left == pytest.approx(-half_track, rel=0.05)
    assert right == pytest.approx(half_track, rel=0.05)


def test_a_spawned_generator_follows_the_sonars_streams_from_the_seed():
    with robot(seed=7) as bot:
        sonars = len(bot.sonar_pins)
        first, second = bot.spawn_rng(), bot.spawn_rng()
        drawn = first.random(4), second.random(4)
    children = np.random.SeedSequence(7).spawn(sonars + 2)
    # The sonars keep the first children, as before the microphone had a stream.
    np.testing.assert_array_equal(drawn[0], np.random.default_rng(children[sonars]).random(4))
    np.testing.assert_array_equal(drawn[1], np.random.default_rng(children[sonars + 1]).random(4))


@pytest.mark.parametrize("seed", [7, 11], ids=["int", "SeedSequence"])
def test_the_sonars_streams_are_still_the_seeds_first_children(seed, monkeypatch):
    # Each sonar's echo scene gets its generator when the robot is built; record their states.
    given = []
    scene = robot_module.EchoScene

    def recording_scene(*args, **kwargs):
        rng = kwargs["rng"] if "rng" in kwargs else args[3]
        given.append(rng.bit_generator.state)
        return scene(*args, **kwargs)

    monkeypatch.setattr(robot_module, "EchoScene", recording_scene)
    root = seed if seed == 7 else np.random.SeedSequence(seed)
    with robot(seed=root) as bot:
        bot.spawn_rng()
        sonars = len(bot.sonar_pins)
    expected = np.random.SeedSequence(seed).spawn(sonars)
    assert given == [np.random.default_rng(child).bit_generator.state for child in expected]


def rms(pcm):
    return float(np.sqrt(np.mean(samples(pcm).astype(np.float64) ** 2)))


def test_the_robot_hears_a_command_over_its_motors_drives_and_halts_on_a_partial_stop():
    # The docs/usage.md demo: the recogniser is scripted, the audio path is real.
    script = [
        Transcript("robot lights on", 0.9, True, 500 * MS),
        Transcript("robot forward", 0.9, True, 1000 * MS),
        Transcript("stop", 0.3, False, 2500 * MS),  # a partial, unsure stop
    ]
    with robot(seed=3) as bot:
        start = bot.true_pose()
        led = Led.on_chip(bot.chip, bot.led_pins["status"], bot.clock)
        mic = VirtualMicrophone(bot.clock, noise=MotorNoise(bot.wheel_rim_speeds, bot.spawn_rng()))
        recognizer = ScriptedRecognizer(script, keep_pcm=True)
        voice = VoiceDispatcher(bot.drive, bot.clock, lights=led)
        poses = {}
        while bot.clock.now_ns() < 4000 * MS:
            listen(mic, recognizer, voice)
            poses[bot.clock.now_ns()] = bot.true_pose()
        lit = led_colour(bot, "status")[1]

    assert [event.action for event in voice.events] == [Action.LIGHTS, Action.MOVE, Action.HALT]
    halt = voice.events[-1]
    assert 2500 * MS <= halt.time_ns <= 2520 * MS, "halted within one frame of the stop"
    assert lit == pytest.approx(1.0), "the LED is lit"
    assert poses[2500 * MS][0] - start[0] > 0.1, "it drove forward"
    np.testing.assert_allclose(poses[4000 * MS], poses[3000 * MS], atol=1e-3)

    frames = recognizer.frames
    assert all(frame.dropped == 0 for frame in frames)
    assert all(a.end_ns == b.timestamp_ns for a, b in zip(frames, frames[1:], strict=False))
    at_rest = [
        rms(pcm)
        for frame, pcm in zip(frames, recognizer.pcm, strict=True)
        if frame.end_ns <= 1000 * MS
    ]
    moving = [
        rms(pcm)
        for frame, pcm in zip(frames, recognizer.pcm, strict=True)
        if 1500 * MS <= frame.timestamp_ns < 2500 * MS
    ]
    assert min(moving) > 10 * max(max(at_rest), 1.0), "the motors are heard while it drives"


# --- Voice through the command arbiter: the listener in the runner's wait, the step in the loop ------

DEMO_SCRIPT = [
    Transcript("robot lights on", 0.9, True, 500 * MS),
    Transcript("robot forward", 0.9, True, 1000 * MS),
    Transcript("stop", 0.3, False, 2500 * MS),  # a partial, unsure stop
]


class Watch:
    """A step that keeps the robot's true pose and its status LED's brightness at each tick."""

    def __init__(self, step, bot):
        self._step, self._bot = step, bot
        self.poses, self.lit = {}, {}

    def step(self, now_ns, sensors):
        self.poses[now_ns] = self._bot.true_pose()
        self.lit[now_ns] = float(led_colour(self._bot, "status")[1])
        return self._step.step(now_ns, sensors)


def speak_to(bot, script, *, delay_ns=0, seconds=4.05, period_ns=50 * MS):
    """Run ``script`` through the virtual microphone, the listener in the runner's wait and voice
    through the arbiter, for ``seconds``; returns the source, the arbiter's lines (without their
    times), the watch and the recogniser."""
    inbox = Inbox()
    led = Led.on_chip(bot.chip, bot.led_pins["status"], bot.clock)
    mic = VirtualMicrophone(bot.clock, noise=MotorNoise(bot.wheel_rim_speeds, bot.spawn_rng()))
    recognizer = ScriptedRecognizer(
        script, keep_pcm=True, clock=bot.clock if delay_ns else None, delay_ns=delay_ns
    )
    listener = VoiceListener(bot.drive, bot.clock, post=inbox.post)
    source = VoiceSource(light="status")
    arbitrated = ArbiterStep({"voice": (Priority.USER, source)})
    watch = Watch(arbitrated, bot)
    run_virtual(
        watch,
        HardwareBundle(drive=bot.drive, lights={"status": led}),
        listening_world(bot, mic, recognizer, listener),
        RunParams(period_ns=period_ns),
        inbox=inbox,
        max_ns=round(seconds * 1e9),
    )
    lines = [decision_line(d).split("s  ", 1)[1] for d in arbitrated.arbiter.decisions()]
    return source, lines, watch, recognizer


@pytest.mark.parametrize("period_ns", [50 * MS, 100 * MS], ids=["50 ms", "100 ms"])
def test_through_the_arbiter_the_robot_lights_drives_and_halts_within_a_frame_of_the_stop(
    period_ns,
):
    with robot(seed=3) as bot:
        start = bot.true_pose()
        source, lines, watch, recognizer = speak_to(bot, DEMO_SCRIPT, period_ns=period_ns)

    assert [(e.action, e.reason) for e in source.events] == [
        (Action.LIGHTS, "on"),
        (Action.MOVE, "forward for 3 s"),
        (Action.HALT, "stop heard"),
    ]
    assert [e.time_ns for e in source.events] == [500 * MS, 1000 * MS, 2500 * MS], (
        "the listener's times: each heard in the frame that ends at its time"
    )
    assert lines == [
        "voice drive accepted: took the drive",
        "voice stop accepted: halted",
        "voice drive ended: stopped by voice",
    ], "the listener's own halt comes with its stop: no halt nobody ordered"
    assert max(watch.lit.values()) == pytest.approx(1.0), "the LED was lit"
    moved = {now: pose[0] - start[0] for now, pose in watch.poses.items()}
    assert all(abs(x) < 1e-3 for now, x in moved.items() if now <= 1000 * MS), (
        "still until the tick that took the move, at the move's time"
    )
    assert moved[2500 * MS] > 0.1, "it drove forward"
    np.testing.assert_allclose(watch.poses[4000 * MS], watch.poses[3000 * MS], atol=1e-3)
    frames = recognizer.frames
    assert all(frame.dropped == 0 for frame in frames)
    assert all(a.end_ns == b.timestamp_ns for a, b in zip(frames, frames[1:], strict=False))


def test_through_the_arbiter_a_slow_recogniser_halts_the_robot_before_it_moves():
    # VOICE-1's third run: 30 ms of recognition for each 20 ms frame.
    with robot(seed=3) as bot:
        start = bot.true_pose()
        source, lines, watch, _ = speak_to(bot, DEMO_SCRIPT, delay_ns=30 * MS)
    first = source.events[0]
    assert first.action == Action.HALT and first.reason.startswith("recognition")
    assert first.time_ns < 1000 * MS, "behind by more than 250 ms before the move is heard"
    move = next(e for e in source.events if e.transcript and e.transcript.text == "robot forward")
    assert (move.action, move.reason) == (Action.IGNORE, LISTENER_FAILING)
    halts = [e.reason for e in source.events if e.action == Action.HALT]
    assert halts == [first.reason, "stop heard"], "one failure halt; the spoken stop recorded too"
    assert lines == [
        "drive stop accepted: halted outside the arbiter",  # the lag: a failure, not voice's
        "voice stop accepted: already halted",  # the stop, heard at 3.51 s: voice's
    ]
    assert all(abs(pose[0] - start[0]) < 1e-3 for pose in watch.poses.values()), "never moved"


class Hangs:
    """The listening world until ``at_ns``, then the robot alone: from then on the listener finishes
    no frame, as when its recogniser hangs on its own thread, and the runner ticks on."""

    def __init__(self, listening, bot, at_ns):
        self._listening, self._bot, self._at_ns = listening, bot, at_ns

    @property
    def clock(self):
        return self._bot.clock

    def advance(self, duration_ns):
        if self._bot.clock.now_ns() < self._at_ns:
            self._listening.advance(duration_ns)
        else:
            self._bot.advance(duration_ns)


def test_a_hung_recogniser_stops_a_forward_lease_within_stale_ns_a_tick_and_a_ramp():
    settings, period_ns, hang_ns = VoiceSettings(), 50 * MS, 1500 * MS
    with robot(seed=3) as bot:
        inbox = Inbox()
        mic = VirtualMicrophone(bot.clock, noise=MotorNoise(bot.wheel_rim_speeds, bot.spawn_rng()))
        recognizer = ScriptedRecognizer([Transcript("robot forward", 0.9, True, 1000 * MS)])
        listener = VoiceListener(bot.drive, bot.clock, post=inbox.post)
        source = VoiceSource(settings)
        arbitrated = ArbiterStep({"voice": (Priority.USER, source)})
        watch = Watch(arbitrated, bot)
        run_virtual(
            watch,
            HardwareBundle(drive=bot.drive),
            Hangs(listening_world(bot, mic, recognizer, listener), bot, hang_ns),
            RunParams(period_ns=period_ns),
            inbox=inbox,
            max_ns=3000 * MS,
        )
        max_accel = bot.params.max_accel
    x = {now: pose[0] for now, pose in watch.poses.items()}
    v = settings.forward_speed
    bound = v * (settings.max_lag_ns + period_ns) / 1e9 + v**2 / (2 * max_accel)
    travelled = x[2950 * MS] - x[hang_ns]
    assert v * settings.max_lag_ns / 1e9 < travelled <= bound + 0.005, (
        "driven on for stale_ns, at most a tick more, then ramped down"
    )
    assert x[2950 * MS] == pytest.approx(x[2500 * MS], abs=1e-3), "at rest"
    assert source.events[-1].action == Action.LEASE_END
    assert source.events[-1].reason.startswith("voice not listening: recognition")
    lines = [decision_line(d).split("s  ", 1)[1] for d in arbitrated.arbiter.decisions()]
    assert lines == ["voice drive accepted: took the drive", "voice drive ended: stopped sending"]


def test_the_keys_lift_a_slow_recognisers_halt_and_drive_while_voice_still_lags():
    # The same slow recogniser, with the keys: Home at 1 s, Up at 1.5 s. Voice never catches up
    # (its buffer overflows from about 2 s on) and halts the keys no more for it; the stop it hears
    # at 3.51 s is spoken, and halts them. The slow listener's waits end each tick about 10 ms late.
    from rl_hardware.led import Pattern
    from rl_hardware.virtual.key_script import KEYS
    from rl_hardware.virtual.keys import KeySource, KeyTarget

    with robot(seed=3) as bot:
        start = bot.true_pose()
        inbox = Inbox()
        for at_ms, key in [(1000, "resume"), (1500, "forward")]:
            bot.clock.schedule(at_ms * MS, lambda code=KEYS[key]: inbox.post(code))
        mic = VirtualMicrophone(bot.clock, noise=MotorNoise(bot.wheel_rim_speeds, bot.spawn_rng()))
        recognizer = ScriptedRecognizer(DEMO_SCRIPT, clock=bot.clock, delay_ns=30 * MS)
        listener = VoiceListener(bot.drive, bot.clock, post=inbox.post)
        source = VoiceSource()
        keys = KeySource(KeyTarget(max_v=bot.params.max_wheel_speed), Pattern.blink(5.0), None)
        step = ArbiterStep({"keys": (Priority.USER, keys), "voice": (Priority.USER, source)})
        run_virtual(
            step,
            HardwareBundle(drive=bot.drive),
            listening_world(bot, mic, recognizer, listener),
            RunParams(period_ns=50 * MS),
            inbox=inbox,
            max_ns=4050 * MS,
        )
        moved = bot.true_pose()[0] - start[0]
    lines = [decision_line(d) for d in step.arbiter.decisions()]
    assert lines == [
        "   0.65 s  drive stop accepted: halted outside the arbiter",
        "   1.01 s  keys resume accepted: resumed",
        "   1.51 s  keys drive accepted: took the drive",
        "   3.51 s  voice stop accepted: halted",
        "   3.51 s  keys drive ended: stopped by voice",
    ], "lifted by the keys' Home; no failure halts the keys again, the spoken stop does"
    halts = [e.reason for e in source.events if e.action == Action.HALT]
    assert halts == ["recognition 260 ms behind the microphone", "stop heard"]
    assert moved > 0.05, "the keys drove it forward"


def test_keys_voice_and_the_explorer_share_the_robot_and_the_exploration_completes():
    # seed 1's room (VR-5 explores it alone in 41.4 s). Voice turns at 2 s, stops at 8 s, the keys'
    # Home is refused at 8.5 s, voice resumes at 9 s, turns again at 12 s, and the keys take that
    # lease over at 12.5 s (Up) and let go at 13 s (Down).
    from rl_hardware.led import Pattern
    from rl_hardware.virtual import explore as explore_module
    from rl_hardware.virtual.hardware import SimHardware
    from rl_hardware.virtual.key_script import KEYS
    from rl_hardware.virtual.keys import KeySource, KeyTarget

    script = [
        Transcript("robot turn left", 0.9, True, 2000 * MS),
        Transcript("stop", 0.9, True, 8000 * MS),
        Transcript("robot resume", 0.9, True, 9000 * MS),
        Transcript("robot turn left", 0.9, True, 12000 * MS),
    ]
    layout, robot_seed, params = seeded_room(1)
    with SimHardware.build(layout.arena, layout.start, params, seed=robot_seed) as hardware:
        bot = hardware.robot
        explorer = explore_module.exploring_step(hardware, layout.start, layout.arena)
        inbox = Inbox()
        for at_ms, key in [(8500, "resume"), (12500, "forward"), (13000, "back")]:
            bot.clock.schedule(at_ms * MS, lambda code=KEYS[key]: inbox.post(code))
        mic = VirtualMicrophone(bot.clock, noise=MotorNoise(bot.wheel_rim_speeds, bot.spawn_rng()))
        listener = VoiceListener(bot.drive, bot.clock, post=inbox.post)
        keys = KeySource(KeyTarget(max_v=bot.params.max_wheel_speed), Pattern.blink(5.0), None)
        step = ArbiterStep(
            {
                "keys": (Priority.USER, keys),
                "voice": (Priority.USER, VoiceSource()),
                "explore": (Priority.AUTONOMY, explorer),
            }
        )
        run_virtual(
            step,
            hardware.bundle,
            listening_world(bot, mic, ScriptedRecognizer(script), listener),
            RunParams(),
            inbox=inbox,
            max_ns=120_000 * MS,
            until=lambda: explore_module.finished(explorer, bot.drive),
        )
        ended_ns = bot.clock.now_ns()
    lines = [
        decision_line(d)
        for d in step.arbiter.decisions()
        if not (d.source == "explore" and d.outcome.value == "refused")
    ]
    assert lines[1:] == [
        "   2.00 s  explore drive ended: taken by voice",
        "   2.00 s  voice drive accepted: took the drive from explore",
        "   4.00 s  voice drive ended: stopped sending",
        "   4.00 s  explore drive accepted: took the drive",
        "   8.00 s  voice stop accepted: halted",
        "   8.00 s  explore drive ended: stopped by voice",
        "   8.50 s  keys resume refused: held by voice (user)",
        "   9.00 s  voice resume accepted: resumed",
        "   9.10 s  explore drive accepted: took the drive",
        "  12.00 s  explore drive ended: taken by voice",
        "  12.00 s  voice drive accepted: took the drive from explore",
        "  12.50 s  voice drive ended: taken by keys",
        "  12.50 s  keys drive accepted: took the drive from voice",
        "  12.50 s  voice drive refused: forfeited to keys: a new command takes it back",
        "  13.00 s  keys drive ended: stopped sending",
        "  13.00 s  explore drive accepted: took the drive",
    ], "the voice lease the keys took over does not drive again: the explorer does"
    assert explorer.ended and ended_ns < 120_000 * MS, "the exploration completed"

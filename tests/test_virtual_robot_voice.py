"""The virtual robot spoken to: its wheels' rim speeds, the microphone's random stream, and voice
commands heard through the virtual microphone with motor noise (docs/usage.md, Voice commands)."""

import numpy as np
import pytest

from rl_hardware.audio.pcm import samples
from rl_hardware.audio.virtual_microphone import MotorNoise, VirtualMicrophone
from rl_hardware.led import Led
from rl_hardware.virtual import robot as robot_module
from rl_hardware.voice.dispatcher import Action, VoiceDispatcher, listen
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.speech import Transcript
from tests.helpers import needs_mujoco
from tests.virtual_helpers import MODELS, MS, drive_for, led_colour, model_robot, robot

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

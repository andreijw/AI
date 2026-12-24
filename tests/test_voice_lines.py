"""Voice's lines as the tools print them (rl_hardware.voice.lines): the listen tool and the virtual
robot's ``--voice`` share them. Portable: no MuJoCo, no Vosk."""

import pytest

from rl_hardware.runtime import Sensors
from rl_hardware.voice.events import Action, Heard, Listened, VoiceEvent, VoiceFault, VoiceHalt
from rl_hardware.voice.intents import Direction, Move
from rl_hardware.voice.lines import VoiceLog, after_speech_ns, at, speech_delay, voice_line
from rl_hardware.voice.source import VoiceSource
from rl_hardware.voice.speech import Transcript

MS = 1_000_000


def test_a_time_is_seconds_since_the_start_in_seven_columns():
    assert at(1_500 * MS, 500 * MS) == "   1.00 s"
    assert at(12_340 * MS, 0) == "  12.34 s"


def test_the_delay_after_the_speech_needs_its_end():
    said = Transcript("stop", 0.95, True, 1_360 * MS, 500 * MS)
    assert after_speech_ns(said, 1_360 * MS) == 860 * MS
    assert speech_delay(said, 1_360 * MS) == "  0.86 s after the speech ended"
    unknown = Transcript("stop", 0.95, True, 1_360 * MS)  # no end of speech
    assert after_speech_ns(unknown, 1_360 * MS) is None
    assert speech_delay(unknown, 1_360 * MS) == ""


@pytest.mark.parametrize(
    ("event", "line"),
    [
        (
            VoiceEvent(
                1_000 * MS,
                Action.MOVE,
                "forward for 3 s",
                Transcript("robot forward", 0.9, True, 1_000 * MS),
            ),
            '   1.00 s  move      forward for 3 s  ("robot forward" conf 0.90)',
        ),
        (
            VoiceEvent(2_500 * MS, Action.HALT, "stop heard", Transcript("stop", None, False, 0)),
            '   2.50 s  halt      stop heard  ("stop")',
        ),
        (
            VoiceEvent(
                1_360 * MS,
                Action.HALT,
                "stop heard again: already halted",
                Transcript("stop", 0.95, True, 1_360 * MS, 500 * MS),
            ),
            '   1.36 s  halt      stop heard again: already halted  ("stop" conf 0.95)'
            "  0.86 s after the speech ended",
        ),
        (
            VoiceEvent(4_000 * MS, Action.LEASE_END, "lease over"),
            "   4.00 s  lease_end lease over",
        ),
    ],
    ids=["move", "unscored", "with its delay", "no transcript"],
)
def test_a_voice_line_is_time_action_reason_and_what_was_heard(event, line):
    assert voice_line(event) == line


def test_a_voice_line_is_timed_from_its_start():
    event = VoiceEvent(1_500 * MS, Action.LIGHTS, "on")
    assert voice_line(event, 500 * MS) == "   1.00 s  lights    on"


def test_a_voice_log_hands_each_event_over_once():
    events = [VoiceEvent(0, Action.LIGHTS, "on")]
    log = VoiceLog(events)
    assert log.new(()) == (events[:1], [])
    assert log.new(()) == ([], [])
    events.append(VoiceEvent(MS, Action.LIGHTS, "off"))
    assert log.new(()) == (events[1:], [])


def test_a_stop_heard_again_while_halted_is_given_as_already_halted():
    said = Transcript("stop", 0.9, True, 300 * MS)
    log = VoiceLog([])
    new, again = log.new([VoiceHalt(300 * MS, "stop heard", said), Listened(300 * MS)])
    assert new == []
    assert again == [VoiceEvent(300 * MS, Action.HALT, "stop heard again: already halted", said)]


def test_the_first_failure_while_voices_stop_holds_is_given_as_already_halted():
    log = VoiceLog([])
    posted = [VoiceFault(MS, "audio lost", True), VoiceFault(2 * MS, "audio lost", False)]
    assert log.new(posted) == ([], [VoiceEvent(MS, Action.HALT, "audio lost: already halted")])


def test_a_recorded_stop_or_failure_is_not_given_again():
    said = Transcript("stop", 0.9, True, 300 * MS)
    events = [
        VoiceEvent(300 * MS, Action.HALT, "stop heard", said),
        VoiceEvent(400 * MS, Action.HALT, "audio lost"),
    ]
    posted = [VoiceHalt(300 * MS, "stop heard", said), VoiceFault(400 * MS, "audio lost", True)]
    assert VoiceLog(events).new(posted) == (events, [])


def test_a_voice_log_follows_a_voice_source():
    source = VoiceSource()
    log = VoiceLog(source.events)
    forward = Transcript("robot forward", 0.9, True, 100 * MS)
    source.step(100 * MS, Sensors(events=(Heard(100 * MS, forward, Move(Direction.FORWARD)),)))
    new, again = log.new(())
    assert [voice_line(event) for event in new] == [
        '   0.10 s  move      forward for 3 s  ("robot forward" conf 0.90)'
    ]
    assert again == []
    stop = Transcript("stop", 0.9, True, 200 * MS)
    source.step(200 * MS, Sensors(events=(VoiceHalt(200 * MS, "stop heard", stop),)))
    source.step(
        300 * MS, Sensors(drive_halted=True, events=(VoiceHalt(300 * MS, "stop heard", stop),))
    )
    new, again = log.new([VoiceHalt(300 * MS, "stop heard", stop)])
    assert [event.reason for event in new] == ["stop heard"]
    assert [event.reason for event in again] == ["stop heard again: already halted"]

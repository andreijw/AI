"""rl_hardware.voice.speech and fake_speech: a transcript, and the scripted recogniser that stands in
for a model."""

import pytest

from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.voice.fake_speech import FrameSeen, ScriptedRecognizer
from rl_hardware.voice.speech import SpeechRecognizer, Transcript
from tests.voice_doubles import ClockMicrophone

MS = 1_000_000


def test_the_scripted_recogniser_is_a_recogniser():
    assert isinstance(ScriptedRecognizer([]), SpeechRecognizer)


def test_the_scripted_recogniser_delivers_each_transcript_with_the_first_frame_ending_after_it():
    clock = VirtualClock()
    mic = ClockMicrophone(clock)
    first = Transcript("robot lights on", 0.9, True, 10 * MS)
    second = Transcript("stop", None, False, 20 * MS)
    third = Transcript("robot forward", 0.8, True, 50 * MS)
    recognizer = ScriptedRecognizer([first, second, third])
    results = [recognizer.accept(mic.read(320)) for _ in range(4)]
    assert results == [[first, second], [], [third], []], "due at or before the frame's end"


def test_the_scripted_recogniser_records_the_frames_it_was_given():
    clock = VirtualClock()
    mic = ClockMicrophone(clock)
    recognizer = ScriptedRecognizer([], keep_pcm=True)
    recognizer.accept(mic.read(320))
    mic.lose(160)
    recognizer.accept(mic.read(320))
    assert recognizer.frames == [
        FrameSeen(0, 20 * MS, 320, 0),
        FrameSeen(30 * MS, 50 * MS, 320, 160),
    ]
    assert recognizer.pcm == [bytes(640), bytes(640)]


def test_the_scripted_recogniser_keeps_no_audio_unless_asked():
    clock = VirtualClock()
    recognizer = ScriptedRecognizer([])
    recognizer.accept(ClockMicrophone(clock).read(320))
    assert recognizer.pcm == []


def test_a_scripted_recogniser_that_records_no_frames_keeps_none_and_still_hears():
    clock = VirtualClock()
    said = Transcript("robot forward", 0.9, True, 10 * MS)
    recognizer = ScriptedRecognizer([said], record_frames=False)
    assert recognizer.accept(ClockMicrophone(clock).read(320)) == [said]
    assert recognizer.frames == [] and recognizer.pcm == []


def test_a_scripted_recogniser_cannot_keep_audio_without_its_frames():
    with pytest.raises(ValueError, match="keep_pcm needs record_frames"):
        ScriptedRecognizer([], record_frames=False, keep_pcm=True)


def test_the_scripted_recogniser_sleeps_its_delay_on_the_clock():
    clock = VirtualClock()
    recognizer = ScriptedRecognizer([], clock=clock, delay_ns=30 * MS)
    recognizer.accept(ClockMicrophone(clock).read(320))
    assert clock.now_ns() == 50 * MS


def test_the_scripted_recogniser_refuses_a_bad_script_or_delay():
    with pytest.raises(ValueError, match="time order"):
        ScriptedRecognizer([Transcript("a", None, True, 2), Transcript("b", None, True, 1)])
    with pytest.raises(ValueError, match="clock"):
        ScriptedRecognizer([], delay_ns=1)
    with pytest.raises(ValueError, match="negative"):
        ScriptedRecognizer([], clock=VirtualClock(), delay_ns=-1)


def test_resetting_the_scripted_recogniser_keeps_its_script():
    clock = VirtualClock()
    transcript = Transcript("stop", None, True, 30 * MS)
    recognizer = ScriptedRecognizer([transcript])
    mic = ClockMicrophone(clock)
    recognizer.accept(mic.read(320))
    recognizer.reset()
    assert recognizer.accept(mic.read(320)) == [transcript], "the script is keyed on time"


def test_a_transcript_built_without_the_speech_end_does_not_know_it():
    transcript = Transcript("stop", 0.9, True, 5)
    assert transcript.speech_end_ns is None
    assert Transcript("stop", 0.9, True, 5, 3).speech_end_ns == 3

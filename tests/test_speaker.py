"""rl_hardware.audio.speaker and fake_speaker: clips, the log of when the robot sounded, and the fake
speaker the player's tests and the virtual robot use."""

import pytest

from rl_hardware.audio.fake_speaker import FakeSpeaker, Played
from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat
from rl_hardware.audio.speaker import Clip, SoundLog, Speaker, SpeakerError
from rl_hardware.fake_gpio import VirtualClock
from tests.runtime_helpers import MS, S, clip

# --- Clip ----------------------------------------------------------------------------------------


def test_a_clips_duration_is_its_samples_at_its_rate():
    assert Clip(bytes(2 * 800), AudioFormat(8_000)).duration_ns == 100 * MS
    assert Clip(b"", DEFAULT_FORMAT).duration_ns == 0


def test_a_clip_of_an_odd_byte_count_is_refused():
    with pytest.raises(ValueError, match="3 bytes"):
        Clip(bytes(3), DEFAULT_FORMAT)


# --- SoundLog ------------------------------------------------------------------------------------


def test_the_log_covers_an_open_window_and_its_tail_only():
    log = SoundLog(tail_ns=500 * MS)
    assert not log.covers(0)
    log.started(1 * S)
    assert not log.covers(1 * S - 1), "before the sound"
    assert log.covers(1 * S)
    assert log.covers(100 * S), "still open"
    log.ended(2 * S)
    assert log.covers(2 * S + 500 * MS), "the tail's last instant"
    assert not log.covers(2 * S + 500 * MS + 1)


def test_starting_while_open_keeps_one_window_that_one_end_closes():
    log = SoundLog(tail_ns=0)
    log.started(1 * S)
    log.started(2 * S)
    log.ended(3 * S)
    assert log.covers(1 * S), "the first start is the window's"
    assert not log.covers(4 * S), "no window is left open"


def test_ending_with_nothing_open_opens_no_tail():
    log = SoundLog()
    log.ended(1 * S)
    assert not log.covers(1 * S)
    log.started(2 * S)
    log.ended(3 * S)
    log.ended(10 * S)
    assert not log.covers(10 * S), "a second end does not move the window"


def test_the_log_keeps_earlier_windows_for_late_transcripts():
    log = SoundLog(tail_ns=0)
    for start in (1, 3):
        log.started(start * S)
        log.ended((start + 1) * S)
    assert log.covers(1500 * MS) and log.covers(3500 * MS) and not log.covers(2500 * MS)


def test_sounds_restarted_again_and_again_stay_one_window_and_keep_the_first_start():
    """A clip sent every tick ends and starts the window each time: the history must not fill up
    and forget when the sound began."""
    log = SoundLog()
    log.started(0)
    for tick in range(1, 201):  # 20 s, far more than the windows the log keeps
        log.ended(tick * 100 * MS)
        log.started(tick * 100 * MS)
    log.ended(21 * S)
    assert log.covers(0) and log.covers(1 * S) and log.covers(21 * S)


def test_a_sound_at_the_tails_last_instant_still_reopens_the_window():
    log = SoundLog(tail_ns=500 * MS)
    now = 0
    for _ in range(100):  # each sound starts as the last one's tail ends
        log.started(now)
        log.ended(now + 100 * MS)
        now += 600 * MS
    assert log.covers(0), "one window, from the first start"


def test_a_sound_after_the_tail_gets_a_window_of_its_own():
    log = SoundLog(tail_ns=500 * MS)
    for start in (0, 2):
        log.started(start * S)
        log.ended((start + 1) * S)
    assert log.covers(1500 * MS) and not log.covers(1500 * MS + 1), "the gap is not covered"
    assert log.covers(2 * S)


def test_the_logs_default_tail_is_half_a_second():
    log = SoundLog()
    log.started(0)
    log.ended(0)
    assert log.covers(500 * MS) and not log.covers(500 * MS + 1)


@pytest.mark.parametrize("tail", [-1, 0.5])
def test_a_tail_that_is_no_whole_number_of_nanoseconds_from_zero_is_refused(tail):
    with pytest.raises(ValueError, match="tail_ns"):
        SoundLog(tail_ns=tail)


# --- FakeSpeaker ---------------------------------------------------------------------------------


def test_the_fake_speaker_records_each_clip_with_its_time_and_plays_it_for_its_length():
    clock = VirtualClock()
    speaker = FakeSpeaker(clock)
    assert isinstance(speaker, Speaker)
    assert speaker.format == DEFAULT_FORMAT and not speaker.poll()
    clock.sleep_ns(2 * S)
    sound = clip(0.5)
    speaker.play(sound)
    assert speaker.played == [Played(2 * S, sound, None)]
    clock.sleep_ns(500 * MS - 1)
    assert speaker.poll()
    clock.sleep_ns(1)
    assert not speaker.poll()
    speaker.stop()
    assert speaker.played[0].cut_ns is None, "it had ended: nothing was cut"


@pytest.mark.parametrize("cut", ["stop", "play", "close"])
def test_the_fake_speaker_records_when_a_clip_was_cut(cut):
    clock = VirtualClock()
    speaker = FakeSpeaker(clock)
    speaker.play(clip(1.0))
    clock.sleep_ns(200 * MS)
    if cut == "play":
        speaker.play(clip(1.0))
    else:
        speaker.stop() if cut == "stop" else speaker.close()
    assert speaker.played[0].cut_ns == 200 * MS


def test_the_fake_speaker_refuses_a_clip_in_another_format_naming_the_way_to_make_one():
    speaker = FakeSpeaker(VirtualClock())
    with pytest.raises(ValueError, match="load_clip"):
        speaker.play(clip(0.1, AudioFormat(48_000)))
    assert speaker.played == []


def test_a_closed_fake_speaker_fails():
    with FakeSpeaker(VirtualClock()) as speaker:
        pass
    with pytest.raises(SpeakerError, match="closed"):
        speaker.play(clip())


@pytest.mark.parametrize("call", ["play", "poll", "stop"])
def test_the_fake_speaker_can_be_made_to_fail(call):
    speaker = FakeSpeaker(VirtualClock())
    speaker.errors[call] = SpeakerError("busy")
    with pytest.raises(SpeakerError, match="busy"):
        {"play": lambda: speaker.play(clip()), "poll": speaker.poll, "stop": speaker.stop}[call]()


def test_a_hung_fake_speaker_never_finishes():
    clock = VirtualClock()
    speaker = FakeSpeaker(clock)
    speaker.hang = True
    speaker.play(clip(0.1))
    clock.sleep_ns(100 * S)
    assert speaker.poll()
    speaker.stop()
    assert not speaker.poll()

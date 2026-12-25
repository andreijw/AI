"""rl_hardware.runtime.sound and the runner's sounds: a clip from a step's outputs played on the
bundle's speaker without blocking, cut by a new clip, Silence or the run's end, and every time it
sounded logged so voice can ignore it. A speaker's failure never ends the run."""

import warnings

import pytest

from rl_hardware.audio.fake_speaker import FakeSpeaker
from rl_hardware.audio.speaker import SoundLog, SpeakerError
from rl_hardware.runtime import (
    HardwareBundle,
    Outputs,
    RunParams,
    Silence,
    SoundPlayer,
    run_robot,
    run_virtual,
)
from tests.runtime_helpers import (
    MS,
    PERIOD_NS,
    ClockWorld,
    RecordingLight,
    RecordingStep,
    S,
    SpyDrive,
    clip,
)

PARAMS = RunParams(period_ns=PERIOD_NS)
TAIL = 500 * MS


def player_on(clock, speaker=None):
    speaker = FakeSpeaker(clock) if speaker is None else speaker
    log = SoundLog(tail_ns=TAIL)
    return SoundPlayer(speaker, log), speaker, log


def tick_until(player, clock, end_ns):
    """Tick every period up to and including ``end_ns``."""
    while clock.now_ns() < end_ns:
        clock.sleep_ns(PERIOD_NS)
        player.tick(clock.now_ns())


def closed_after(log, end_ns):
    """The log covers the tail after ``end_ns`` and nothing later: no window is left open."""
    return log.covers(end_ns + TAIL) and not log.covers(end_ns + TAIL + 1)


# --- The player ----------------------------------------------------------------------------------


def test_a_clip_plays_from_its_tick_until_the_tick_at_its_end():
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    player.start(clip(1.0), 0)
    assert speaker.played[0].start_ns == 0 and player.playing
    tick_until(player, clock, 900 * MS)
    assert player.playing
    tick_until(player, clock, 1 * S)
    assert not player.playing and player.failures == 0
    assert closed_after(log, 1 * S)


def test_a_new_clip_cuts_the_one_playing_and_its_end_closes_the_log():
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    player.start(clip(1.0), 0)
    tick_until(player, clock, 300 * MS)
    player.start(clip(0.2), clock.now_ns())
    assert speaker.played[0].cut_ns == 300 * MS
    tick_until(player, clock, 500 * MS)
    assert not player.playing and closed_after(log, 500 * MS)


def test_the_old_clip_is_cut_even_when_the_new_one_fails_to_play():
    """Else the old one would sound on with the log closed, and voice would hear it."""
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    player.start(clip(1.0), 0)
    tick_until(player, clock, 200 * MS)
    speaker.errors["play"] = SpeakerError("busy")
    player.start(clip(1.0), clock.now_ns())
    assert speaker.played[0].cut_ns == 200 * MS and not player.playing
    assert closed_after(log, 200 * MS)


def test_stop_cuts_the_clip_and_closes_the_log():
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    player.start(clip(1.0), 0)
    tick_until(player, clock, 200 * MS)
    player.stop(clock.now_ns())
    assert speaker.played[0].cut_ns == 200 * MS and not player.playing
    assert closed_after(log, 200 * MS)


def test_stop_with_nothing_playing_opens_no_tail():
    clock = ClockWorld().clock
    player, _, log = player_on(clock)
    player.stop(1 * S)
    assert not log.covers(1 * S)


@pytest.mark.parametrize("call", ["play", "poll", "stop"])
def test_a_speaker_that_fails_is_counted_and_the_log_closes(call):
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    speaker.errors[call] = SpeakerError(f"{call} failed")
    player.start(clip(1.0), 0)
    if call == "poll":
        player.tick(0)
    elif call == "stop":
        player.stop(0)
    assert not player.playing
    assert player.failures == 1 and str(player.last_error) == f"{call} failed"
    assert closed_after(log, 0)


def test_a_speaker_that_fails_to_play_is_told_to_stop():
    """It may have started to sound before it failed: nothing may sound once the log has closed."""
    clock = ClockWorld().clock

    class Counting(FakeSpeaker):
        stops = 0

        def stop(self):
            self.stops += 1
            super().stop()

    speaker = Counting(clock)
    player, _, log = player_on(clock, speaker)
    speaker.errors["play"] = SpeakerError("busy")
    player.start(clip(1.0), 0)
    assert speaker.stops == 1
    assert player.failures == 1 and closed_after(log, 0)


def test_a_speaker_that_fails_while_polled_is_told_to_stop():
    clock = ClockWorld().clock
    player, speaker, _ = player_on(clock)
    player.start(clip(1.0), 0)
    speaker.errors["poll"] = SpeakerError("gone")
    player.tick(0)
    assert speaker.played[0].cut_ns == 0, "nothing may sound once the log has closed"


@pytest.mark.parametrize("call", ["play", "poll", "stop"])
def test_any_other_error_of_the_speaker_is_raised_with_the_log_closed(call):
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    speaker.errors[call] = OSError("a bug")
    with pytest.raises(OSError, match="a bug"):
        player.start(clip(1.0), 0)
        if call == "poll":
            player.tick(0)
        elif call == "stop":
            player.stop(0)
    assert not player.playing and closed_after(log, 0)


def test_a_clip_in_another_format_is_raised_with_the_log_closed():
    from rl_hardware.audio.microphone import AudioFormat

    clock = ClockWorld().clock
    player, _, log = player_on(clock)
    with pytest.raises(ValueError, match="load_clip"):
        player.start(clip(0.1, AudioFormat(8_000)), 0)
    assert not player.playing and closed_after(log, 0)


def test_a_speaker_still_playing_a_second_past_the_clips_end_is_cut_and_counted():
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    speaker.hang = True
    player.start(clip(0.5), 0)
    tick_until(player, clock, 1400 * MS)
    assert player.playing and player.failures == 0
    tick_until(player, clock, 1500 * MS)
    assert not player.playing and player.failures == 1
    assert "1 s past" in str(player.last_error)
    assert speaker.played[0].cut_ns == 1500 * MS and closed_after(log, 1500 * MS)


def test_a_hung_speaker_that_cannot_be_stopped_still_closes_the_log():
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    speaker.hang = True
    player.start(clip(0.5), 0)
    speaker.errors["stop"] = OSError("a bug")
    with pytest.raises(OSError, match="a bug"):
        tick_until(player, clock, 1500 * MS)
    assert not player.playing and closed_after(log, 1500 * MS)


def test_the_log_stays_open_while_a_speaker_that_could_not_be_stopped_still_plays():
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    player.start(clip(2.0), 0)
    speaker.errors["stop"] = SpeakerError("stuck")
    player.stop(0)
    assert not player.playing
    tick_until(player, clock, 1900 * MS)
    assert log.covers(1900 * MS) and player.failures == 2  # the stop, and still playing 1 s on
    tick_until(player, clock, 2 * S)  # it ends by itself
    assert closed_after(log, 2 * S)


def test_a_speaker_still_playing_a_second_after_a_cut_is_counted_once_each_time():
    clock = ClockWorld().clock
    player, speaker, log = player_on(clock)
    speaker.hang = True
    speaker.errors["stop"] = SpeakerError("stuck")
    player.start(clip(2.0), 0)
    player.stop(0)
    assert player.failures == 1  # the stop that failed
    tick_until(player, clock, 900 * MS)
    assert player.failures == 1
    tick_until(player, clock, 1 * S)
    assert player.failures == 2 and "1 s after it was cut" in str(player.last_error)
    player.stop(clock.now_ns())  # asking again is no new cut
    tick_until(player, clock, 5 * S)
    assert player.failures == 3 and log.covers(5 * S), "the stop's, and still shut"
    speaker.hang = False
    tick_until(player, clock, 6 * S)
    speaker.hang = True
    player.start(clip(2.0), 6 * S)
    player.stop(6 * S)
    tick_until(player, clock, 7 * S)
    assert player.failures == 5 and "after it was cut" in str(player.last_error)


class DeafSpeaker(FakeSpeaker):
    """Says it plays while ``busy``, whatever it is told."""

    busy = True

    def poll(self):
        return self.busy


def deaf_player():
    clock = ClockWorld().clock
    speaker = DeafSpeaker(clock)
    player, _, _ = player_on(clock, speaker)
    return player, speaker, clock


def test_asking_a_deaf_speaker_to_stop_again_does_not_put_off_counting_it():
    player, _, clock = deaf_player()
    player.start(clip(2.0), 0)
    player.stop(0)
    while clock.now_ns() < 2 * S:
        tick_until(player, clock, clock.now_ns() + 500 * MS)
        player.stop(clock.now_ns())  # Silence
    assert player.failures == 1


def test_a_new_clip_cut_in_its_turn_is_counted_anew():
    player, _, clock = deaf_player()
    player.start(clip(2.0), 0)
    player.stop(0)
    tick_until(player, clock, 2 * S)
    player.start(clip(2.0), 2 * S)
    player.stop(2 * S)
    tick_until(player, clock, 2900 * MS)
    assert player.failures == 1
    tick_until(player, clock, 3 * S)
    assert player.failures == 2


def test_once_a_speaker_has_let_go_an_old_cut_is_forgotten():
    player, speaker, clock = deaf_player()
    player.start(clip(2.0), 0)
    player.stop(0)
    speaker.busy = False
    tick_until(player, clock, 5 * S)
    speaker.busy = True
    speaker.errors["play"] = SpeakerError("refused")  # no new clip, and the speaker plays on
    player.start(clip(2.0), 5 * S)
    tick_until(player, clock, 5900 * MS)
    assert player.failures == 1  # the refused clip
    tick_until(player, clock, 6 * S)
    assert player.failures == 2


def test_the_speaker_is_polled_every_tick_playing_or_not():
    """A cut speaker finishes releasing its device in a later poll."""
    clock = ClockWorld().clock

    class Counting(FakeSpeaker):
        polls = 0

        def poll(self):
            Counting.polls += 1
            return super().poll()

    player, _, _ = player_on(clock, Counting(clock))
    player.tick(0)
    player.tick(PERIOD_NS)
    assert Counting.polls == 2


# --- In the runner -------------------------------------------------------------------------------


def run_sounds(asks, *, ticks, speaker=True, runner="virtual", lights=None, drive=None, **kwargs):
    """Run a step that answers ``asks[index]`` on a bundle with a fake speaker."""
    world = ClockWorld()
    fake = FakeSpeaker(world.clock) if speaker else None
    bundle = HardwareBundle(
        drive=SpyDrive() if drive is None else drive, speaker=fake, lights=lights or {}
    )
    step = RecordingStep(lambda index, now_ns, sensors: asks.get(index, Outputs()))
    max_ns = ticks * PERIOD_NS
    if runner == "virtual":
        report = run_virtual(step, bundle, world, PARAMS, max_ns=max_ns, **kwargs)
    else:
        report = run_robot(step, bundle, PARAMS, clock=world.clock, max_ns=max_ns, **kwargs)
    return report, fake, bundle


def test_a_steps_sound_plays_on_the_speaker_and_is_logged():
    sound = clip(0.2)
    report, speaker, bundle = run_sounds({1: Outputs(sound=sound)}, ticks=20)
    assert [(p.start_ns, p.clip, p.cut_ns) for p in speaker.played] == [(PERIOD_NS, sound, None)]
    assert bundle.sound_log.covers(PERIOD_NS) and not bundle.sound_log.covers(2 * S)
    assert report.sound_failures == 0 and not report.dropped


def test_outputs_without_a_sound_leave_it_playing_and_silence_cuts_it():
    _, speaker, _ = run_sounds({0: Outputs(sound=clip(1.0)), 3: Outputs(sound=Silence())}, ticks=20)
    assert speaker.played[0].cut_ns == 3 * PERIOD_NS


@pytest.mark.parametrize("runner", ["virtual", "robot"])
def test_the_runs_end_cuts_the_sound(runner):
    _, speaker, bundle = run_sounds({0: Outputs(sound=clip(10.0))}, ticks=3, runner=runner)
    assert speaker.played[0].cut_ns == 2 * PERIOD_NS, "as the last tick ends"
    assert not bundle.sound_log.covers(10 * S), "the log is closed"


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()])
def test_a_run_that_fails_cuts_the_sound(error):
    world = ClockWorld()
    speaker = FakeSpeaker(world.clock)
    bundle = HardwareBundle(drive=SpyDrive(), speaker=speaker)

    def respond(index, now_ns, sensors):
        if index == 1:
            raise error
        return Outputs(sound=clip(10.0))

    with pytest.raises(type(error)):
        run_virtual(RecordingStep(respond), bundle, world, PARAMS)
    assert speaker.played[0].cut_ns is not None


@pytest.mark.parametrize("error", [SpeakerError("stuck"), OSError("a bug")])
def test_a_speaker_that_fails_to_stop_still_leaves_the_robot_halted_and_dark(error):
    world = ClockWorld()
    speaker = FakeSpeaker(world.clock)
    speaker.errors["stop"] = error
    light = RecordingLight(world.clock)
    drive = SpyDrive()
    bundle = HardwareBundle(drive=drive, speaker=speaker, lights={"status": light})
    step = RecordingStep(lambda index, now_ns, sensors: Outputs(lights={"status": True}))

    def go():
        return run_virtual(step, bundle, world, PARAMS, max_ns=2 * PERIOD_NS)

    if isinstance(error, SpeakerError):
        with pytest.warns(RuntimeWarning, match="stuck") as said:
            assert go().sound_failures == 1
        assert said[0].filename == __file__, "warned at run_*'s caller, from the stop too"
    else:
        with pytest.raises(OSError, match="a bug"):
            go()
    assert drive.halted and light.writes[-1][1] is False


def test_the_drive_halts_before_the_speaker_stops():
    order = []

    class Drive(SpyDrive):
        def halt(self):
            order.append("drive")
            return super().halt()

    class Speaker(FakeSpeaker):
        def stop(self):
            order.append("speaker")
            super().stop()

    world = ClockWorld()
    bundle = HardwareBundle(drive=Drive(), speaker=Speaker(world.clock))
    run_virtual(RecordingStep(), bundle, world, PARAMS, max_ns=PERIOD_NS)
    assert order == ["drive", "speaker"]


def test_a_sound_on_the_tick_of_a_halt_still_plays():
    _, speaker, _ = run_sounds({0: Outputs(halt=True, sound=clip(0.1))}, ticks=3)
    assert len(speaker.played) == 1 and speaker.played[0].cut_ns is None


@pytest.mark.parametrize("call", ["play", "poll"])
def test_a_failing_speaker_is_counted_warned_of_once_and_the_run_goes_on(call):
    world = ClockWorld()
    speaker = FakeSpeaker(world.clock)
    speaker.errors[call] = SpeakerError("device busy")
    drive = SpyDrive()
    bundle = HardwareBundle(drive=drive, speaker=speaker)
    step = RecordingStep(lambda index, now_ns, sensors: Outputs(sound=clip(1.0)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = run_virtual(step, bundle, world, PARAMS, max_ns=3 * PERIOD_NS)
    assert report.ticks == 3 and report.sound_failures == 3
    said = [w for w in caught if "device busy" in str(w.message)]
    assert len(said) == 1 and said[0].filename == __file__, "warned once, at run_*'s caller"
    assert ("halt",) not in drive.calls[:-1], "only the run's end halts"


def test_a_robot_with_no_speaker_drops_sounds_and_says_so_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report, _, _ = run_sounds(
            {0: Outputs(sound=clip()), 1: Outputs(sound=Silence())}, ticks=3, speaker=False
        )
    assert report.dropped == {"speaker": 2}
    said = [w for w in caught if "no speaker" in str(w.message)]
    assert len(said) == 1 and said[0].filename == __file__


def test_a_bundle_has_no_speaker_or_microphone_unless_given_one_and_its_own_log():
    first, second = HardwareBundle(drive=SpyDrive()), HardwareBundle(drive=SpyDrive())
    assert first.speaker is None and first.microphone is None
    assert first.sound_log is not second.sound_log

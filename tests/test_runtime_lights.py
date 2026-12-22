"""rl_hardware.runtime.lights: an LED pattern that advances each tick, without blocking or a thread.

:meth:`Pattern.step_at <rl_hardware.led.Pattern.step_at>` is the schedule both :meth:`Led.play
<rl_hardware.led.Led.play>` and :class:`PatternPlayer` follow; the player is checked against what
``play`` writes on a fake chip.
"""

import threading

import pytest

from rl_hardware.fake_gpio import FakeChip, VirtualClock
from rl_hardware.led import Led, Pattern
from rl_hardware.runtime import HardwareBundle, Outputs, PatternPlayer, RunParams, run_virtual
from tests.runtime_helpers import MS, PERIOD_NS, ClockWorld, RecordingLight, RecordingStep, SpyDrive

# On 30 ms, off 20 ms, twice.
TWICE = Pattern(((True, 30 * MS), (False, 20 * MS)), repeat=2)


@pytest.mark.parametrize(
    ("elapsed_ms", "expected"),
    [
        (0, (True, 30)),
        (29, (True, 1)),
        (30, (False, 20)),  # a step ends where the next begins
        (49, (False, 1)),
        (50, (True, 30)),  # the second cycle
        (99, (False, 1)),
        (100, None),  # two cycles played: the pattern is over
        (10_000, None),
    ],
)
def test_step_at_is_the_step_in_force_and_the_time_left_in_it(elapsed_ms, expected):
    found = TWICE.step_at(elapsed_ms * MS)
    assert found == (None if expected is None else (expected[0], expected[1] * MS))


def test_an_endless_pattern_is_never_over_however_late():
    forever = Pattern.blink(2.0)  # 250 ms on, 250 ms off
    assert forever.step_at(10**15 + 100 * MS) == (True, 150 * MS)


def test_step_at_refuses_a_negative_time():
    with pytest.raises(ValueError, match="negative"):
        TWICE.step_at(-1)


def test_the_player_writes_what_led_play_writes_at_the_same_times():
    """``play`` on a fake chip is the reference: a player ticked every millisecond lights and
    darkens the LED at the same times."""
    clock = VirtualClock()
    with FakeChip(clock) as chip:
        Led.on_chip(chip, 5, clock).play(TWICE)
        writes = [(w.time_ns, w.value) for w in chip.writes]  # the first is the request, dark
    # play darkens the LED again at the end; the player writes changes only.
    played = [
        now_lit
        for before, now_lit in zip(writes, writes[1:], strict=False)
        if now_lit[1] != before[1]
    ]
    clock = VirtualClock()
    light = RecordingLight(clock)
    player = PatternPlayer(light)
    player.start(TWICE, clock.now_ns())
    while clock.now_ns() <= 120 * MS:
        player.tick(clock.now_ns())
        clock.sleep_ns(MS)
    assert light.writes == played


def test_a_pattern_advances_each_tick_without_blocking_or_a_thread():
    clock = VirtualClock()
    light = RecordingLight(clock)
    player = PatternPlayer(light)
    threads = threading.active_count()
    player.start(TWICE, 0)
    for now in (0, 10 * MS, 40 * MS, 60 * MS):
        clock.sleep_ns(now - clock.now_ns())
        player.tick(now)
        assert clock.now_ns() == now, "a tick must not wait on the clock"
    assert threading.active_count() == threads, "a tick must not start a thread"
    assert light.writes == [(0, True), (40 * MS, False), (60 * MS, True)], (
        "a write on each change only"
    )
    assert player.playing


def test_a_stalled_player_skips_to_the_step_in_force():
    clock = VirtualClock()
    light = RecordingLight(clock)
    player = PatternPlayer(light)
    player.start(Pattern(((True, 30 * MS), (False, 20 * MS))), 0)
    player.tick(0)
    clock.sleep_ns(145 * MS)  # 2 cycles and 45 ms: the off step of the third
    player.tick(clock.now_ns())
    assert light.writes == [(0, True), (145 * MS, False)], "no burst of catch-up writes"


def test_a_new_pattern_or_a_steady_value_replaces_the_one_playing():
    clock = VirtualClock()
    light = RecordingLight(clock)
    player = PatternPlayer(light)
    player.start(TWICE, 0)
    player.tick(0)
    clock.sleep_ns(10 * MS)
    player.set(False)
    assert not player.playing, "a steady value ends the pattern"
    clock.sleep_ns(30 * MS)
    player.tick(clock.now_ns())  # 40 ms: the old pattern would be off; nothing to write
    player.start(TWICE, clock.now_ns())
    player.tick(clock.now_ns())
    clock.sleep_ns(30 * MS)
    player.tick(clock.now_ns())
    assert light.writes == [(0, True), (10 * MS, False), (40 * MS, True), (70 * MS, False)], (
        "the new pattern starts from its own first step"
    )


def test_a_finished_pattern_leaves_the_light_dark():
    clock = VirtualClock()
    light = RecordingLight(clock)
    player = PatternPlayer(light)
    player.start(Pattern(((True, 10 * MS),), repeat=1), 0)
    player.tick(0)
    clock.sleep_ns(10 * MS)
    player.tick(clock.now_ns())
    assert light.writes == [(0, True), (10 * MS, False)]
    assert not player.playing


def test_lights_named_in_the_outputs_play_through_the_runner():
    world = ClockWorld()
    light = RecordingLight(world.clock)
    blink = Pattern(((True, PERIOD_NS), (False, PERIOD_NS)), repeat=2)
    step = RecordingStep(
        lambda index, now, sensors: Outputs(lights={"led": blink} if index == 0 else {})
    )
    bundle = HardwareBundle(drive=SpyDrive(), lights={"led": light})
    run_virtual(step, bundle, world, RunParams(period_ns=PERIOD_NS), max_ns=6 * PERIOD_NS)
    played = [(k * PERIOD_NS, k % 2 == 0) for k in range(4)]
    assert light.writes == [*played, (5 * PERIOD_NS, False)], (
        "on, off, on, off, and dark for good after: the pattern is a request, played on from there;"
        " the run's end writes dark once more, as its last tick ends"
    )


def test_a_pattern_finer_than_the_period_is_warned_once_and_counted():
    world = ClockWorld()
    fine = Pattern(((True, 10 * MS), (False, 10 * MS)))
    step = RecordingStep(lambda *_: Outputs(lights={"led": fine}))
    bundle = HardwareBundle(drive=SpyDrive(), lights={"led": RecordingLight(world.clock)})
    with pytest.warns(RuntimeWarning, match="shorter than the runner's period") as warned:
        report = run_virtual(
            step, bundle, world, RunParams(period_ns=PERIOD_NS), max_ns=3 * PERIOD_NS
        )
    assert len(warned) == 1, "warned once, not every tick"
    assert report.quantised_patterns == 3, "every such pattern is counted"


def test_a_steady_value_in_the_outputs_sets_the_light_at_once():
    world = ClockWorld()
    light = RecordingLight(world.clock)
    step = RecordingStep(lambda index, now, sensors: Outputs(lights={"led": index == 1}))
    bundle = HardwareBundle(drive=SpyDrive(), lights={"led": light})
    run_virtual(step, bundle, world, RunParams(period_ns=PERIOD_NS), max_ns=3 * PERIOD_NS)
    end = (2 * PERIOD_NS, False)  # the run's end writes it dark again, whatever was written
    assert light.writes == [(0, False), (PERIOD_NS, True), (2 * PERIOD_NS, False), end]

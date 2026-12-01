"""rl_navigation.hardware.hcsr04_device: an HC-SR04 module simulated at its trigger and echo pins."""

import dataclasses
import math

import numpy as np
import pytest

from rl_navigation.hardware.fake_gpio import FakeChip, VirtualClock
from rl_navigation.hardware.gpio import Edge, EdgeEvent, InputLine, OutputLine
from rl_navigation.hardware.hcsr04_device import (
    ECHO_LATENCY_NS,
    ECHO_TIMEOUT_NS,
    TRIGGER_MIN_NS,
    EchoScene,
    HcSr04Device,
    ScriptedEcho,
)
from rl_navigation.sim.echoes import ping
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.ultrasound import HC_SR04_MODEL, speed_of_sound

TRIGGER, ECHO = 23, 24
BOTH = frozenset({Edge.RISING, Edge.FALLING})
SECOND_NS = 1_000_000_000


def rig(source, **device_options) -> tuple[FakeChip, OutputLine, InputLine, HcSr04Device]:
    """A fake chip with a device on it, the trigger and echo lines a driver would hold, and the
    device."""
    chip = FakeChip(VirtualClock(start_ns=5_000))
    device = HcSr04Device(chip, TRIGGER, ECHO, source, **device_options)
    trigger = chip.request_output(TRIGGER, False, "test")
    return chip, trigger, chip.request_input(ECHO, BOTH, "test"), device


def fire(chip: FakeChip, trigger: OutputLine, high_ns: int = TRIGGER_MIN_NS) -> int:
    """Hold the trigger high for ``high_ns``; return the time of its falling edge."""
    trigger.set(True)
    chip.clock.sleep_ns(high_ns)
    trigger.set(False)
    return chip.clock.now_ns()


def edges_until(echo: InputLine, deadline_ns: int, chip: FakeChip) -> list[EdgeEvent]:
    """Every edge on the echo line until ``deadline_ns`` of virtual time."""
    found: list[EdgeEvent] = []
    while chip.clock.now_ns() < deadline_ns:
        found.extend(echo.read_edges(deadline_ns - chip.clock.now_ns()))
    return found


def round_trip_ns(range_m: float, temperature_c: float, relative_humidity: float = 50.0) -> int:
    return round(2.0 * range_m / speed_of_sound(temperature_c, relative_humidity) * SECOND_NS)


@pytest.mark.parametrize("temperature_c", [-10.0, 20.0, 40.0])
@pytest.mark.parametrize("range_m", [0.02, 0.5, 1.0, 2.5, 4.0])
def test_a_scripted_range_gives_an_echo_as_wide_as_the_round_trip(range_m, temperature_c):
    chip, trigger, echo, _ = rig(ScriptedEcho(range_m, temperature_c=temperature_c))
    fall = fire(chip, trigger)
    events = edges_until(echo, fall + 100_000_000, chip)
    width = round_trip_ns(range_m, temperature_c)
    assert events == [
        EdgeEvent(Edge.RISING, fall + ECHO_LATENCY_NS, 1),
        EdgeEvent(Edge.FALLING, fall + ECHO_LATENCY_NS + width, 2),
    ], (
        f"At {temperature_c} C a target {range_m} m away should raise the echo {ECHO_LATENCY_NS} ns "
        f"after the trigger falls and hold it 2 r / c = {width} ns."
    )


def test_the_scripted_echo_reads_the_humidity_too():
    chip, trigger, echo, _ = rig(ScriptedEcho(3.0, temperature_c=30.0, relative_humidity=0.0))
    fall = fire(chip, trigger)
    rise, drop = edges_until(echo, fall + 100_000_000, chip)
    assert drop.timestamp_ns - rise.timestamp_ns == round_trip_ns(3.0, 30.0, 0.0)
    assert round_trip_ns(3.0, 30.0, 0.0) != round_trip_ns(3.0, 30.0, 50.0)


@pytest.mark.parametrize("range_m", [None, 7.0])
def test_no_echo_or_one_past_the_timeout_ends_the_pulse_at_the_timeout(range_m):
    # 7 m is a 40.7 ms round trip at 20 C, past the 38 ms timeout.
    chip, trigger, echo, _ = rig(ScriptedEcho(range_m))
    fall = fire(chip, trigger)
    rise, drop = edges_until(echo, fall + SECOND_NS, chip)
    assert drop.edge is Edge.FALLING
    assert drop.timestamp_ns - rise.timestamp_ns == ECHO_TIMEOUT_NS, (
        "With nothing heard before the timeout, the module drops the echo line at the timeout."
    )


def test_a_module_that_sticks_high_never_drops_the_echo_until_reset():
    chip, trigger, echo, _ = rig(ScriptedEcho(None), stuck_high=True)
    fall = fire(chip, trigger)
    events = edges_until(echo, fall + 5 * SECOND_NS, chip)
    assert [e.edge for e in events] == [Edge.RISING], "A stuck clone leaves the echo high."
    assert echo.value() is True


def test_a_stuck_module_recovers_on_reset_and_pings_again():
    chip, trigger, echo, device = rig(ScriptedEcho(None), stuck_high=True)
    fall = fire(chip, trigger)
    edges_until(echo, fall + SECOND_NS, chip)
    device.reset()
    assert echo.value() is False, "A reset (a power cycle) drops the echo line."
    assert [e.edge for e in echo.read_edges(0)] == [Edge.FALLING]
    fall = fire(chip, trigger)
    assert [e.edge for e in edges_until(echo, fall + 1_000_000, chip)] == [Edge.RISING], (
        "After the reset the module answers a trigger again."
    )


@pytest.mark.parametrize("reset_after_ns", [100_000, ECHO_LATENCY_NS + 1_000_000])
def test_a_reset_abandons_the_ping_under_way(reset_after_ns):
    # The first reset is before the echo rises, the second while it is high.
    chip, trigger, echo, device = rig(ScriptedEcho(1.0))
    fall = fire(chip, trigger)
    chip.clock.sleep_ns(reset_after_ns)
    device.reset()
    events = edges_until(echo, fall + 100_000_000, chip)
    expected = [] if reset_after_ns < ECHO_LATENCY_NS else [Edge.RISING, Edge.FALLING]
    assert [e.edge for e in events] == expected, (
        "After a reset the abandoned ping raises or drops nothing more on the echo line."
    )
    if expected:
        assert events[-1].timestamp_ns == fall + reset_after_ns, "The reset drops the line at once."


def test_a_stuck_module_hears_its_echo_when_one_comes():
    chip, trigger, echo, _ = rig(ScriptedEcho(1.0), stuck_high=True)
    fall = fire(chip, trigger)
    rise, drop = edges_until(echo, fall + SECOND_NS, chip)
    assert drop.timestamp_ns - rise.timestamp_ns == round_trip_ns(1.0, 20.0), (
        "Sticking high is what a clone does without an echo; with one it measures normally."
    )


@pytest.mark.parametrize("high_ns", [0, 5_000, TRIGGER_MIN_NS - 1])
def test_a_trigger_shorter_than_ten_microseconds_starts_nothing(high_ns):
    chip, trigger, echo, _ = rig(ScriptedEcho(1.0))
    fall = fire(chip, trigger, high_ns)
    assert edges_until(echo, fall + 100_000_000, chip) == [], (
        f"A {high_ns} ns trigger is under the datasheet's 10 us and should start no ping."
    )


@pytest.mark.parametrize("second_trigger_delay_ns", [400_000, ECHO_LATENCY_NS + 50_000])
def test_a_trigger_during_a_ping_is_ignored(second_trigger_delay_ns):
    # A 2 cm target holds the echo high for 116 us, from 450 to 566 us after the trigger falls. The
    # second trigger falls 410 us in (before the echo rises) or 510 us in (while it is high); a ping
    # it started would raise the echo again at 860 or 960 us, after the first ping's echo has fallen.
    chip, trigger, echo, _ = rig(ScriptedEcho(0.02))
    fall = fire(chip, trigger)
    chip.clock.sleep_ns(second_trigger_delay_ns)
    fire(chip, trigger)
    events = edges_until(echo, fall + 100_000_000, chip)
    assert [e.timestamp_ns for e in events] == [
        fall + ECHO_LATENCY_NS,
        fall + ECHO_LATENCY_NS + round_trip_ns(0.02, 20.0),
    ], "Only the first trigger's ping should happen; one during it is ignored."


def test_a_repeated_high_write_does_not_restart_the_trigger_pulse():
    chip, trigger, echo, _ = rig(ScriptedEcho(1.0))
    trigger.set(True)
    chip.clock.sleep_ns(TRIGGER_MIN_NS // 2)
    trigger.set(True)
    chip.clock.sleep_ns(TRIGGER_MIN_NS // 2)
    trigger.set(False)
    fall = chip.clock.now_ns()
    assert len(edges_until(echo, fall + 60_000_000, chip)) == 2, (
        "The pulse is timed from the line's rise, so writing high again mid-pulse changes nothing."
    )


def test_a_trigger_after_the_echo_falls_starts_the_next_ping():
    source = ScriptedEcho(1.0)
    chip, trigger, echo, _ = rig(source)
    fire(chip, trigger)
    edges_until(echo, chip.clock.now_ns() + 60_000_000, chip)
    source.range_m = 2.0
    fall = fire(chip, trigger)
    rise, drop = edges_until(echo, fall + 60_000_000, chip)
    assert drop.timestamp_ns - rise.timestamp_ns == round_trip_ns(2.0, 20.0), (
        "A ping reads the source when it starts, so a changed range shows on the next ping."
    )


def test_a_scene_ping_matches_the_models_ping_to_the_nanosecond_for_the_same_draws():
    # A wall 1 m away for a transducer that hears a plane only to 1.3 m: its echo is about 3 dB
    # over the threshold, so a 3 dB jitter changes the cycle it is detected on, or loses it.
    model = dataclasses.replace(HC_SR04_MODEL, detection_range_m=1.3, amplitude_jitter_db=3.0)
    arena, origin, axis = Arena(5.0, 5.0), np.array([1.0, 2.5]), math.pi
    scene = EchoScene(arena, lambda time_ns: (origin, axis), model, rng=np.random.default_rng(4))
    chip, trigger, echo, _ = rig(scene)
    draws = np.random.default_rng(4)
    widths = []
    for _ in range(12):
        fall = fire(chip, trigger)
        rise, drop = edges_until(echo, fall + 60_000_000, chip)
        reading, _ = ping(arena, origin, axis, model, jitter_db=draws.normal(0.0, 3.0))
        expected = (
            round(2.0 * reading / model.speed_of_sound * SECOND_NS)
            if math.isfinite(reading)
            else ECHO_TIMEOUT_NS
        )
        widths.append(drop.timestamp_ns - rise.timestamp_ns)
        assert widths[-1] == expected, (
            "The scene's echo width is ping's reading as a round trip, drawing one amplitude "
            "jitter per ping from its generator."
        )
    assert len(set(widths)) > 1, "The jitter should change some pings' widths near the threshold."


def test_a_scene_without_a_generator_draws_no_jitter_and_reads_the_pose_at_the_ping():
    arena = Arena(5.0, 5.0)

    def pose(time_ns: int) -> tuple[np.ndarray, float]:
        return np.array([1.0 if time_ns < 50_000_000 else 2.0, 2.5]), math.pi

    chip, trigger, echo, _ = rig(EchoScene(arena, pose, HC_SR04_MODEL))
    widths = []
    for _ in range(2):
        fall = fire(chip, trigger)
        rise, drop = edges_until(echo, fall + 60_000_000, chip)
        widths.append(drop.timestamp_ns - rise.timestamp_ns)
    assert widths == [round_trip_ns(1.0, 20.0), round_trip_ns(2.0, 20.0)], (
        "Each ping reads the wall from where the robot is when the trigger falls."
    )


def test_a_scene_that_hears_nothing_times_out():
    deaf = dataclasses.replace(HC_SR04_MODEL, detection_range_m=0.5)
    scene = EchoScene(Arena(5.0, 5.0), lambda time_ns: (np.array([1.0, 2.5]), math.pi), deaf)
    chip, trigger, echo, _ = rig(scene)
    fall = fire(chip, trigger)
    rise, drop = edges_until(echo, fall + SECOND_NS, chip)
    assert drop.timestamp_ns - rise.timestamp_ns == ECHO_TIMEOUT_NS


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"trigger": 4, "echo": 4}, "differ"),
        ({"latency_ns": -1}, "latency_ns"),
        ({"timeout_ns": 0}, "timeout_ns"),
    ],
)
def test_invalid_device_settings_are_refused(options, message):
    arguments = {"trigger": TRIGGER, "echo": ECHO, **options}
    with pytest.raises(ValueError, match=message):
        HcSr04Device(FakeChip(VirtualClock()), source=ScriptedEcho(1.0), **arguments)


def test_an_infinite_scripted_range_is_no_echo():
    chip, trigger, echo, _ = rig(ScriptedEcho(math.inf))
    fall = fire(chip, trigger)
    rise, drop = edges_until(echo, fall + SECOND_NS, chip)
    assert drop.timestamp_ns - rise.timestamp_ns == ECHO_TIMEOUT_NS, (
        "An infinite range, ping's own value for silence, is no echo."
    )


def test_a_scripted_range_changed_to_a_negative_value_is_refused():
    source = ScriptedEcho(1.0)
    with pytest.raises(ValueError, match="range_m"):
        source.range_m = -0.1


def test_a_negative_scripted_range_is_refused():
    with pytest.raises(ValueError, match="range_m"):
        ScriptedEcho(-0.1)

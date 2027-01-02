"""``python -m rl_hardware.virtual --explore``: the viewer's Reset re-anchors SLAM at the start pose and
exploring goes on with the map so far; Reset after exploring has ended, or Insert, explores again
(the Behaviour layer's PR 5b). A key script's ``reset`` and ``explore`` do the same headless.

The key translation runs without MuJoCo; the runs need it (CI's Virtual Robot job)."""

import re

import numpy as np

from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.runtime import Inbox
from rl_hardware.runtime.events import AtStart, ExploreAgain
from rl_hardware.virtual import cli, launch
from rl_hardware.virtual.key_script import EXPLORE_KEY, KEYS
from rl_navigation.mapping.saved_map import SavedMap
from tests.helpers import needs_mujoco

MS = 1_000_000
SEED = 1  # VR-5's room: exploring completes at 54.6 s (544 steps)
TASK = r" *([\d.]+) s  explore task {index} of {count} \(room\) {end}"


def test_insert_is_posted_as_explore_again_at_its_time_and_other_keys_as_their_codes():
    clock, inbox = VirtualClock(), Inbox()
    post = launch.key_poster(inbox, clock)
    clock.sleep_ns(5 * MS)
    post(EXPLORE_KEY)
    post(KEYS["forward"])
    assert inbox.drain() == (ExploreAgain(5 * MS), KEYS["forward"])


def test_a_reset_is_posted_as_at_start_at_its_time():
    clock, inbox = VirtualClock(), Inbox()
    told = launch.reset_poster(inbox, clock)
    clock.sleep_ns(7 * MS)
    told()
    assert inbox.drain() == (AtStart(7 * MS),)


def explored(tmp_path, capsys, script, *more):
    path = tmp_path / "explore.keys"
    path.write_text(script, encoding="utf-8")
    argv = ["--explore", "--headless", "--seed", str(SEED), "--keys", str(path)]
    status = cli.main([*argv, "--seconds", "120", *more])
    return status, capsys.readouterr().out


def last_sonar_time(out):
    times = re.findall(r"^ *([\d.]+) s  front", out, flags=re.MULTILINE)
    assert times, out
    return float(times[-1])


@needs_mujoco
def test_a_reset_after_exploring_explores_again_on_the_map_so_far(tmp_path, capsys):
    """The second exploration starts at the start pose with the room already mapped, so it
    completes at once; the headless run waits for the script's last key (End at 65 s), then ends
    with the list, and gives the latest exploration's end, not the run's. SLAM's estimate is the
    start pose (a place saved there); without the news it stays where exploring ended, at (1.23,
    2.07), 3.2 m from the start."""
    saved = tmp_path / "room.npz"
    more = ("--save-map", str(saved), "--place", "dock=here")
    status, out = explored(tmp_path, capsys, "60 reset\n65 blink\n", *more)
    assert status == 0, out
    first = re.search(TASK.format(index=1, count=1, end=r"succeeded: complete \(544 steps\)"), out)
    second = re.search(TASK.format(index=2, count=2, end=r"succeeded: complete"), out)
    assert first is not None and second is not None, out
    assert 60.0 <= float(second.group(1)) < 75.0, out
    assert 65.0 <= last_sonar_time(out) < 66.0, (
        "ended after the script's last key, not at --seconds"
    )
    ended = float(second.group(1))
    assert f"exploration complete at {ended:.1f} s" in out, "the latest exploration, at its end"
    start = np.asarray(cli.room(SEED, None)[0].start, dtype=float)
    dock = SavedMap.load(saved).places["dock"]
    assert np.hypot(*(np.asarray(dock[:2]) - start[:2])) < 0.1, (dock, start)


@needs_mujoco
def test_insert_after_exploring_explores_again(tmp_path, capsys):
    status, out = explored(tmp_path, capsys, "60 explore\n")
    assert status == 0, out
    second = re.search(TASK.format(index=2, count=2, end=r"succeeded: complete"), out)
    assert second is not None and float(second.group(1)) >= 60.0, out


@needs_mujoco
def test_a_reset_while_exploring_carries_the_exploration_on_to_its_end(tmp_path, capsys):
    """Carried back at 20 s, the robot explores on from the start with SLAM told, and ends at
    55.4 s (44.4 s on the 5 cm map); without the news SLAM's map went wrong and exploring ended
    at 22.2 s (on the 5 cm map)."""
    status, out = explored(tmp_path, capsys, "20 reset\n")
    assert status == 0, out
    only = re.search(TASK.format(index=1, count=1, end=r"succeeded: complete"), out)
    assert only is not None and float(only.group(1)) >= 35.0, out
    assert "task 2 of" not in out, "exploring was running: nothing is added"


@needs_mujoco
def test_a_reset_during_a_leg_re_anchors_and_the_route_goes_on(tmp_path, capsys):
    """Room 10008's first leg runs from 47.1 s to 56.7 s: carried back at 52 s, the robot reaches
    the centre from the start and returns; a Reset while the list runs adds nothing."""
    path = tmp_path / "reset.keys"
    path.write_text("52 reset\n", encoding="utf-8")
    argv = ["--explore", "--headless", "--seed", "10008", "--keys", str(path), "--seconds", "200"]
    status = cli.main([*argv, "--go-to", "2.75,2.75", "--go-to", "start"])
    out = capsys.readouterr().out
    assert status == 0, out
    assert re.search(r"explore task 2 of 3 \(2\.75,2\.75\) succeeded: reached", out), out
    assert re.search(r"explore task 3 of 3 \(start\) succeeded: reached", out), out
    assert "of 4" not in out, "nothing added while the route ran"
    distance = re.search(r"went to start: reached at [\d.]+ s \(\d+ steps\); ([\d.]+) m", out)
    assert distance is not None and float(distance.group(1)) < 0.25, out


@needs_mujoco
def test_the_route_s_distance_is_where_it_stopped_not_where_the_keys_drove_on_to(tmp_path, capsys):
    """Room 10008's route reaches the start at 66.1 s, 0.06 m from it; the keys then drive 0.4 m
    on (70 s to 72 s) with the list still ended, which moves the robot but not the route's end."""
    path = tmp_path / "after.keys"
    path.write_text("70 forward*4\n72 back*4\n", encoding="utf-8")
    argv = ["--explore", "--headless", "--seed", "10008", "--keys", str(path), "--seconds", "200"]
    status = cli.main([*argv, "--go-to", "2.75,2.75", "--go-to", "start"])
    out = capsys.readouterr().out
    assert status == 0, out
    assert 71.5 <= last_sonar_time(out) < 73.0, "the keys drove on before the run ended"
    distance = re.search(r"went to start: reached at [\d.]+ s \(\d+ steps\); ([\d.]+) m", out)
    assert distance is not None and float(distance.group(1)) < 0.15, out

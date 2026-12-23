"""``python -m rl_hardware.virtual --explore --save-map FILE.npz``: the map SLAM built, saved when the
exploration ends so a later session can load it (``rl_navigation.mapping.saved_map``), and never a
lost run's map or an interrupted run's."""

import re

import numpy as np
import pytest

from rl_hardware.cli_args import INTERRUPTED
from rl_hardware.runtime.explore import ExploreStep
from rl_hardware.virtual import cli
from rl_hardware.virtual import explore as explore_module
from rl_hardware.virtual import hardware as hardware_module
from rl_hardware.virtual.explore import exploring_params
from rl_navigation.mapping import saved_map as saved_map_module
from rl_navigation.mapping.saved_map import SavedMap
from tests.helpers import needs_mujoco, needs_video
from tests.runtime_helpers import EndingSteering


def nothing_may_run(monkeypatch):
    """Neither robot can be built: the driving one, nor the exploring one's hardware."""
    monkeypatch.setattr(cli, "VirtualRobot", None)
    monkeypatch.setattr(hardware_module, "SimHardware", None)


@pytest.mark.parametrize(
    ("argv", "name", "complaint"),
    [
        (["--headless", "--seconds", "1"], "room.npz", "--save-map needs --explore"),
        (["--headless", "--explore"], "room.txt", r"\.npz"),
        (["--check-model"], "room.npz", "--check-model runs nothing: drop --save-map"),
    ],
    ids=["without --explore", "not .npz", "with --check-model"],
)
def test_save_map_is_refused_before_anything_runs(
    argv, name, complaint, tmp_path, monkeypatch, capsys
):
    nothing_may_run(monkeypatch)
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*argv, "--save-map", str(tmp_path / name)])
    assert exit_info.value.code == 2
    assert re.search(complaint, capsys.readouterr().err)
    assert list(tmp_path.iterdir()) == []


def test_an_existing_map_file_is_refused_before_anything_runs(tmp_path, monkeypatch, capsys):
    nothing_may_run(monkeypatch)
    path = tmp_path / "room.npz"
    path.write_bytes(b"an older map")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--headless", "--explore", "--save-map", str(path)])
    assert exit_info.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert path.read_bytes() == b"an older map"


@pytest.mark.parametrize(
    ("make", "name", "complaint"),
    [
        (lambda folder: None, "no such folder/room.npz", "no folder"),
        (
            lambda folder: (folder / "room.npz.partial").write_bytes(b"cut off"),
            "room.npz",
            r"room\.npz\.partial is left from a save",
        ),
    ],
    ids=["a missing folder", "a partial left from a save"],
)
def test_a_map_file_that_could_not_be_written_is_refused_before_anything_runs(
    make, name, complaint, tmp_path, monkeypatch, capsys
):
    nothing_may_run(monkeypatch)
    make(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--headless", "--explore", "--save-map", str(tmp_path / name)])
    assert exit_info.value.code == 2
    assert re.search(complaint, capsys.readouterr().err)
    assert sorted(p.name for p in tmp_path.iterdir()) == before


@needs_mujoco
def test_a_save_that_fails_after_the_exploration_says_so_and_leaves_no_partial(
    tmp_path, monkeypatch, capsys
):
    def full_disk(file, **arrays):
        file.write(b"half a map")
        raise OSError("the disk is full")

    monkeypatch.setattr(saved_map_module.np, "savez_compressed", full_disk)
    path = tmp_path / "room.npz"
    argv = ["--headless", "--explore", "--seconds", "1", "--save-map", str(path)]
    assert cli.main(argv) == cli.MAP_NOT_SAVED_EXIT
    assert f"map not saved to {path}: the disk is full" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [], "no map and no partial"


@needs_mujoco
def test_a_headless_exploration_saves_the_map_slam_built(tmp_path, capsys):
    path = tmp_path / "room.npz"
    assert cli.main(["--headless", "--explore", "--seed", "1", "--save-map", str(path)]) == 0
    out = capsys.readouterr().out
    assert "exploration complete" in out
    assert f"map saved to {path} (140 x 140 cells at 0.05 m)" in out
    saved = SavedMap.load(path)
    assert saved.planning_box == (0.0, 0.0, 5.0, 5.0), "the 5 x 5 m room the robot was told"
    assert saved.observed.mean() > 0.4, "SLAM mapped the room"
    assert saved.meta["explorer_status"] == "complete" and saved.meta["seed"] == 1
    assert saved.meta["source"] == "python -m rl_hardware.virtual --explore"


def explore_ending(monkeypatch, status):
    """``--explore`` steers with a stub that ends ``status`` at its first step, keeping no map."""
    monkeypatch.setattr(
        explore_module,
        "exploring_step",
        lambda hardware, start, arena: ExploreStep(
            EndingSteering(status, steps=1), exploring_params(hardware, start, arena)
        ),
    )


@needs_mujoco
@pytest.mark.parametrize(
    ("status", "reason"),
    [("lost", "SLAM lost the robot"), ("complete", "keeps no SLAM map")],
    ids=["lost", "ended without SLAM"],
)
def test_no_map_is_saved_and_the_run_says_why(status, reason, tmp_path, monkeypatch, capsys):
    explore_ending(monkeypatch, status)
    path = tmp_path / "room.npz"
    assert cli.main(["--headless", "--explore", "--save-map", str(path)]) == cli.MAP_NOT_SAVED_EXIT
    assert cli.MAP_NOT_SAVED_EXIT == 4
    err = capsys.readouterr().err
    assert f"map not saved to {path}: " in err and reason in err
    assert list(tmp_path.iterdir()) == [], "nothing written"


@needs_mujoco
def test_an_interrupted_exploration_saves_no_map(tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "explore", interrupted)
    path = tmp_path / "room.npz"
    assert cli.main(["--headless", "--explore", "--save-map", str(path)]) == INTERRUPTED
    assert list(tmp_path.iterdir()) == []


@needs_video
def test_a_recorded_exploration_saves_its_map_too(mujoco_gl, tmp_path, capsys):
    video, path = tmp_path / "explore.mp4", tmp_path / "room.npz"
    argv = ["--record", str(video), "--seconds", "0.5", "--fps", "10", "--size", "160x120"]
    assert cli.main([*argv, "--explore", "--seed", "2", "--save-map", str(path)]) == 0
    assert video.exists()
    saved = SavedMap.load(path)
    assert saved.meta["explorer_status"] == "exploring", "saved where --seconds cut it short"
    assert np.any(saved.observed), "the map of the first half second"


@needs_video
def test_a_recorded_exploration_that_lost_the_robot_says_so_in_its_status(
    mujoco_gl, tmp_path, monkeypatch, capsys
):
    explore_ending(monkeypatch, "lost")
    video, path = tmp_path / "explore.mp4", tmp_path / "room.npz"
    argv = ["--record", str(video), "--seconds", "0.5", "--fps", "10", "--size", "160x120"]
    assert cli.main([*argv, "--explore", "--save-map", str(path)]) == cli.MAP_NOT_SAVED_EXIT
    assert video.exists(), "the recording is kept"
    assert not path.exists()
    assert "SLAM lost the robot" in capsys.readouterr().err

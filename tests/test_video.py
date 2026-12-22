"""Tests for training video recording and clip merging (rl_core.utils.video)."""

import gc
import logging
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

import train
from rl_cartpole.environments import CartPoleEnv
from rl_core.utils.video import EpisodeVideoRecorder, TrainingVideoRecorder, merge_episode_clips
from tests.helpers import needs_video

PREFIX = "cartpole-training"
REPO_ROOT = Path(__file__).resolve().parent.parent
DROPPED = "movie" + "py"  # the library the video extra no longer installs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _headless_sdl(monkeypatch):
    """Render CartPole frames without a display."""
    monkeypatch.setenv("SDL_VIDEODRIVER", train.HEADLESS_VIDEO_DRIVER)
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")


@pytest.fixture
def unraisable(monkeypatch):
    """Collect exceptions raised in ``__del__`` during the test instead of letting pytest warn."""
    caught = []
    monkeypatch.setattr(sys, "unraisablehook", caught.append)
    return caught


def _play_episode(env):
    """Run one episode to termination or truncation with a fixed action."""
    env.reset()
    done = False
    while not done:
        _, _, terminated, truncated, _ = env.step(0)
        done = terminated or truncated


def _make_recording_env(video_dir, progress, every):
    """A recording env; video_dir should not exist yet, or the recorder warns it overwrites."""
    env = CartPoleEnv(render_mode="rgb_array", seed=42, max_episode_steps=5)
    env.wrap_env(
        TrainingVideoRecorder(env.env, video_folder=str(video_dir), progress=progress, every=every)
    )
    return env


def _write_clip(path, color, num_frames, fps=10):
    """Write a solid-colour MP4 clip with num_frames frames."""
    import imageio_ffmpeg

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[..., color] = 255
    writer = imageio_ffmpeg.write_frames(
        str(path), (64, 48), fps=fps, macro_block_size=1, ffmpeg_log_level="error"
    )
    writer.send(None)
    for _ in range(num_frames):
        writer.send(frame)
    writer.close()


def _read_clip(path):
    """Return (frames, metadata) of an MP4 file; frames are height x width x 3 uint8 arrays."""
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path))
    meta = reader.__next__()
    width, height = meta["size"]
    frames = [np.frombuffer(f, dtype=np.uint8).reshape(height, width, 3) for f in reader]
    return frames, meta


def _read_frames(path):
    """Return (frame_count, first_frame) for an MP4 file."""
    frames, _ = _read_clip(path)
    return len(frames), frames[0]


def _mp4_names(directory):
    return sorted(f for f in os.listdir(directory) if f.endswith(".mp4"))


# ---------------------------------------------------------------------------
# TrainingVideoRecorder
# ---------------------------------------------------------------------------


@needs_video
def test_recorder_records_every_nth_training_episode_and_skips_evaluation(tmp_path):
    """Only every Nth training episode is recorded, named by its training episode number."""
    progress = SimpleNamespace(current_episode=0, evaluating=False)
    env = _make_recording_env(tmp_path / "videos", progress, every=2)

    _play_episode(env)  # before training starts (current_episode == 0)
    for episode in range(1, 5):
        progress.current_episode = episode
        _play_episode(env)
        if episode == 2:
            progress.evaluating = True
            for _ in range(3):
                _play_episode(env)
            progress.evaluating = False
    env.close()

    assert _mp4_names(tmp_path / "videos") == [
        "cartpole-training-episode-2.mp4",
        "cartpole-training-episode-4.mp4",
    ]


@needs_video
def test_recorder_every_episode_ignores_evaluation_episodes(tmp_path):
    """every=1 records each training episode exactly once and no evaluation episode."""
    progress = SimpleNamespace(current_episode=0, evaluating=False)
    env = _make_recording_env(tmp_path / "videos", progress, every=1)

    for episode in range(1, 4):
        progress.current_episode = episode
        _play_episode(env)
        progress.evaluating = True
        _play_episode(env)
        progress.evaluating = False
    env.close()

    assert _mp4_names(tmp_path / "videos") == [
        f"cartpole-training-episode-{n}.mp4" for n in (1, 2, 3)
    ]


@needs_video
def test_recorder_accepts_progress_that_cannot_be_copied(tmp_path):
    """The trainer (holding locks) is followed as it is: never copied."""
    import threading

    progress = SimpleNamespace(current_episode=1, evaluating=False, lock=threading.RLock())
    env = _make_recording_env(tmp_path / "videos", progress, every=1)
    _play_episode(env)
    env.close()

    assert _mp4_names(tmp_path / "videos") == ["cartpole-training-episode-1.mp4"]


@pytest.mark.parametrize(
    "render_mode, every, match",
    [
        ("rgb_array", 0, "every"),
        ("rgb_array", -1, "every"),
        # Rejected for the environment, before any folder is made.
        (None, 1, "render_mode"),
    ],
)
def test_rejected_recorder_raises_without_unraisable_error(
    tmp_path, unraisable, render_mode, every, match
):
    env = CartPoleEnv(render_mode=render_mode, seed=42)
    progress = SimpleNamespace(current_episode=0, evaluating=False)
    # Do not bind the exception (``as excinfo``): its traceback would keep the half-built
    # recorder alive past the assertion below, so the test could no longer fail.
    with pytest.raises(ValueError, match=match):
        TrainingVideoRecorder(env.env, video_folder=str(tmp_path), progress=progress, every=every)
    gc.collect()
    env.close()
    assert unraisable == []


def _fake_env(size=(35, 21), steps=3, render_mode="rgb_array", fps=None, truncate=False):
    """A tiny environment with an odd-sized frame, ``steps`` steps per episode, no physics.

    ``steps`` may be a callable giving the length of the episode about to start; the episode ends
    by truncation instead of termination when ``truncate``."""

    class Fake(gym.Env):
        metadata = {"render_modes": ["rgb_array"], "render_fps": fps} if fps else {}

        def __init__(self):
            self.render_mode = render_mode
            self.observation_space = gym.spaces.Box(0, 1, (1,))
            self.action_space = gym.spaces.Discrete(2)
            self.count = 0

        def reset(self, *, seed=None, options=None):
            self.count = 0
            self.length = steps() if callable(steps) else steps
            return np.zeros(1, np.float32), {}

        def step(self, action):
            self.count += 1
            done = self.count >= self.length
            return np.zeros(1, np.float32), 0.0, done and not truncate, done and truncate, {}

        def render(self):
            return np.full((size[1], size[0], 3), 7 * self.count + 10, dtype=np.uint8)

    return Fake()


@needs_video
def test_recorder_streams_steps_plus_one_even_frames_at_the_render_fps(tmp_path):
    env = EpisodeVideoRecorder(
        _fake_env(steps=4, fps=12), str(tmp_path / "v"), "run", lambda count: True
    )
    _play_episode(env)
    env.close()

    frames, meta = _read_clip(tmp_path / "v" / "run-episode-0.mp4")
    assert len(frames) == 5, "one frame after reset and one per step"
    assert frames[0].shape == (22, 36, 3), "a 35 x 21 frame is padded to even sides"
    assert meta["fps"] == 12


@needs_video
def test_recorder_defaults_to_30_fps_without_render_fps(tmp_path):
    env = EpisodeVideoRecorder(_fake_env(), str(tmp_path / "v"), "run", lambda count: True)
    _play_episode(env)
    env.close()
    assert _read_clip(tmp_path / "v" / "run-episode-0.mp4")[1]["fps"] == 30


@needs_video
def test_recorder_cartpole_clip_has_steps_plus_one_frames(tmp_path):
    env = CartPoleEnv(render_mode="rgb_array", seed=42, max_episode_steps=5)
    recorder = EpisodeVideoRecorder(env.env, str(tmp_path / "v"), "cp", lambda count: True)
    recorder.reset(seed=1)
    steps = 0
    done = False
    while not done:
        _, _, terminated, truncated, _ = recorder.step(0)
        steps += 1
        done = terminated or truncated
    recorder.close()
    frames, _ = _read_clip(tmp_path / "v" / "cp-episode-0.mp4")
    assert len(frames) == steps + 1
    assert all(f.shape[0] % 2 == 0 and f.shape[1] % 2 == 0 for f in frames)


@needs_video
def test_playback_numbering_counts_resets_from_zero_and_follows_should_record(tmp_path):
    env = EpisodeVideoRecorder(
        _fake_env(), str(tmp_path / "v"), "pb", lambda count: count in (0, 2)
    )
    for _ in range(4):
        _play_episode(env)
    env.close()
    assert _mp4_names(tmp_path / "v") == ["pb-episode-0.mp4", "pb-episode-2.mp4"]
    assert env.video_folder == str((tmp_path / "v").resolve())
    assert env.name_prefix == "pb"


@needs_video
def test_episode_number_names_the_clip(tmp_path):
    env = EpisodeVideoRecorder(
        _fake_env(), str(tmp_path / "v"), "n", lambda count: True, episode_number=lambda: 42
    )
    _play_episode(env)
    env.close()
    assert _mp4_names(tmp_path / "v") == ["n-episode-42.mp4"]


@needs_video
def test_clip_ends_at_termination_and_later_steps_do_not_reopen_it(tmp_path):
    env = EpisodeVideoRecorder(_fake_env(steps=2), str(tmp_path / "v"), "life", lambda c: True)
    env.reset()
    env.step(0)
    env.step(0)  # terminated: the clip is closed and readable already
    clip = tmp_path / "v" / "life-episode-0.mp4"
    assert len(_read_clip(clip)[0]) == 3
    env.step(0)  # past the end, before the next reset: not recorded
    env.close()
    assert len(_read_clip(clip)[0]) == 3
    assert _mp4_names(tmp_path / "v") == ["life-episode-0.mp4"]


@needs_video
def test_clip_ends_at_truncation_too(tmp_path):
    env = EpisodeVideoRecorder(
        _fake_env(steps=2, truncate=True), str(tmp_path / "v"), "t", lambda c: True
    )
    env.reset()
    env.step(0)
    env.step(0)  # truncated: closed and readable already
    assert len(_read_clip(tmp_path / "v" / "t-episode-0.mp4")[0]) == 3
    env.close()


@needs_video
def test_reset_stops_recording_into_the_previous_clip_when_the_next_is_not_recorded(tmp_path):
    env = EpisodeVideoRecorder(_fake_env(steps=9), str(tmp_path / "v"), "s", lambda c: c == 0)
    env.reset()
    env.step(0)
    env.reset()  # episode 1 is not recorded
    env.step(0)
    env.step(0)
    assert len(_read_clip(tmp_path / "v" / "s-episode-0.mp4")[0]) == 2
    env.close()


@needs_video
def test_evaluation_episodes_do_not_rewrite_the_clip_of_the_training_episode(tmp_path):
    """An evaluation episode run under the same training episode number must not be recorded."""
    progress = SimpleNamespace(current_episode=1, evaluating=False)
    lengths = iter([3, 7])
    recorder = TrainingVideoRecorder(
        _fake_env(steps=lambda: next(lengths)), str(tmp_path / "v"), progress, every=1
    )
    _play_episode(recorder)
    progress.evaluating = True
    _play_episode(recorder)
    recorder.close()
    assert len(_read_clip(tmp_path / "v" / "cartpole-training-episode-1.mp4")[0]) == 4


@needs_video
def test_reset_and_close_finish_an_open_clip(tmp_path):
    env = EpisodeVideoRecorder(_fake_env(steps=9), str(tmp_path / "v"), "r", lambda c: True)
    env.reset()
    env.step(0)
    env.reset()  # finishes episode 0 after one step
    assert len(_read_clip(tmp_path / "v" / "r-episode-0.mp4")[0]) == 2
    env.step(0)
    env.step(0)
    env.close()  # finishes episode 1 after two steps
    assert len(_read_clip(tmp_path / "v" / "r-episode-1.mp4")[0]) == 3


@pytest.mark.parametrize("render_mode", [None, "human", "ansi"])
def test_recorder_rejects_an_env_that_cannot_render_frames(tmp_path, render_mode):
    with pytest.raises(ValueError, match="render_mode"):
        EpisodeVideoRecorder(
            _fake_env(render_mode=render_mode), str(tmp_path / "v"), "x", lambda c: True
        )
    assert not (tmp_path / "v").exists()


def test_rejected_training_recorder_creates_no_folder(tmp_path):
    progress = SimpleNamespace(current_episode=0, evaluating=False)
    with pytest.raises(ValueError, match="every"):
        TrainingVideoRecorder(_fake_env(), str(tmp_path / "v"), progress, every=0)
    assert not (tmp_path / "v").exists()


def test_folder_is_made_at_construction_and_an_existing_one_warns(tmp_path):
    folder = tmp_path / "v"
    EpisodeVideoRecorder(_fake_env(), str(folder), "x", lambda c: True).close()
    assert folder.is_dir()
    with pytest.warns(UserWarning, match="Overwriting existing videos"):
        EpisodeVideoRecorder(_fake_env(), str(folder), "x", lambda c: True).close()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        EpisodeVideoRecorder(_fake_env(), str(tmp_path / "fresh"), "x", lambda c: True).close()


@needs_video
def test_recorder_dropped_mid_clip_leaves_no_ffmpeg_child_and_nothing_unraisable(
    tmp_path, unraisable
):
    env = EpisodeVideoRecorder(_fake_env(steps=9), str(tmp_path / "v"), "d", lambda c: True)
    env.reset()
    env.step(0)
    del env
    gc.collect()
    assert unraisable == []
    # Readable at once: closing the writer waited for ffmpeg, which wrote the file's index last.
    assert len(_read_clip(tmp_path / "v" / "d-episode-0.mp4")[0]) == 2, "saved quietly"


def test_importing_the_module_loads_no_video_library_and_the_error_names_the_extra():
    code = "\n".join(
        [
            "import sys",
            "import rl_core.utils.video as v",
            f"assert 'imageio_ffmpeg' not in sys.modules and {DROPPED!r} not in sys.modules",
            "sys.modules['imageio_ffmpeg'] = None",
            "try:",
            "    v.require_imageio_ffmpeg()",
            "except ImportError as error:",
            "    print(error)",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert "rl-core" in result.stdout and "video" in result.stdout


def test_the_word_for_the_dropped_library_appears_nowhere_it_must_not():
    for path in [
        REPO_ROOT / "requirements-lock.txt",
        *REPO_ROOT.glob("packages/*/pyproject.toml"),
        *(REPO_ROOT / "tests").glob("*.py"),
    ]:
        assert DROPPED not in path.read_text(encoding="utf-8").lower(), f"{path} names {DROPPED}"


# ---------------------------------------------------------------------------
# merge_episode_clips
# ---------------------------------------------------------------------------


@needs_video
def test_merge_concatenates_clips_in_episode_order_and_removes_them(tmp_path):
    """Clips are joined in numeric episode order (2 before 10) and then deleted."""
    _write_clip(tmp_path / "cartpole-training-episode-10.mp4", color=2, num_frames=4)  # blue
    _write_clip(tmp_path / "cartpole-training-episode-2.mp4", color=0, num_frames=3)  # red

    merged = merge_episode_clips(str(tmp_path), name_prefix=PREFIX)

    assert merged == str(tmp_path / "cartpole-training-full.mp4")
    assert _mp4_names(tmp_path) == ["cartpole-training-full.mp4"]
    frame_count, first_frame = _read_frames(merged)
    assert frame_count == 7
    red, _, blue = first_frame.reshape(-1, 3).mean(axis=0)
    assert red > 200 and blue < 50, "episode-2 (red) should come first"


@needs_video
def test_merge_single_clip(tmp_path):
    _write_clip(tmp_path / "cartpole-training-episode-1.mp4", color=1, num_frames=5)

    merged = merge_episode_clips(str(tmp_path), name_prefix=PREFIX)

    assert _mp4_names(tmp_path) == ["cartpole-training-full.mp4"]
    assert _read_frames(merged)[0] == 5


@needs_video
def test_merge_ignores_unrelated_files(tmp_path):
    """Files that are not episode clips with the given prefix are left untouched."""
    _write_clip(tmp_path / "cartpole-training-episode-1.mp4", color=0, num_frames=2)
    _write_clip(tmp_path / "other-episode-1.mp4", color=1, num_frames=2)

    merge_episode_clips(str(tmp_path), name_prefix=PREFIX)

    assert _mp4_names(tmp_path) == ["cartpole-training-full.mp4", "other-episode-1.mp4"]


def test_merge_without_clips_warns_and_returns_none(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert merge_episode_clips(str(tmp_path), name_prefix=PREFIX) is None

    assert _mp4_names(tmp_path) == []
    assert "No episode clips" in caplog.text


@needs_video
def test_merge_failure_raises_and_keeps_clips(tmp_path, monkeypatch):
    """If ffmpeg fails, a RuntimeError carries its error output and the clips are kept."""
    import subprocess

    _write_clip(tmp_path / "cartpole-training-episode-1.mp4", color=0, num_frames=2)

    def failing_run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr=b"concat: invalid data")

    monkeypatch.setattr(subprocess, "run", failing_run)

    with pytest.raises(RuntimeError, match="concat: invalid data"):
        merge_episode_clips(str(tmp_path), name_prefix=PREFIX)

    assert _mp4_names(tmp_path) == ["cartpole-training-episode-1.mp4"]
    assert [f for f in os.listdir(tmp_path) if f.endswith(".txt")] == []

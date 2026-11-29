"""Episode video recording and clip merging.

:class:`EpisodeVideoRecorder` streams the frames of each selected episode to ffmpeg as they are
rendered, so one frame is held in memory at a time however long the episode. Each episode is its
own clip; :func:`merge_episode_clips` joins the clips on disk afterwards. Writing needs
imageio-ffmpeg (rl-core's ``video`` extra), imported only when a clip is written.
"""

import logging
import os
import re
import subprocess  # nosec B404
import tempfile
import warnings
from collections.abc import Callable, Generator
from types import ModuleType
from typing import Any, Protocol

import gymnasium as gym
import numpy as np

_logger = logging.getLogger(__name__)

TRAINING_NAME_PREFIX = "cartpole-training"

_VIDEO_EXTRA = "rl-core's video extra (imageio-ffmpeg)"
_DEFAULT_FPS = 30.0


def require_imageio_ffmpeg() -> ModuleType:
    """The imageio_ffmpeg module, or an ImportError that names the extra to install."""
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise ImportError(
            f"Recording video needs imageio-ffmpeg: install {_VIDEO_EXTRA}, "
            "e.g. pip install -e './packages/rl-core[video]'."
        ) from error
    return imageio_ffmpeg


def _pad_to_even(frame: np.ndarray) -> np.ndarray:
    """``frame`` with its last row and column repeated where a side is odd (H.264 in yuv420p
    needs even sides); ``frame`` itself when both are even."""
    rows, cols = frame.shape[:2]
    if rows % 2 == 0 and cols % 2 == 0:
        return frame
    return np.pad(frame, ((0, rows % 2), (0, cols % 2), (0, 0)), mode="edge")


def _open_writer(path: str, size: tuple[int, int], fps: float) -> Generator[None, Any, None]:
    """A started imageio-ffmpeg writer for RGB frames of ``size`` (width, height), even sides.

    Same settings as ``write_video`` in ``rl_navigation.localization_video`` (two copies in two
    distributions: rl-navigation must not import rl-core, so there is no lower package to share).
    """
    writer = require_imageio_ffmpeg().write_frames(
        path,
        size,
        fps=fps,
        macro_block_size=1,  # the frame is already even, so ffmpeg must not rescale it
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        ffmpeg_log_level="error",
    )
    writer.send(None)  # start the generator
    return writer


class TrainingProgress(Protocol):
    """Training state followed by :class:`TrainingVideoRecorder` (implemented by ``Trainer``)."""

    current_episode: int
    evaluating: bool


class EpisodeVideoRecorder(gym.Wrapper):
    """Record the episodes ``should_record`` selects, one ``<name_prefix>-episode-<N>.mp4`` each.

    Frames stream to ffmpeg: one after ``reset()`` and one per ``step()`` (steps + 1 for an
    episode), padded to even sides, at the environment's ``render_fps`` (30 when it has none).
    ``should_record(count)`` is called after each reset with the 0-based reset count; N in the
    file name is that count, or ``episode_number()`` when given.

    A clip ends at ``terminated or truncated``: later steps, until the next reset, are not
    recorded and do not reopen it. ``reset()`` and ``close()`` finish any open clip. A recorder
    dropped mid-clip saves the partial clip too (closing the writer waits for ffmpeg), without a
    warning. The folder is created here, after the arguments are checked, and a folder that
    already exists is warned about, since earlier clips of the same names are overwritten.
    """

    def __init__(
        self,
        env: gym.Env,
        video_folder: str,
        name_prefix: str,
        should_record: Callable[[int], bool],
        episode_number: Callable[[], int] | None = None,
    ):
        """
        Args:
            env: Gymnasium environment created with ``render_mode="rgb_array"``
            video_folder: Directory the clips are written to (created here)
            name_prefix: Clip file name prefix
            should_record: Called after each reset with the 0-based reset count; True records
            episode_number: Number used in the file name, called when a clip starts (default:
                the reset count)

        Raises:
            ValueError: ``env`` does not render ``rgb_array`` frames
        """
        if env.render_mode in (None, "human", "ansi"):
            raise ValueError(
                f"EpisodeVideoRecorder needs render_mode='rgb_array' frames, got "
                f"render_mode={env.render_mode!r}; create the environment with "
                "render_mode='rgb_array'."
            )
        super().__init__(env)
        self._video_folder = os.path.abspath(video_folder)
        self._name_prefix = name_prefix
        self._should_record = should_record
        self._episode_number = episode_number
        self._reset_count = 0
        self._writer: Generator[None, Any, None] | None = None
        if os.path.isdir(self._video_folder):
            warnings.warn(
                f"Overwriting existing videos at {self._video_folder} (clips with the same names "
                "are replaced); pass a different video_folder if this is not desired.",
                UserWarning,
                stacklevel=2,
            )
        os.makedirs(self._video_folder, exist_ok=True)

    @property
    def video_folder(self) -> str:
        """Absolute path of the directory the clips are written to."""
        return self._video_folder

    @property
    def name_prefix(self) -> str:
        """Clip file name prefix."""
        return self._name_prefix

    def _frame(self) -> np.ndarray:
        """The environment's current frame, padded to even sides."""
        return _pad_to_even(np.ascontiguousarray(self.env.render()))

    def _start_clip(self, count: int) -> None:
        number = self._episode_number() if self._episode_number is not None else count
        path = os.path.join(self._video_folder, f"{self._name_prefix}-episode-{number}.mp4")
        frame = self._frame()
        fps = float(self.env.metadata.get("render_fps") or _DEFAULT_FPS)
        self._writer = _open_writer(path, (frame.shape[1], frame.shape[0]), fps)
        self._writer.send(frame)

    def _finish_clip(self) -> None:
        if self._writer is not None:
            writer, self._writer = self._writer, None
            writer.close()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        """Reset, finishing any open clip first; start a new clip if ``should_record`` says so."""
        self._finish_clip()
        result = self.env.reset(seed=seed, options=options)
        count = self._reset_count
        self._reset_count += 1
        if self._should_record(count):
            self._start_clip(count)
        return result

    def step(self, action: Any) -> Any:
        """Step, recording the new frame; the clip ends at ``terminated or truncated``."""
        result = self.env.step(action)
        if self._writer is not None:
            self._writer.send(self._frame())
            if result[2] or result[3]:
                self._finish_clip()
        return result

    def close(self) -> None:
        """Finish any open clip, then close the environment."""
        self._finish_clip()
        super().close()


class TrainingVideoRecorder(EpisodeVideoRecorder):
    """Record every Nth training episode, named by training episode.

    The reset count includes the evaluation episodes run on the same environment, so it drifts
    away from the training episode number. This recorder follows ``progress`` instead: it never
    records evaluation episodes or resets before training starts, and writes
    ``cartpole-training-episode-<N>.mp4`` where N is the 1-based training episode.
    """

    def __init__(
        self,
        env: gym.Env,
        video_folder: str,
        progress: TrainingProgress,
        every: int,
    ):
        """
        Args:
            env: Gymnasium environment created with ``render_mode="rgb_array"``
            video_folder: Directory the episode clips are written to
            progress: Source of the current training episode and evaluation state
            every: Record every ``every``-th training episode (must be > 0)
        """
        if every <= 0:
            raise ValueError(f"every must be a positive integer, got {every!r}")

        def should_record(_reset_count: int) -> bool:
            episode = progress.current_episode
            return not progress.evaluating and episode > 0 and episode % every == 0

        super().__init__(
            env,
            video_folder,
            TRAINING_NAME_PREFIX,
            should_record,
            episode_number=lambda: progress.current_episode,
        )


def merge_episode_clips(video_dir: str, name_prefix: str) -> str | None:
    """
    Join the episode clips in ``video_dir`` into ``<name_prefix>-full.mp4`` and delete them.

    Clips are joined in episode order with ffmpeg's concat demuxer, which copies the encoded
    streams instead of re-encoding them, so memory use stays constant and merging is fast.
    All clips come from the same recorder and therefore share codec, frame size and frame
    rate, as the concat demuxer requires. The clips are only deleted once the merge succeeds.

    Args:
        video_dir: Directory containing ``<name_prefix>-episode-<N>.mp4`` clips
        name_prefix: Clip file name prefix

    Returns:
        Path of the merged video, or None if there were no clips to merge
    """
    pattern = re.compile(rf"^{re.escape(name_prefix)}-episode-(\d+)\.mp4$")
    clips = sorted(
        (int(match.group(1)), name)
        for name in os.listdir(video_dir)
        if (match := pattern.match(name))
    )
    if not clips:
        _logger.warning(
            "No episode clips matching '%s-episode-*.mp4' in '%s'; nothing to merge.",
            name_prefix,
            video_dir,
        )
        return None

    import imageio_ffmpeg

    clip_paths = [os.path.abspath(os.path.join(video_dir, name)) for _, name in clips]
    output_path = os.path.join(video_dir, f"{name_prefix}-full.mp4")

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as list_file:
        for path in clip_paths:
            escaped = path.replace("'", "'\\''")
            list_file.write(f"file '{escaped}'\n")
    try:
        subprocess.run(  # nosec B603
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                list_file.name,
                "-c",
                "copy",
                output_path,
            ],
            check=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to merge episode clips: {stderr}") from exc
    finally:
        os.remove(list_file.name)

    for path in clip_paths:
        os.remove(path)
    return output_path

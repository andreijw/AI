"""H.264 MP4s from RGB frames, pushed one at a time, so a long video is never held in memory.

Used by :mod:`rl_navigation.localization_video` and by rl-hardware's virtual robot recorder. NumPy
and the standard library only at import; imageio-ffmpeg (the ``video`` extra) is imported when the
first frame is written, and a missing install raises an ImportError naming the caller's extra.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
VIDEO_EXTRA = "rl-navigation's video extra (imageio-ffmpeg and matplotlib)"


def require_imageio_ffmpeg(extra: str = VIDEO_EXTRA) -> ModuleType:
    """The imageio_ffmpeg module, or an ImportError that says to install ``extra``."""
    try:
        import imageio_ffmpeg
    except ImportError as error:
        raise ImportError(f"Writing an MP4 needs imageio-ffmpeg: install {extra}.") from error
    return imageio_ffmpeg


def pad_to_even(frame: Image) -> Image:
    """``frame`` with its last row and column repeated where a side is odd (H.264 in yuv420p
    needs even sides); ``frame`` itself when both are even."""
    rows, cols = frame.shape[:2]
    if rows % 2 == 0 and cols % 2 == 0:
        return frame
    return np.pad(frame, ((0, rows % 2), (0, cols % 2), (0, 0)), mode="edge")


def taken(path: Path) -> bool:
    """Whether writing ``path`` would replace something: a file, or a link (even a dangling one,
    whose target the write would create)."""
    return path.exists() or path.is_symlink()


class VideoWriter:
    """An H.264 MP4 at ``fps``, written as RGB uint8 frames of one size are appended.

    The file is opened at the first frame, so a writer given none writes no file. Use it as a
    context manager, or call :meth:`close`.

    Args:
        path: The MP4 to write.
        fps: Frames per second.
        extra: The install that provides imageio-ffmpeg, named if it is missing.
    """

    def __init__(self, path: Path, fps: float, extra: str = VIDEO_EXTRA) -> None:
        self.path = Path(path)
        self.fps = fps
        self.extra = extra
        self.count = 0
        self._size = (0, 0)  # width, height of the first frame, padded
        self._frames: Generator[None, Any, None] | None = None

    def append(self, frame: Image) -> None:
        """Write ``frame``, padded to even sides.

        Raises:
            ImportError: imageio-ffmpeg is not installed.
            ValueError: ``frame`` is not the first frame's size.
        """
        padded = pad_to_even(frame)
        size = (padded.shape[1], padded.shape[0])
        if self._frames is None:
            ffmpeg = require_imageio_ffmpeg(self.extra)
            # macro_block_size=1: the frame is already even, so ffmpeg must not rescale it.
            self._frames = ffmpeg.write_frames(
                str(self.path),
                size,
                fps=self.fps,
                macro_block_size=1,
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
                ffmpeg_log_level="error",
            )
            self._frames.send(None)  # start the generator
            self._size = size
        elif size != self._size:
            raise ValueError(
                f"VideoWriter: frame {self.count} is {size[0]} x {size[1]}, "
                f"not {self._size[0]} x {self._size[1]} as the first."
            )
        self._frames.send(np.ascontiguousarray(padded))
        self.count += 1

    def close(self) -> None:
        """Finish the file (nothing when no frame was written)."""
        if self._frames is not None:
            self._frames.close()
            self._frames = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def write_video(path: Path, frames: Iterable[Image], fps: float, extra: str = VIDEO_EXTRA) -> int:
    """Write RGB uint8 frames of one size to an H.264 MP4 at ``fps``, padded to even sides.

    Returns:
        The number of frames written (none writes no file).

    Raises:
        ImportError: imageio-ffmpeg is not installed.
        ValueError: A frame of a different size from the first.
    """
    with VideoWriter(path, fps=fps, extra=extra) as writer:
        for frame in frames:
            writer.append(frame)
    return writer.count

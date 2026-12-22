"""rl_navigation.video: the H.264 MP4 writer shared by the localization video and the virtual robot's
recorder. Frames are pushed one at a time, so a recording never holds the whole video in memory."""

import sys

import numpy as np
import pytest

from rl_navigation import video
from tests.helpers import needs_symlinks, needs_video


def frame(value, rows=21, cols=33):
    return np.full((rows, cols, 3), value, dtype=np.uint8)


@needs_video
def test_pushed_frames_make_an_mp4_of_their_size_padded_to_even_sides(tmp_path):
    import imageio_ffmpeg

    path = tmp_path / "pushed.mp4"
    with video.VideoWriter(path, fps=12) as writer:
        for k in range(5):
            writer.append(frame(40 * k))
    assert writer.count == 5
    reader = imageio_ffmpeg.read_frames(str(path))
    meta = next(reader)
    assert tuple(meta["size"]) == (34, 22)
    assert meta["fps"] == pytest.approx(12)
    assert sum(1 for _ in reader) == 5


def test_no_frame_writes_no_file(tmp_path):
    path = tmp_path / "empty.mp4"
    with video.VideoWriter(path, fps=10) as writer:
        pass
    assert writer.count == 0
    assert not path.exists()


@needs_video
def test_a_frame_of_another_size_is_refused(tmp_path):
    with video.VideoWriter(tmp_path / "a.mp4", fps=10) as writer:
        writer.append(frame(0))
        with pytest.raises(ValueError, match="frame 1 is 8 x 6"):
            writer.append(frame(0, rows=6, cols=8))


def test_a_missing_imageio_ffmpeg_names_the_callers_extra(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    extra = "rl-hardware's virtual extra"
    writer = video.VideoWriter(tmp_path / "a.mp4", fps=10, extra=extra)
    with pytest.raises(ImportError, match=extra), writer:
        writer.append(frame(0))
    assert not (tmp_path / "a.mp4").exists()


def test_write_video_is_the_pushed_writer_over_an_iterable(tmp_path, monkeypatch):
    pushed = []

    class Recording:
        def __init__(self, path, fps, extra):
            self.count = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return None

        def append(self, image):
            pushed.append(image)
            self.count += 1

    monkeypatch.setattr(video, "VideoWriter", Recording)
    frames = [frame(k) for k in range(3)]
    assert video.write_video(tmp_path / "a.mp4", iter(frames), fps=10) == 3
    assert pushed == frames


def test_pad_to_even_pads_odd_sides_with_the_edge_and_keeps_even_ones():
    frame = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
    padded = video.pad_to_even(frame)
    assert padded.shape == (6, 8, 3)
    np.testing.assert_array_equal(padded[:5, :7], frame)
    np.testing.assert_array_equal(padded[5, :7], frame[4])
    np.testing.assert_array_equal(padded[:5, 7], frame[:, 6])
    even = np.zeros((4, 6, 3), dtype=np.uint8)
    assert video.pad_to_even(even) is even


def test_taken_is_a_file(tmp_path):
    assert not video.taken(tmp_path / "free.mp4")
    (tmp_path / "file.mp4").write_bytes(b"")
    assert video.taken(tmp_path / "file.mp4")


@needs_symlinks
def test_taken_is_any_link(tmp_path):
    (tmp_path / "dangling.mp4").symlink_to(tmp_path / "nowhere")
    assert video.taken(tmp_path / "dangling.mp4"), "writing through it would create its target"

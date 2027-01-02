"""Frames of the virtual robot, rendered offscreen on its clock: what ``--record`` writes to an MP4.

:class:`Recorder` renders a camera following the robot at exact virtual times, burns in a caption
and the robot's state with MuJoCo's own text overlay, and pastes a map with the robot and its path
in the top-right corner. It reads only the robot (its pose, drive and LED), never what drives it, so
keys, a script or a policy can drive a recorded robot alike. The map is the room's, or the map the
robot has built when given one (:attr:`Recorder.slam_map`, which ``--explore`` sets to SLAM's): free
white, occupied dark, never seen grey, with the true pose and path over it, so a map that drifted
from the room shows against them; a simulated person (``--follow``) is a blue dot.

Offscreen rendering needs no display, but MuJoCo picks its GL backend when it is imported:
:func:`gl_backend` says which to set in ``MUJOCO_GL`` before that. MuJoCo is imported inside the
functions that use it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import TracebackType
from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import ArrayLike

from rl_navigation.sim.render import (
    FREE_COLOUR,
    HEADING_COLOUR,
    OBSTACLE_COLOUR,
    ROBOT_COLOUR,
    Image,
    arena_image,
    paint_path,
    paint_points,
    paint_pose,
)

if TYPE_CHECKING:
    import mujoco

    from rl_hardware.virtual.robot import VirtualRobot
    from rl_navigation.sim.geometry import Arena

PATH_COLOUR = (230, 120, 40)
PERSON_COLOUR = (40, 90, 220)
UNKNOWN_COLOUR = (170, 170, 170)  # a map's never seen cells
INSET_MARGIN = 10  # pixels between the map and the frame's edges
INSET_FRACTION = 3  # the map's longer side is the frame's shorter side over this
MAX_GEOMS = 10_000
MIN_FRAME_SIDE = 64  # pixels: room for the map inset (a third of the shorter side) and its margins
FOLLOW_DISTANCE = 1.2  # metres from the robot
FOLLOW_ELEVATION = -35.0  # degrees: looking down at it


class RenderError(RuntimeError):
    """MuJoCo could not open an offscreen GL context here."""


def gl_backend(environ: Mapping[str, str], platform: str) -> str | None:
    """The ``MUJOCO_GL`` to set before importing MuJoCo to render offscreen, or None to leave it.

    On Linux, EGL, whatever ``DISPLAY`` says: over ``ssh -X`` GLFW would render through the
    forwarded X server. A backend the user chose is kept. Elsewhere MuJoCo's default works.
    """
    if platform.startswith("linux") and "MUJOCO_GL" not in environ:
        return "egl"
    return None


def follow(camera: mujoco.MjvCamera, model: mujoco.MjModel) -> None:
    """Point the viewer's ``camera`` at the robot's base and keep it there as it drives (the mouse
    still orbits and zooms)."""
    import mujoco

    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = model.body("base").id
    camera.distance = FOLLOW_DISTANCE
    camera.elevation = FOLLOW_ELEVATION


def check_frame_size(size: tuple[int, int]) -> None:
    """Refuse a frame ``(width, height)`` that H.264 in yuv420p would pad (an odd side) or that has no
    room for the map inset.

    Raises:
        ValueError: A side that is odd or under :data:`MIN_FRAME_SIDE`.
    """
    if min(size) < MIN_FRAME_SIDE or any(side % 2 for side in size):
        raise ValueError(f"both sides must be even and at least {MIN_FRAME_SIDE} pixels")


class LastLine:
    """A text sink for ``print`` that keeps only its latest complete line (:attr:`last`)."""

    def __init__(self) -> None:
        self.last = ""
        self._partial = ""

    def write(self, text: str) -> int:
        *lines, self._partial = (self._partial + text).split("\n")
        if lines:
            self.last = lines[-1]
        return len(text)


#: A map, as SLAM keeps it: ``(log_odds, observed)``, each ``(rows, cols)`` over the room, row 0 at
#: y = 0, in its own cells (``OccupancyMap.grid_window_state``).
MapState = tuple[ArrayLike, ArrayLike]


def map_image(
    log_odds: ArrayLike,
    observed: ArrayLike,
    shape: tuple[int, int],
    pixels_per_metre: float,
    cell_size: float,
) -> Image:
    """``(rows, cols, 3)`` an occupancy map of ``cell_size`` metre cells drawn as
    :func:`arena_image` draws the room, y up: a pixel takes the cell under its centre (pixels past
    the map take its edge cells), free where seen with log-odds below 0, occupied where above,
    unknown (:data:`UNKNOWN_COLOUR`) otherwise."""
    logs = np.asarray(log_odds, dtype=np.float64)
    seen = np.asarray(observed, dtype=bool)
    rows, cols = shape
    y = (rows - 1 - np.arange(rows) + 0.5) / pixels_per_metre
    x = (np.arange(cols) + 0.5) / pixels_per_metre
    i = np.clip((y / cell_size).astype(int), 0, logs.shape[0] - 1)[:, None]
    j = np.clip((x / cell_size).astype(int), 0, logs.shape[1] - 1)[None, :]
    picked, known = logs[i, j], seen[i, j]
    image = np.empty((rows, cols, 3), dtype=np.uint8)
    image[...] = UNKNOWN_COLOUR
    image[known & (picked < 0.0)] = FREE_COLOUR
    image[known & (picked > 0.0)] = OBSTACLE_COLOUR
    return image


def _font_scale(height: int) -> int:
    """MuJoCo's font scale for a frame ``height`` pixels high: 100 up to 360, 150 at 720, ...,
    300 at most (the scales are multiples of 50)."""
    return min(max(50 * round(height / 240), 100), 300)


class Recorder:
    """Renders the robot's frames and hands each to ``sink``.

    Args:
        robot: The robot to film; its model's offscreen buffer is raised to ``size`` if smaller.
        arena: The room, for the map inset.
        sink: Receives each frame, ``(height, width, 3)`` uint8 RGB (a VideoWriter's ``append``).
        size: ``(width, height)`` in pixels.
        fps: Frames per virtual second, for :meth:`start`.

    Raises:
        RenderError: No offscreen GL context could be opened.
    """

    def __init__(
        self,
        robot: VirtualRobot,
        arena: Arena,
        sink: Callable[[Image], None],
        *,
        size: tuple[int, int] = (1280, 720),
        fps: float = 30.0,
    ) -> None:
        import mujoco

        self.robot = robot
        self.sink = sink
        self.fps = fps
        self.caption = ""
        #: None for the room in the inset, or a function giving the map to draw instead.
        self.slam_map: Callable[[], MapState] | None = None
        self.out = LastLine()  # give it to the run's out: the latest sonar line is shown
        width, height = size
        model = robot.model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        gl = None
        try:
            gl = mujoco.GLContext(width, height)
            gl.make_current()
            self._context = mujoco.MjrContext(model, _font_scale(height))
        except Exception as error:  # mujoco.FatalError, or the GL binding's own errors
            if gl is not None:
                gl.free()
            raise RenderError(f"{type(error).__name__}: {error}") from error
        self._gl = gl
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._context)
        self._scene = mujoco.MjvScene(model, maxgeom=MAX_GEOMS)
        self._option = mujoco.MjvOption()
        self._camera = mujoco.MjvCamera()
        follow(self._camera, model)
        self._viewport = mujoco.MjrRect(0, 0, width, height)
        self._pixels = np.empty((height, width, 3), dtype=np.uint8)
        self._ppm = min(width, height) / INSET_FRACTION / max(arena.width, arena.height)
        self._map = arena_image(arena, self._ppm)
        self._room_width = arena.width
        self._trail = np.zeros(self._map.shape[:2], dtype=bool)  # the pixels of the path so far
        self._last_xy = robot.true_pose()[:2]
        self._closed = False

    def start(self, seconds: float) -> int:
        """Render ``round(seconds * fps)`` frames, frame k at ``k / fps`` seconds from now on the
        robot's clock (the first now), as the clock reaches them. Returns the number of frames."""
        clock = self.robot.clock
        count = round(seconds * self.fps)
        start = clock.now_ns()

        def shoot(k: int) -> Callable[[], None]:
            def action() -> None:
                if self._closed or self.robot.closed:
                    return
                self.sink(self.frame())
                if k + 1 < count:
                    clock.schedule(start + round((k + 1) * 1e9 / self.fps), shoot(k + 1))

            return action

        if count > 0:
            clock.schedule(start, shoot(0))
        return count

    def frame(self) -> Image:
        """The robot now: the camera's view, the overlay text and the map inset."""
        import mujoco

        if self._closed:
            raise RuntimeError("The recorder is closed.")
        model, data = self.robot.model, self.robot.data
        mujoco.mjv_updateScene(
            model, data, self._option, None, self._camera, mujoco.mjtCatBit.mjCAT_ALL, self._scene
        )
        mujoco.mjr_render(self._viewport, self._scene, self._context)
        status = self.status()
        mujoco.mjr_overlay(
            mujoco.mjtFont.mjFONT_NORMAL,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            self._viewport,
            "\n".join(status),
            "\n".join(status.values()),
            self._context,
        )
        if self.caption:
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_BIG,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                self._viewport,
                self.caption,
                "",
                self._context,
            )
        mujoco.mjr_readPixels(self._pixels, None, self._viewport, self._context)
        image = np.flipud(self._pixels).copy()  # OpenGL's row 0 is the bottom
        self._paste_inset(image)
        return image

    def status(self) -> dict[str, str]:
        """The state the overlay shows now, label to value: the time, the wheel speeds (left /
        right), the drive running or halted, the first LED, and the latest sonar line."""
        robot = self.robot
        left, right = robot.drive.speeds
        led = "-"
        if robot.led_pins:
            led = "on" if robot.chip.level(next(iter(robot.led_pins.values()))) else "off"
        return {
            "time": f"{robot.clock.now_ns() / 1e9:.2f} s",
            "wheels": f"{left:+.2f} / {right:+.2f} m/s",
            "drive": "halted" if robot.drive.halted else "running",
            "LED": led,
            "sonars": self.out.last.strip() or "-",
        }

    def _paste_inset(self, image: Image) -> None:
        pose = self.robot.true_pose()
        segment = np.zeros_like(self._map)
        paint_path(segment, [self._last_xy, pose[:2]], PATH_COLOUR, self._ppm)
        self._trail |= segment.any(axis=-1)
        self._last_xy = pose[:2]
        if self.slam_map is None:
            inset = self._map.copy()
        else:
            log_odds, observed = self.slam_map()
            cell = self._room_width / np.shape(log_odds)[1]  # the map spans the room
            inset = map_image(log_odds, observed, self._map.shape[:2], self._ppm, cell)
        inset[self._trail] = PATH_COLOUR
        radius = self.robot.geometry.wheel_base / 2
        paint_pose(inset, pose, radius, ROBOT_COLOUR, HEADING_COLOUR, self._ppm)
        person = self.robot.person
        if person is not None:
            from rl_hardware.virtual.person import PERSON_RADIUS

            where = person.position(self.robot.clock.now_ns())
            size = max(3, round(2 * PERSON_RADIUS * self._ppm))
            paint_points(inset, where, PERSON_COLOUR, size, self._ppm)
        inset = np.pad(inset, ((1, 1), (1, 1), (0, 0)))
        inset[[0, -1], :] = OBSTACLE_COLOUR
        inset[:, [0, -1]] = OBSTACLE_COLOUR
        rows, cols = inset.shape[:2]  # at most a third of the frame's shorter side, and the border
        left = image.shape[1] - INSET_MARGIN - cols
        image[INSET_MARGIN : INSET_MARGIN + rows, left : left + cols] = inset

    def close(self) -> None:
        """Free the GL context; later scheduled frames are skipped."""
        if not self._closed:
            self._closed = True
            self._context.free()
            self._gl.free()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

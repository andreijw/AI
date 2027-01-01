"""A SLAM map saved as a ``.npz`` file and loaded in a later session.

A :class:`SavedMap` is a frozen copy of an :class:`~rl_navigation.mapping.grid.OccupancyGrid`
(its log-odds, its observed cells, resolution, origin and log-odds model), with the box the
planner crops it to, named places and a JSON ``meta`` record of where it came from. It holds no
sensor: :meth:`SavedMap.grid` makes the grid for whichever sensor the later session has.

**Format version 1.** A ``np.savez_compressed`` archive holding exactly these members:

- ``format``: 0-d text, ``"rl_navigation.saved_map"``;
- ``version``: 0-d int64, ``1``;
- ``log_odds``: float64 ``(rows, cols)``, each cell's log-odds, within the model's clamps;
- ``observed``: bool ``(rows, cols)``, the cells a scan updated, every non-zero cell included;
- ``resolution``: 0-d float64, the cell side in metres;
- ``origin``: float64 ``(2,)``, the grid's lower-left corner in metres;
- ``log_odds_model``: float64 ``(4,)``, ``l_occ``, ``l_free``, ``l_min``, ``l_max``;
- ``planning_box``: float64 ``(4,)``, ``(x_min, y_min, x_max, y_max)``, whole cells of the grid;
- ``place_names``: text ``(K,)``, unique names;
- ``place_poses``: float64 ``(K, 3)``, ``(x, y, theta)`` inside the box, theta in ``[-pi, pi)``;
- ``meta``: 0-d text, a JSON object.

**Loading a file that is not one.** A map file may come from anywhere, so :meth:`SavedMap.load`
refuses every other file as a :class:`MapFileError` whose message starts with the path: never
another exception, never by unpickling (each member is read with ``allow_pickle=False``), and
never by inflating a member past a saved map's size. It reads the zip archive member by member and
checks, in order:

1. the archive: it opens as a zip archive, no member name is repeated, and every member is stored
   or deflated (zipfile bounds a read's inflation only for these), before any member is opened;
2. the ``format``, then the ``version`` (so a later version's file is refused as one, whatever its
   keys), then the exact set of members;
3. each member as it is read: its stored size against its cap, then its ``.npy`` header (format
   1.0 or 2.0, a type of non-zero width, every dimension within the member's cap, and no more
   data declared than is stored), all before its data is read, then its data, unpickling
   refused, text holding only Unicode code points, then its type and shape;
4. the log-odds model, the place count (before the names are read one by one), names and poses
   paired and the names unique, then ``meta``'s length, depth (:data:`MAX_META_DEPTH`, counted
   without recursion, so alike on every platform) and JSON;
5. last the rules a :class:`SavedMap` built in memory keeps too: the cell count, finite log-odds
   within the clamps, the observed mask, resolution, origin, the planning box on the grid's cell
   lines, the places and ``meta``.

Imports NumPy, ``rl_navigation.sim`` and ``rl_navigation.mapping`` only, so it runs on the robot.
"""

import errno
import json
import math
import os
import warnings
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import IO, Any, Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.mapping.grid import LogOddsModel, OccupancyGrid, grid_window
from rl_navigation.sim.geometry import FloatArray
from rl_navigation.sim.kinematics import wrap_angle
from rl_navigation.sim.sensors import RangeSensor

#: The ``format`` member's value: what marks a file as a saved map.
MAP_FORMAT = "rl_navigation.saved_map"
#: The format version this release writes and the only one it reads.
MAP_FORMAT_VERSION = 1
#: The most cells a saved map holds: 2048 x 2048, a 51 m square at SLAM's 2.5 cm (102 m at 5 cm).
MAX_CELLS = 2048 * 2048
#: The most named places a saved map holds.
MAX_PLACES = 1000
#: The longest place name, in characters.
MAX_NAME_LENGTH = 64
#: The longest ``meta`` record, in characters of its JSON text.
MAX_META_CHARS = 65536
#: The deepest ``meta`` record: how many objects and arrays may enclose a value.
MAX_META_DEPTH = 32

_KEYS = (
    "format",
    "version",
    "log_odds",
    "observed",
    "resolution",
    "origin",
    "log_odds_model",
    "planning_box",
    "place_names",
    "place_poses",
    "meta",
)
# The compression methods a member may use. zipfile bounds each read's inflation only for these:
# bzip2 and lzma inflate a whole block before the size is checked, so a small file whose directory
# lies about a member's size would inflate far past its cap.
_COMPRESSIONS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
# What zipfile and the ``.npy`` reader raise on a damaged archive (ValueError includes a name that
# is not the UTF-8 it is flagged as).
_DAMAGED = (
    zipfile.BadZipFile,
    zlib.error,
    EOFError,
    OSError,
    ValueError,
    RuntimeError,
    NotImplementedError,
)
# The errors of a hard link on a file system without them (FAT, some network shares).
_NO_HARD_LINKS = frozenset({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})
# Room for a member's ``.npy`` magic and header beside its data.
_HEADER_BYTES = 1024
# The most data bytes each member may hold: a member stored larger is refused before it is read.
_PAYLOAD_CAPS = {
    "format": 4 * MAX_NAME_LENGTH,
    "version": 8,
    "log_odds": 8 * MAX_CELLS,
    "observed": MAX_CELLS,
    "resolution": 8,
    "origin": 16,
    "log_odds_model": 32,
    "planning_box": 32,
    "place_names": 4 * MAX_NAME_LENGTH * MAX_PLACES,
    "place_poses": 24 * MAX_PLACES,
    "meta": 4 * MAX_META_CHARS,
}
_FLOAT, _BOOL, _TEXT = "f8", "b1", "U"
_LAST_CODE_POINT = 0x10FFFF
# Each content member's dtype, its shape (None: any length) and the words for both.
_TYPES: dict[str, tuple[str, tuple[int | None, ...], str]] = {
    "log_odds": (_FLOAT, (None, None), "a 2-D float64 array"),
    "observed": (_BOOL, (None, None), "a 2-D bool array"),
    "resolution": (_FLOAT, (), "one float64"),
    "origin": (_FLOAT, (2,), "2 float64 values"),
    "log_odds_model": (_FLOAT, (4,), "4 float64 values"),
    "planning_box": (_FLOAT, (4,), "4 float64 values"),
    "place_names": (_TEXT, (None,), "a 1-D text array"),
    "place_poses": (_FLOAT, (None, 3), "a (K, 3) float64 array"),
    "meta": (_TEXT, (), "one text"),
}
# A place name may not hold these: they separate names and values on a command line.
_NAME_SEPARATORS = ("=", ",")

Pose = tuple[float, float, float]

#: Why a robot cannot be sent to a place (:func:`place_problem`), in the order checked.
OFF_MAP: Final = "off_map"
UNOBSERVED: Final = "unobserved"
OCCUPIED: Final = "occupied"
TOO_CLOSE: Final = "too_close"
PlaceProblem = Literal["off_map", "unobserved", "occupied", "too_close"]


def place_problem(
    occupied: NDArray[np.bool_],
    observed: NDArray[np.bool_],
    resolution: float,
    origin: tuple[float, float],
    box: tuple[float, float, float, float],
    xy: ArrayLike,
    clearance: float,
) -> PlaceProblem | None:
    """Why a robot whose footprint has radius ``clearance`` cannot stand at ``xy`` on a map, or
    None when it can. In this order:

    1. ``"off_map"``: ``xy`` is not finite or lies outside ``box`` (its edges are inside);
    2. ``"unobserved"``: no scan reached its cell, so nothing is known there;
    3. ``"occupied"``: its cell is occupied;
    4. ``"too_close"``: an occupied cell, or an edge of ``box`` (the planner's walls), lies closer
       than ``clearance`` to ``xy``: the distance to the nearest point of a cell's square, so a
       footprint exactly ``clearance`` from it fits.

    The planner's inflation band is not checked: the navigator drives to the nearest free cell
    within its ``goal_tolerance`` when the goal lies in it. Nor are unobserved cells near ``xy``:
    a planner that blocks them (``unknown_blocked``) may then find no path to a place this accepts.

    Args:
        occupied: ``(rows, cols)`` the map's occupied cells.
        observed: ``(rows, cols)`` the cells a scan updated.
        resolution: Cell side in metres.
        origin: ``(x0, y0)``, the grid's lower-left corner.
        box: ``(x_min, y_min, x_max, y_max)``, the part of the grid a robot may be sent to.
        xy: ``(2,)`` the place in the map's frame.
        clearance: The footprint's radius in metres (>= 0).

    Raises:
        ValueError: A ``clearance`` that is not finite and at least 0.
    """
    if not (math.isfinite(clearance) and clearance >= 0.0):
        raise ValueError(f"place_problem clearance must be finite and at least 0, got {clearance}.")
    x, y = (float(value) for value in np.asarray(xy, dtype=np.float64).reshape(2))
    x_min, y_min, x_max, y_max = box
    if not (x_min <= x <= x_max and y_min <= y <= y_max):  # a NaN fails each comparison
        return OFF_MAP
    rows, cols = occupied.shape
    x0, y0 = origin
    row = min(int(math.floor((y - y0) / resolution)), rows - 1)
    col = min(int(math.floor((x - x0) / resolution)), cols - 1)
    if not observed[row, col]:
        return UNOBSERVED
    if occupied[row, col]:
        return OCCUPIED
    if min(x - x_min, x_max - x, y - y_min, y_max - y) < clearance:
        return TOO_CLOSE
    reach = int(math.ceil(clearance / resolution)) + 1
    near = occupied[
        max(row - reach, 0) : min(row + reach + 1, rows),
        max(col - reach, 0) : min(col + reach + 1, cols),
    ]
    cells_row, cells_col = np.nonzero(near)
    if not len(cells_row):
        return None
    left = x0 + (cells_col + max(col - reach, 0)) * resolution
    bottom = y0 + (cells_row + max(row - reach, 0)) * resolution
    dx = np.maximum(np.maximum(left - x, x - (left + resolution)), 0.0)
    dy = np.maximum(np.maximum(bottom - y, y - (bottom + resolution)), 0.0)
    return TOO_CLOSE if float(np.hypot(dx, dy).min()) < clearance else None


class MapFileError(ValueError):
    """A file that is not a saved map this release reads; the message starts with its path."""


@dataclass(frozen=True, eq=False, repr=False)
class SavedMap:
    """A frozen occupancy map with its planning box, named places and a record of its origin.

    The arrays are read-only copies, ``places`` and ``meta`` read-only mappings, so a map loaded or
    taken from a grid never changes.

    Args:
        log_odds: ``(rows, cols)`` log-odds, finite and within ``model``'s clamps; at most
            :data:`MAX_CELLS` cells.
        observed: ``(rows, cols)`` bool, the cells a scan has updated; every non-zero cell.
        resolution: Cell side in metres (> 0).
        origin: ``(x0, y0)``, the grid's lower-left corner in metres.
        model: The log-odds model the map was built with.
        planning_box: ``(x_min, y_min, x_max, y_max)`` in metres, whole cells of the grid: the
            box the planner crops the map to (the arena).
        places: Name to ``(x, y, theta)``, in order; each name non-empty, at most
            :data:`MAX_NAME_LENGTH` printable characters, without a leading or trailing space,
            ``=`` or ``,``; each position inside ``planning_box`` (its edges included), each
            heading in ``[-pi, pi)``. At most :data:`MAX_PLACES`.
        meta: A JSON-serialisable mapping, at most :data:`MAX_META_CHARS` characters as JSON and
            nested at most :data:`MAX_META_DEPTH` deep.

    Raises:
        ValueError: Content that breaks one of these rules, naming the field.
    """

    log_odds: FloatArray
    observed: NDArray[np.bool_]
    resolution: float
    origin: tuple[float, float]
    model: LogOddsModel
    planning_box: tuple[float, float, float, float]
    places: Mapping[str, Pose] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.model, LogOddsModel):
            raise ValueError(f"SavedMap log_odds_model must be a LogOddsModel, got {self.model!r}.")
        log_odds = _log_odds(self.log_odds, self.model)
        observed = _observed(self.observed, log_odds)
        resolution = float(self.resolution)
        if not (math.isfinite(resolution) and resolution > 0.0):
            raise ValueError(f"SavedMap resolution must be finite and positive, got {resolution}.")
        origin = tuple(float(value) for value in self.origin)
        if len(origin) != 2 or not all(math.isfinite(value) for value in origin):
            raise ValueError(f"SavedMap origin must be two finite numbers, got {self.origin}.")
        box = tuple(float(value) for value in self.planning_box)
        if len(box) != 4:
            raise ValueError(f"SavedMap planning_box must be 4 numbers, got {self.planning_box}.")
        grid_window(
            log_odds.shape,
            (origin[0], origin[1]),
            resolution,
            (box[0], box[1], box[2], box[3]),
            owner="SavedMap planning_box",
        )
        set_field = object.__setattr__
        set_field(self, "log_odds", log_odds)
        set_field(self, "observed", observed)
        set_field(self, "resolution", resolution)
        set_field(self, "origin", origin)
        set_field(self, "planning_box", box)
        set_field(self, "places", MappingProxyType(_places(self.places, box)))
        set_field(self, "meta", MappingProxyType(_meta(self.meta)))

    def __repr__(self) -> str:
        rows, cols = self.log_odds.shape
        return (
            f"SavedMap({rows} x {cols} cells at {self.resolution:g} m, box {self.planning_box}, "
            f"{len(self.places)} places)"
        )

    @classmethod
    def from_grid(
        cls,
        grid: OccupancyGrid,
        planning_box: tuple[float, float, float, float],
        *,
        places: Mapping[str, ArrayLike] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> "SavedMap":
        """A copy of ``grid`` as it is now, with its planning box, places and meta.

        Args:
            grid: The grid; later updates to it do not change the map.
            planning_box: ``(x_min, y_min, x_max, y_max)``, whole cells of the grid.
            places: Name to ``(x, y, theta)``; each heading is wrapped into ``[-pi, pi)``.
            meta: A JSON-serialisable record of where the map came from.

        Raises:
            ValueError: Content that breaks a rule of :class:`SavedMap`.
        """
        wrapped: dict[str, Pose] = {}
        for name, pose in (places or {}).items():
            values = np.asarray(pose, dtype=np.float64)
            if values.shape != (3,):
                raise ValueError(f"SavedMap place {name!r} must be 3 numbers, got {pose!r}.")
            wrapped[name] = (float(values[0]), float(values[1]), float(wrap_angle(values[2])))
        return cls(
            np.array(grid.log_odds),
            np.array(grid.observed),
            grid.resolution,
            grid.origin,
            grid.model,
            planning_box,
            wrapped,
            dict(meta or {}),
        )

    def place_problem(self, xy: ArrayLike, clearance: float) -> PlaceProblem | None:
        """:func:`place_problem` on this map's occupied (``log_odds > 0``) and observed cells,
        within its planning box."""
        return place_problem(
            self.log_odds > 0.0,
            self.observed,
            self.resolution,
            self.origin,
            self.planning_box,
            xy,
            clearance,
        )

    def grid(self, sensor: RangeSensor) -> OccupancyGrid:
        """A new grid holding this map, whose :meth:`~OccupancyGrid.update` takes ``sensor``'s
        scans: the session's own lidar, whichever the map was built with."""
        return OccupancyGrid(
            sensor,
            self.log_odds.shape,
            self.resolution,
            self.model,
            self.origin,
            log_odds=self.log_odds,
            observed=self.observed,
        )

    def save(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> None:
        """Write the map to ``path`` in format version 1.

        The file is written beside the target as ``<name>.partial`` and synced to disk, then given
        the target's name. With ``overwrite`` it is renamed over the target. Otherwise a file of
        that name is refused, even one that appeared since the check: on Windows by a rename,
        which refuses an existing target; on POSIX by a hard link, the partial then removed; and
        on a file system without hard links (FAT, some network shares) by reserving the name with
        an exclusive create and renaming the partial over it. On POSIX the folder is synced after,
        so that the new name lasts. A save cut off part-way leaves the target as it was, except
        without hard links between the reservation and the rename: then an empty file has the
        target's name and the complete map is in the partial.

        Args:
            path: The file; its name must end in ``.npz`` (in any case).
            overwrite: Replace an existing file; otherwise an existing one is refused.

        Raises:
            ValueError: A name that does not end in ``.npz``.
            FileExistsError: The file exists (or is a link) and ``overwrite`` is false, even if
                it appeared while the map was written, or a ``.partial`` file of an earlier save
                that did not finish is in the way.
            OSError: The file cannot be written; the target is then as it was and no partial is
                left (a partial another program holds is a ``RuntimeWarning``).
        """
        target = Path(path)
        if target.suffix.lower() != ".npz":
            raise ValueError(f"{target}: a saved map's file name must end in .npz")
        if not overwrite and (target.exists() or target.is_symlink()):
            raise FileExistsError(f"{target} already exists; choose another name")
        partial = target.with_name(target.name + ".partial")
        try:
            file = partial.open("xb")
        except FileExistsError:
            raise FileExistsError(
                f"{partial} is left from a save that did not finish; move or delete it first"
            ) from None
        try:
            with file:
                np.savez_compressed(file, **self._arrays())
                file.flush()
                os.fsync(file.fileno())
            if overwrite:
                os.replace(partial, target)
            else:
                _take_new_name(partial, target)
        except BaseException:
            _remove_partial(partial)
            raise
        _sync_folder(target.parent)

    def _arrays(self) -> dict[str, Any]:
        names = list(self.places)
        model = self.model
        return {
            "format": np.array(MAP_FORMAT),
            "version": np.array(MAP_FORMAT_VERSION, dtype=np.int64),
            "log_odds": self.log_odds,
            "observed": self.observed,
            "resolution": np.array(self.resolution),
            "origin": np.array(self.origin),
            "log_odds_model": np.array([model.l_occ, model.l_free, model.l_min, model.l_max]),
            "planning_box": np.array(self.planning_box),
            "place_names": np.array(names, dtype=f"<U{MAX_NAME_LENGTH}"),
            "place_poses": np.array([self.places[name] for name in names]).reshape(-1, 3),
            "meta": np.array(_meta_text(self.meta)),
        }

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "SavedMap":
        """The saved map in ``path``.

        Raises:
            MapFileError: Any file that is not a saved map of format version 1 keeping every rule
                of :class:`SavedMap`, named in the message (a missing file, a folder, another
                archive, a damaged or truncated one, pickled data, a member too large).
        """
        source = Path(path)
        if not source.exists():
            raise MapFileError(f"{source} does not exist")
        if source.is_dir():
            raise MapFileError(f"{source} is not a saved map: it is a folder")
        try:
            archive = zipfile.ZipFile(source)
        except zipfile.BadZipFile as exc:
            raise MapFileError(f"{source} is not a saved map: not a zip archive ({exc})") from exc
        except _DAMAGED as exc:  # its central directory: a zip version zipfile lacks, a bad name
            raise MapFileError(f"{source} is damaged or cannot be read: {exc}") from exc
        with archive:
            try:
                arrays = _read_archive(source, archive)
            except MapFileError:
                raise
            except _DAMAGED as exc:
                raise MapFileError(f"{source} is damaged or truncated: {exc}") from exc
        return _from_arrays(source, arrays)


def _remove_partial(partial: Path) -> None:
    """Remove the partial of a save that failed, best-effort: a file another program holds (a
    virus scanner on Windows) is a warning, so the error that made the save fail is the one raised."""
    try:
        partial.unlink(missing_ok=True)
    except OSError as exc:
        warnings.warn(
            f"{partial} could not be removed ({exc}); remove it before saving there again",
            RuntimeWarning,
            stacklevel=4,
        )


def _take_new_name(partial: Path, target: Path) -> None:
    """Give ``partial`` the name ``target``, refusing a file that has it, even one made since it
    was checked (``FileExistsError``): a rename on Windows, which refuses an existing target; a
    hard link elsewhere, then the partial removed. Without hard links (FAT, some network shares)
    the name is reserved with an exclusive create and the partial renamed over it."""
    if os.name == "nt":
        os.rename(partial, target)
        return
    try:
        os.link(partial, target)
    except OSError as exc:
        if exc.errno not in _NO_HARD_LINKS:
            raise
        os.close(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL))
        try:
            os.replace(partial, target)
        except BaseException:
            os.unlink(target)  # the empty reservation
            raise
        return
    try:
        os.unlink(partial)
    except OSError as exc:  # the map is saved: say so, rather than report it as failed
        warnings.warn(
            f"the map is saved to {target}, but {partial} could not be removed ({exc}); remove "
            "it before saving there again",
            RuntimeWarning,
            stacklevel=3,
        )


def _sync_folder(folder: Path) -> None:
    """Sync ``folder`` to disk on POSIX, so a name just given in it survives a power cut; a
    failure is a warning, as the map is saved. Windows cannot open a folder for this, so it is
    skipped there."""
    if os.name == "nt":
        return
    try:
        descriptor = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except OSError as exc:
        warnings.warn(
            f"the map is saved, but its folder {folder} could not be synced to disk ({exc})",
            RuntimeWarning,
            stacklevel=3,
        )


def _read_archive(source: Path, archive: zipfile.ZipFile) -> dict[str, NDArray[Any]]:
    """Every member of a version 1 archive, each checked for size, header and type."""
    infos = archive.infolist()
    names = [info.filename for info in infos]
    if len(set(names)) != len(names):
        repeated = sorted({name for name in names if names.count(name) > 1})
        raise MapFileError(f"{source} is not a saved map: repeated members {repeated}")
    for info in infos:
        if info.compress_type not in _COMPRESSIONS:
            raise MapFileError(
                f"{source} is not a saved map: {info.filename!r} is compressed with method "
                f"{info.compress_type}; a saved map's members are stored or deflated"
            )
    members = {info.filename: info for info in infos}

    def read(key: str) -> NDArray[Any]:
        return _read_member(source, archive, members[f"{key}.npy"], key)

    if "format.npy" not in members or str(read("format")) != MAP_FORMAT:
        raise MapFileError(f"{source} is not a saved map (no '{MAP_FORMAT}' format member)")
    if "version.npy" not in members:
        raise MapFileError(f"{source} is not a saved map (no format version)")
    version = read("version")
    if version.shape != () or version.dtype.kind not in "iu":
        raise MapFileError(f"{source}: 'version' must be one integer, got {_described(version)}")
    if int(version) != MAP_FORMAT_VERSION:
        raise MapFileError(
            f"{source} is a saved map of format version {int(version)}; this release reads "
            f"version {MAP_FORMAT_VERSION}"
        )
    expected = {f"{key}.npy" for key in _KEYS}
    unexpected, missing = sorted(set(members) - expected), sorted(expected - set(members))
    if unexpected or missing:
        raise MapFileError(
            f"{source} is not a saved map of version {MAP_FORMAT_VERSION}: unexpected members "
            f"{unexpected}, missing members {missing}"
        )
    arrays = {}
    for key, (kind, shape, what) in _TYPES.items():
        array = read(key)
        if not _fits(array, kind, shape):
            raise MapFileError(f"{source}: {key!r} must be {what}, got {_described(array)}")
        arrays[key] = array
    return arrays


def _read_member(
    source: Path, archive: zipfile.ZipFile, info: zipfile.ZipInfo, key: str
) -> NDArray[Any]:
    """One member as an array, refused before its data is read when it is stored larger than a
    saved map allows or its header declares more data than it holds; never unpickled."""
    if info.file_size > _HEADER_BYTES + _PAYLOAD_CAPS[key]:
        raise MapFileError(
            f"{source}: {key!r} is larger than a saved map allows ({info.file_size} bytes)"
        )
    with archive.open(info) as member:
        declared = _declared_bytes(source, member, key)
    if declared > info.file_size:
        raise MapFileError(
            f"{source}: {key!r} declares {declared} bytes but holds {info.file_size}"
        )
    with archive.open(info) as member:
        try:
            array: NDArray[Any] = np.lib.format.read_array(member, allow_pickle=False)
        except ValueError as exc:
            if "allow_pickle" in str(exc):
                raise MapFileError(f"{source}: {key!r} holds pickled data") from exc
            raise
    if array.dtype.kind == "U" and _code_points(array).max(initial=0) > _LAST_CODE_POINT:
        # NumPy keeps any 4-byte value; Python refuses one past U+10FFFF with a SystemError
        raise MapFileError(f"{source}: {key!r} holds a character beyond Unicode")
    return array


def _code_points(array: NDArray[Any]) -> NDArray[np.uint32]:
    """The raw 4-byte code points of a text array, in its own byte order."""
    order = array.dtype.byteorder if array.dtype.byteorder in "<>" else "="
    return np.frombuffer(np.ascontiguousarray(array).tobytes(), dtype=np.dtype(f"{order}u4"))


def _declared_bytes(source: Path, member: IO[bytes], key: str) -> int:
    """The data size a ``.npy`` member's header declares."""
    try:
        version = np.lib.format.read_magic(member)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(member)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(member)
        else:
            raise ValueError(f"format {version[0]}.{version[1]}")
    except (ValueError, SyntaxError, TypeError) as exc:
        raise MapFileError(f"{source}: {key!r} is not a NumPy array ({exc})") from exc
    if dtype.itemsize == 0:  # it would declare 0 bytes for any number of elements
        raise MapFileError(f"{source}: {key!r} has a zero-width type ({dtype.str})")
    for length in shape:  # with a 0 beside it, a huge one declares 0 bytes, then overflows a read
        if not 0 <= length <= _PAYLOAD_CAPS[key]:
            raise MapFileError(f"{source}: {key!r} declares a dimension of {length}")
    return math.prod(shape) * dtype.itemsize


def _fits(array: NDArray[Any], kind: str, shape: tuple[int | None, ...]) -> bool:
    dtype_ok = array.dtype.kind == "U" if kind == _TEXT else array.dtype == np.dtype(kind)
    return (
        dtype_ok
        and array.ndim == len(shape)
        and all(want is None or have == want for have, want in zip(array.shape, shape, strict=True))
    )


def _described(array: NDArray[Any]) -> str:
    return f"{array.dtype} of shape {array.shape}"


def _from_arrays(source: Path, arrays: dict[str, NDArray[Any]]) -> SavedMap:
    """The map in a version 1 file's arrays, every rule of its content checked."""
    try:
        model = LogOddsModel(*(float(value) for value in arrays["log_odds_model"]))
    except ValueError as exc:
        raise MapFileError(f"{source}: 'log_odds_model' {exc}") from exc
    if len(arrays["place_names"]) > MAX_PLACES:
        raise MapFileError(
            f"{source}: 'place_names' holds {len(arrays['place_names'])} names; a saved map holds "
            f"at most {MAX_PLACES}"
        )
    names = [str(name) for name in arrays["place_names"]]
    poses = arrays["place_poses"]
    if len(names) != len(poses):
        raise MapFileError(
            f"{source}: 'place_names' holds {len(names)} names but 'place_poses' {len(poses)} poses"
        )
    if len(set(names)) != len(names):
        raise MapFileError(f"{source}: 'place_names' repeats a place name")
    places = {
        name: (float(x), float(y), float(theta))
        for name, (x, y, theta) in zip(names, poses, strict=True)
    }
    text = str(arrays["meta"])
    if len(text) > MAX_META_CHARS:
        raise MapFileError(f"{source}: 'meta' is longer than {MAX_META_CHARS} characters")
    if _json_depth(text) > MAX_META_DEPTH:
        raise MapFileError(f"{source}: 'meta' is nested more than {MAX_META_DEPTH} deep")
    try:
        meta = json.loads(text)
    except ValueError as exc:  # JSONDecodeError, or an integer too long to convert
        raise MapFileError(f"{source}: 'meta' is not JSON ({exc})") from exc
    box, origin = arrays["planning_box"], arrays["origin"]
    try:
        return SavedMap(
            arrays["log_odds"],
            arrays["observed"],
            float(arrays["resolution"]),
            (float(origin[0]), float(origin[1])),
            model,
            (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            places,
            meta,
        )
    except ValueError as exc:
        raise MapFileError(f"{source}: {exc}") from exc


def _log_odds(values: ArrayLike, model: LogOddsModel) -> FloatArray:
    array = np.array(values, dtype=np.float64)
    if array.ndim != 2 or array.size == 0:
        raise ValueError(f"SavedMap log_odds must be a non-empty 2-D array, got {array.shape}.")
    if array.size > MAX_CELLS:
        raise ValueError(
            f"SavedMap log_odds holds {array.size} cells; a saved map holds at most {MAX_CELLS}."
        )
    if not np.isfinite(array).all():
        raise ValueError("SavedMap log_odds must be finite.")
    if array.min() < model.l_min or array.max() > model.l_max:
        raise ValueError(
            f"SavedMap log_odds must lie within the model's clamps [{model.l_min:.4g}, "
            f"{model.l_max:.4g}], got [{array.min():.4g}, {array.max():.4g}]."
        )
    array.setflags(write=False)
    return array


def _observed(values: ArrayLike, log_odds: FloatArray) -> NDArray[np.bool_]:
    array = np.array(values)
    if array.dtype != np.bool_ or array.shape != log_odds.shape:
        raise ValueError(
            f"SavedMap observed must be a bool array of shape {log_odds.shape}, got "
            f"{_described(array)}."
        )
    if ((log_odds != 0.0) & ~array).any():
        raise ValueError("SavedMap observed must include every cell whose log-odds is not 0.")
    array.setflags(write=False)
    return array


def _places(places: Mapping[str, ArrayLike], box: tuple[float, ...]) -> dict[str, Pose]:
    if len(places) > MAX_PLACES:
        raise ValueError(f"SavedMap holds {len(places)} places; at most {MAX_PLACES}.")
    x_min, y_min, x_max, y_max = box
    checked: dict[str, Pose] = {}
    for name, pose in places.items():
        check_place_name(name)
        values = np.asarray(pose, dtype=np.float64)
        if values.shape != (3,):
            raise ValueError(f"SavedMap place {name!r} must be 3 numbers, got {pose!r}.")
        x, y, theta = (float(value) for value in values)
        # NaN and the infinities fail both comparisons, so they are refused here too.
        if not -math.pi <= theta < math.pi:
            raise ValueError(f"SavedMap place {name!r} heading {theta} is not in [-pi, pi).")
        if not (x_min <= x <= x_max and y_min <= y <= y_max):
            raise ValueError(f"SavedMap place {name!r} at ({x}, {y}) is outside the box {box}.")
        checked[name] = (x, y, theta)
    return checked


def check_place_name(name: object) -> None:
    """Refuse a place name :class:`SavedMap` would not hold: one that is not non-empty text of at
    most :data:`MAX_NAME_LENGTH` printable characters without a leading or trailing space, or that
    holds ``=`` or ``,`` (a command line's ``NAME=X,Y``).

    Raises:
        ValueError: The rule ``name`` breaks.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"SavedMap place name must be non-empty text, got {name!r}.")
    if len(name) > MAX_NAME_LENGTH:
        raise ValueError(
            f"SavedMap place name {name!r} is longer than {MAX_NAME_LENGTH} characters."
        )
    if not name.isprintable() or name != name.strip():
        raise ValueError(
            f"SavedMap place name {name!r} must be printable, without a newline or a leading or "
            "trailing space."
        )
    if any(separator in name for separator in _NAME_SEPARATORS):
        raise ValueError(f"SavedMap place name {name!r} may not hold '=' or ','.")


def _meta(meta: object) -> dict[str, Any]:
    """A plain copy of ``meta`` (its JSON round trip), within the length cap."""
    if not isinstance(meta, Mapping):
        raise ValueError(f"SavedMap meta must be a mapping, got {type(meta).__name__}.")
    text = _meta_text(meta)
    if len(text) > MAX_META_CHARS:
        raise ValueError(
            f"SavedMap meta is {len(text)} characters as JSON; at most {MAX_META_CHARS}."
        )
    if _json_depth(text) > MAX_META_DEPTH:
        raise ValueError(f"SavedMap meta is nested more than {MAX_META_DEPTH} deep.")
    copy: dict[str, Any] = json.loads(text)
    return copy


def _json_depth(text: str) -> int:
    """How deep the objects and arrays of JSON ``text`` nest, counted in one pass without recursion,
    so the cap holds alike on every platform (whether ``json`` runs out of stack before it depends
    on the platform's C stack). Brackets inside strings are skipped."""
    depth = deepest = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            deepest = max(deepest, depth)
        elif char in "]}":
            depth -= 1
    return deepest


def _meta_text(meta: Mapping[str, Any]) -> str:
    try:
        return json.dumps(dict(meta), allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"SavedMap meta must be JSON-serialisable: {exc}") from exc

"""rl_navigation.mapping.saved_map: a SLAM map saved as a ``.npz`` and loaded in a later session, and
every file that is not one refused as a :class:`MapFileError` (never another exception, never
unpickled, never inflated past a saved map's size: a member compressed other than stored or
deflated is refused before any is opened, and a member's header before its data is read).

The format's keys are written out here on purpose: a test that built its files from the module's
own key list would follow a change to the format instead of failing on it.
"""

import errno
import io
import json
import math
import os
import re
import struct
import tracemalloc
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rl_navigation.autonomy import SlamNavigator
from rl_navigation.autonomy.map_navigator import planning_map
from rl_navigation.mapping import saved_map as saved_map_module
from rl_navigation.mapping.grid import LIDAR_LOG_ODDS, OccupancyGrid
from rl_navigation.mapping.likelihood_field import FrozenGridMap
from rl_navigation.mapping.saved_map import (
    MAP_FORMAT,
    MAP_FORMAT_VERSION,
    MAX_CELLS,
    MAX_META_CHARS,
    MAX_META_DEPTH,
    MAX_NAME_LENGTH,
    MAX_PLACES,
    MapFileError,
    SavedMap,
)
from rl_navigation.planning import FollowerParams, NavigatorParams, OccupancyMap
from rl_navigation.sim import Arena, WheelOdometry, World, lidar
from tests.helpers import needs_symlinks

#: Format version 1's keys, as a saved map's file holds them.
KEYS = (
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
SENSOR = lidar(num_beams=90)
ARENA = Arena(3.0, 2.0, boxes=[[1.2, 0.6, 1.6, 1.2]])
RES = 0.05
SHAPE = (80, 100)  # the arena grown by 1 m on every side
ORIGIN = (-1.0, -1.0)
BOX = (0.0, 0.0, 3.0, 2.0)
PLACES = {"dock": (0.5, 0.5, 0.0), "door": (2.5, 1.5, -1.5)}
META = {"source": "a test", "seed": 3}


CALLS: list[str] = []


def _record_unpickling() -> "Recorder":
    CALLS.append("unpickled")
    return Recorder()


class Recorder:
    """Unpickling one of these appends to ``CALLS``: a file that holds one must be refused without
    the list ever growing."""

    def __reduce__(self):
        return (_record_unpickling, ())


def scanned_grid() -> OccupancyGrid:
    """A grid built from real lidar scans of ``ARENA`` at four poses, on the SLAM frame."""
    grid = OccupancyGrid(SENSOR, SHAPE, RES, LIDAR_LOG_ODDS, ORIGIN)
    rng = np.random.default_rng(5)
    for pose in ([0.5, 0.5, 0.0], [2.5, 1.5, 3.0], [0.6, 1.6, -1.0], [2.6, 0.4, 2.0]):
        world = World(ARENA, SENSOR, pose, [1.0, 1.0])
        readings, _ = world.read_sensors(rng)
        grid.update(pose, readings)
    return grid


@pytest.fixture(scope="module")
def grid() -> OccupancyGrid:
    return scanned_grid()


@pytest.fixture
def saved(grid) -> SavedMap:
    return SavedMap.from_grid(grid, BOX, places=PLACES, meta=META)


def file_arrays(saved: SavedMap) -> dict[str, np.ndarray]:
    """The arrays a version 1 file holds for ``saved``, written out from its public fields."""
    names = list(saved.places)
    return {
        "format": np.array(MAP_FORMAT),
        "version": np.array(MAP_FORMAT_VERSION, dtype=np.int64),
        "log_odds": np.array(saved.log_odds),
        "observed": np.array(saved.observed),
        "resolution": np.array(saved.resolution),
        "origin": np.array(saved.origin),
        "log_odds_model": np.array(
            [saved.model.l_occ, saved.model.l_free, saved.model.l_min, saved.model.l_max]
        ),
        "planning_box": np.array(saved.planning_box),
        "place_names": np.array(names, dtype=f"<U{MAX_NAME_LENGTH}"),
        "place_poses": np.array([saved.places[name] for name in names]).reshape(-1, 3),
        "meta": np.array(json.dumps(dict(saved.meta))),
    }


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> Path:
    with path.open("wb") as file:
        np.savez_compressed(file, **arrays)
    return path


def write_members(path: Path, members: dict[str, bytes]) -> Path:
    """A zip archive holding ``members`` as they are (not necessarily ``.npy`` arrays)."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, array, allow_pickle=True)
    return buffer.getvalue()


def file_members(saved: SavedMap) -> dict[str, bytes]:
    """The ``.npy`` members of a version 1 file for ``saved``, by name, to tamper with."""
    return {f"{key}.npy": npy_bytes(value) for key, value in file_arrays(saved).items()}


def header_only(descr: str, shape: tuple[int, ...]) -> bytes:
    """A ``.npy`` header declaring ``descr`` of ``shape``, with no data after it."""
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buffer, {"descr": descr, "fortran_order": False, "shape": shape}
    )
    return buffer.getvalue()


def refused(path: Path, pattern: str) -> None:
    """Loading ``path`` raises a :class:`MapFileError` whose message starts with the path and
    matches ``pattern`` after it (the path alone, a test's folder name, must not match)."""
    with pytest.raises(MapFileError) as refusal:
        SavedMap.load(path)
    message = str(refusal.value)
    assert message.startswith(str(path)), f"the message names the file first: {message}"
    assert re.search(pattern, message[len(str(path)) :]), message


def assert_same_map(loaded: SavedMap, saved: SavedMap) -> None:
    np.testing.assert_array_equal(loaded.log_odds, saved.log_odds, "log-odds, cell for cell")
    assert loaded.log_odds.dtype == np.float64
    np.testing.assert_array_equal(loaded.observed, saved.observed, "observed, cell for cell")
    assert loaded.resolution == saved.resolution
    assert loaded.origin == saved.origin
    assert loaded.model == saved.model
    assert loaded.planning_box == saved.planning_box
    assert list(loaded.places.items()) == list(saved.places.items()), "the places, in order"
    assert dict(loaded.meta) == dict(saved.meta)


# --- The round trip ------------------------------------------------------------------------------


def test_a_saved_map_loads_back_equal_cell_for_cell(saved, tmp_path):
    path = tmp_path / "room.npz"
    saved.save(path)
    loaded = SavedMap.load(path)
    assert_same_map(loaded, saved)
    assert saved.observed.any() and (saved.log_odds > 0).any() and (saved.log_odds < 0).any(), (
        "the map under test should hold occupied, free and unknown cells"
    )


def test_the_file_holds_exactly_format_version_1s_keys(saved, tmp_path):
    path = tmp_path / "room.npz"
    saved.save(path)
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == sorted(KEYS)
        assert str(data["format"]) == "rl_navigation.saved_map"
        assert int(data["version"]) == 1


def test_the_loaded_grid_is_the_saved_grid_for_this_sessions_sensor(grid, saved, tmp_path):
    path = tmp_path / "room.npz"
    saved.save(path)
    other = lidar(num_beams=36)
    loaded = SavedMap.load(path).grid(other)
    assert loaded.sensor is other, "the map is for whichever lidar the session has"
    assert (loaded.shape, loaded.resolution, loaded.origin, loaded.model) == (
        grid.shape,
        grid.resolution,
        grid.origin,
        grid.model,
    )
    np.testing.assert_array_equal(loaded.log_odds, grid.log_odds)
    np.testing.assert_array_equal(loaded.observed, grid.observed)
    np.testing.assert_array_equal(loaded.occupied(), grid.occupied())
    np.testing.assert_array_equal(loaded.free(), grid.free())
    frozen, again = (
        FrozenGridMap.from_grid(grid, reach=0.3),
        FrozenGridMap.from_grid(loaded, reach=0.3),
    )
    np.testing.assert_array_equal(again.occupied, frozen.occupied)
    np.testing.assert_array_equal(again.observed, frozen.observed)
    np.testing.assert_array_equal(again.field.values, frozen.field.values)
    assert again.bounds == frozen.bounds, "MCL would localize on the same frozen map"


def test_an_observed_cell_at_exactly_zero_survives_the_round_trip(tmp_path):
    log_odds = np.array([[0.0, 1.5], [-1.0, 0.0]])
    observed = np.array([[True, True], [True, False]])
    saved = SavedMap(log_odds, observed, 0.5, (0.0, 0.0), LIDAR_LOG_ODDS, (0.0, 0.0, 1.0, 1.0))
    saved.save(tmp_path / "zero.npz")
    loaded = SavedMap.load(tmp_path / "zero.npz")
    np.testing.assert_array_equal(loaded.observed, observed)
    np.testing.assert_array_equal(loaded.grid(SENSOR).observed, observed)


def test_from_grid_wraps_each_places_heading_into_minus_pi_to_pi(grid):
    saved = SavedMap.from_grid(grid, BOX, places={"a": (1.0, 1.0, 3 * math.pi / 2)})
    assert saved.places["a"] == pytest.approx((1.0, 1.0, -math.pi / 2))


def test_a_map_without_places_or_meta_round_trips(grid, tmp_path):
    saved = SavedMap.from_grid(grid, BOX)
    saved.save(tmp_path / "bare.npz")
    loaded = SavedMap.load(tmp_path / "bare.npz")
    assert dict(loaded.places) == {} and dict(loaded.meta) == {}
    assert_same_map(loaded, saved)


def test_a_2_5cm_map_round_trips_and_its_planner_plans_on_5cm_cells(tmp_path):
    """Test 12: format 1 carries the resolution, so a 2.5 cm map needs no new format; the frozen
    map's planner plans on its 5 cm view, the arena's 3 x 2 m in 60 x 40 cells."""
    fine = OccupancyGrid(SENSOR, (160, 200), RES / 2, LIDAR_LOG_ODDS, ORIGIN)
    rng = np.random.default_rng(5)
    for pose in ([0.5, 0.5, 0.0], [2.5, 1.5, 3.0]):
        world = World(ARENA, SENSOR, pose, [1.0, 1.0])
        fine.update(pose, world.read_sensors(rng)[0])
    saved = SavedMap.from_grid(fine, BOX)
    saved.save(tmp_path / "fine.npz")
    loaded = SavedMap.load(tmp_path / "fine.npz")
    assert_same_map(loaded, saved)
    assert loaded.resolution == 0.025
    world_map = planning_map(loaded, SENSOR)
    assert world_map.resolution == 0.05
    assert world_map.grid(0.125).shape == (40, 60)


def test_a_5cm_maps_planner_is_the_one_it_always_was(grid):
    """Test 12: a saved 5 cm map is planned on its own cells, as before the 5 cm view."""
    saved = SavedMap.from_grid(grid, BOX)
    made = planning_map(saved, SENSOR)
    before = OccupancyMap(saved.grid(SENSOR), box=BOX, unknown_blocked=True)
    for inflation in (*NavigatorParams().inflations(RES), 0.1):
        np.testing.assert_array_equal(made.grid(inflation).blocked, before.grid(inflation).blocked)
        np.testing.assert_array_equal(
            made.grid(inflation).occupied, before.grid(inflation).occupied
        )


def test_a_saved_map_is_a_read_only_copy_of_its_grid():
    grid = scanned_grid()
    saved = SavedMap.from_grid(grid, BOX, places=PLACES, meta=META)
    before = np.array(saved.log_odds)
    grid.update([1.0, 1.0, 0.0], np.full(SENSOR.num_readings, 0.5))
    np.testing.assert_array_equal(saved.log_odds, before, "later scans must not change the map")
    with pytest.raises(ValueError):
        saved.log_odds[0, 0] = 1.0
    with pytest.raises(ValueError):
        saved.observed[0, 0] = True
    with pytest.raises(TypeError):
        saved.places["new"] = (0.0, 0.0, 0.0)  # type: ignore[index]


def test_the_slam_loop_saves_its_grid_in_its_planning_box():
    loop = SlamNavigator.build(
        SENSOR,
        WheelOdometry(),
        [0.5, 0.5, 0.0],
        None,
        NavigatorParams(),
        FollowerParams(v_max=0.5, omega_max=2.0, dt=0.1),
        (3.0, 2.0),
    )
    readings, _ = World(ARENA, SENSOR, [0.5, 0.5, 0.0], [1.0, 1.0]).read_sensors(
        np.random.default_rng(1)
    )
    loop.step(np.zeros(2), readings)
    saved = loop.saved_map(meta={"status": "complete"})
    grid = loop.slam.grid
    np.testing.assert_array_equal(saved.log_odds, grid.log_odds)
    np.testing.assert_array_equal(saved.observed, grid.observed)
    assert (saved.resolution, saved.origin, saved.model) == (
        grid.resolution,
        grid.origin,
        grid.model,
    )
    assert saved.planning_box == (0.0, 0.0, 3.0, 2.0), "the arena the planner is cropped to"
    assert dict(saved.meta) == {"status": "complete"}
    placed = loop.saved_map(places={"dock": (1.0, 1.0, 3.5)})
    assert placed.places["dock"] == pytest.approx((1.0, 1.0, 3.5 - 2 * np.pi)), "heading wrapped"


# --- Refusing a file that is not a saved map -----------------------------------------------------


def test_a_map_of_another_format_version_is_refused(saved, tmp_path):
    for version in (0, 2):
        arrays = file_arrays(saved) | {"version": np.array(version, dtype=np.int64)}
        path = write_npz(tmp_path / f"v{version}.npz", arrays)
        refused(path, rf"format version {version}.*reads version 1")


def test_the_version_is_checked_before_the_keys(saved, tmp_path):
    arrays = file_arrays(saved) | {
        "version": np.array(2, dtype=np.int64),
        "rooms": np.arange(3),  # what a later version might add
    }
    refused(write_npz(tmp_path / "v2.npz", arrays), "format version 2")


def test_the_format_is_checked_before_the_version_and_the_keys(saved, tmp_path):
    arrays = file_arrays(saved) | {
        "format": np.array("rl_core.checkpoint"),
        "version": np.array(7, dtype=np.int64),
        "weights": np.arange(3),
    }
    refused(write_npz(tmp_path / "other.npz", arrays), "not a saved map")


@pytest.mark.parametrize(
    "change",
    [
        {"format": None},
        {"format": np.array("rl_navigation.something_else")},
        {"format": np.array(b"rl_navigation.saved_map")},  # bytes, not text
        {"format": np.array(["rl_navigation.saved_map"])},  # not one string
        {"version": None},
    ],
    ids=["no format", "another format", "format as bytes", "format as a list", "no version"],
)
def test_a_file_without_the_saved_maps_format_or_version_is_refused(saved, tmp_path, change):
    arrays = file_arrays(saved) | {key: value for key, value in change.items() if value is not None}
    for key, value in change.items():
        if value is None:
            del arrays[key]
    refused(write_npz(tmp_path / "map.npz", arrays), "not a saved map")


def test_a_record_of_another_tool_and_an_empty_archive_are_refused(tmp_path):
    record = write_npz(tmp_path / "trial.npz", {"poses": np.zeros((4, 3)), "meta": np.array("{}")})
    empty = write_npz(tmp_path / "empty.npz", {})
    for path in (record, empty):
        refused(path, "not a saved map")


def test_an_archive_holding_pickled_data_is_refused_without_unpickling(saved, tmp_path):
    arrays = file_arrays(saved) | {"meta": np.array([Recorder()], dtype=object)}
    path = tmp_path / "objects.npz"
    with path.open("wb") as file:
        np.savez(file, **arrays)
    CALLS.clear()
    refused(path, "'meta' holds pickled data")
    assert CALLS == [], "loading a map must never unpickle anything"


def test_a_member_that_is_not_a_numpy_array_is_refused(saved, tmp_path):
    members = file_members(saved)
    members["log_odds.npy"] = b"just some bytes, not an array"
    refused(write_members(tmp_path / "raw.npz", members), "'log_odds' is not a NumPy array")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"add": {"notes.txt": b"hello"}}, r"unexpected members.*notes\.txt"),
        ({"add": {"rooms.npy": npy_bytes(np.arange(3))}}, r"unexpected members.*rooms\.npy"),
        ({"drop": "observed.npy"}, r"missing.*observed"),
    ],
    ids=["a text member", "an extra array", "a missing array"],
)
def test_an_extra_or_missing_member_is_refused(saved, tmp_path, change, message):
    members = file_members(saved)
    members |= change.get("add", {})
    members.pop(change.get("drop", ""), None)
    refused(write_members(tmp_path / "members.npz", members), message)


def test_a_repeated_member_is_refused(saved, tmp_path):
    path = tmp_path / "repeated.npz"
    arrays = file_arrays(saved)
    with (
        pytest.warns(UserWarning, match="Duplicate name"),
        zipfile.ZipFile(path, "w") as archive,
    ):
        for key, value in arrays.items():
            archive.writestr(f"{key}.npy", npy_bytes(value))
        archive.writestr("log_odds.npy", npy_bytes(np.zeros(SHAPE)))
    refused(path, "repeated")


def test_a_member_larger_than_a_saved_map_allows_is_refused_before_it_is_read(
    saved, tmp_path, monkeypatch
):
    side = math.isqrt(MAX_CELLS) + 1
    huge = np.zeros((side, side))  # 33.6 MB of zeros that compress to a few tens of kilobytes
    arrays = file_arrays(saved) | {"log_odds": huge, "observed": np.zeros(huge.shape, bool)}
    path = write_npz(tmp_path / "huge.npz", arrays)
    assert path.stat().st_size < 1_000_000, "the test needs a file far smaller than its content"
    read = np.lib.format.read_array
    read_keys = []

    def spy(file, *args, **kwargs):
        array = read(file, *args, **kwargs)
        read_keys.append(array.shape)
        return array

    monkeypatch.setattr(np.lib.format, "read_array", spy)
    refused(path, "'log_odds' is larger than a saved map allows")
    assert (side, side) not in read_keys, "the oversized member must not be inflated"


def test_a_member_whose_header_declares_more_data_than_it_holds_is_refused(saved, tmp_path):
    members = file_members(saved)
    members["log_odds.npy"] = header_only("<f8", (200_000, 200_000)) + bytes(64)
    refused(
        write_members(tmp_path / "lying.npz", members), "'log_odds' declares .* bytes but holds"
    )


def nested(depth: int) -> str:
    """A JSON object ``depth`` levels deep, alternating objects and arrays."""
    return '{"a":[' * (depth // 2) + ('{"a":1}' if depth % 2 else "1") + "]}" * (depth // 2)


@pytest.mark.parametrize(
    "meta",
    [
        # Just past the cap: no platform's recursion limit is near it, so only the cap refuses it
        nested(MAX_META_DEPTH + 1),
        # 54,001 characters, under the length cap; Windows' C parser runs out of stack, Linux's does not
        '{"a":' * 9_000 + "1" + "}" * 9_000,
        json.dumps({"notes": "x" * MAX_META_CHARS}),
    ],
    ids=["one level too deep", "deeply nested", "too long"],
)
def test_meta_that_is_nested_too_deep_or_too_long_is_refused(saved, tmp_path, meta):
    arrays = file_arrays(saved) | {"meta": np.array(meta)}
    refused(write_npz(tmp_path / "meta.npz", arrays), "'meta'")


@pytest.mark.parametrize("key", ["format", "meta", "place_names"])
def test_text_holding_a_code_point_beyond_unicode_is_refused(saved, tmp_path, key):
    """NumPy stores text as 4-byte code points and reads any value back; Python refuses one past
    U+10FFFF with a SystemError, which must not escape the loader."""
    beyond = np.frombuffer(np.array([0x110000], "<u4").tobytes(), dtype="<U1")
    arrays = file_arrays(saved) | {key: beyond if key == "place_names" else beyond.reshape(())}
    if key == "place_names":
        arrays["place_poses"] = np.zeros((1, 3))
    refused(write_npz(tmp_path / "beyond.npz", arrays), "beyond Unicode")


def test_big_endian_text_loads(saved, tmp_path):
    meta = {"note": "é, ü and 中"}
    text = np.array(json.dumps(meta, ensure_ascii=False))
    arrays = file_arrays(saved) | {"meta": text.astype(text.dtype.newbyteorder(">"))}
    assert SavedMap.load(write_npz(tmp_path / "big.npz", arrays)).meta == meta


def deep(depth: int, leaf: object) -> dict:
    """``leaf`` inside ``depth`` objects and arrays, alternating, the outermost an object."""
    value = leaf
    for level in range(depth):
        value = {"a": value} if level % 2 else [value]
    assert isinstance(value, dict), "an even depth ends on an object"
    return value


def test_meta_nested_to_the_cap_with_brackets_in_its_strings_loads(saved, tmp_path):
    # At the cap, a string whose quoted brackets would count as 6 more levels if strings were not
    # skipped, or if its escaped quotes ended it; and a sibling 31 deep, so that more than the cap
    # opens in all only fits if closing brackets count.
    meta = deep(MAX_META_DEPTH, 'say "[[[{{{" here') | {"b": deep(MAX_META_DEPTH - 2, 0)}
    arrays = file_arrays(saved) | {"meta": np.array(json.dumps(meta))}
    assert SavedMap.load(write_npz(tmp_path / "meta.npz", arrays)).meta == meta


def cut(raw: bytes, where: str) -> bytes:
    return {
        "empty": b"",
        "mid-header": raw[:30],
        "half": raw[: len(raw) // 2],
        "short by 10 bytes": raw[:-10],
    }[where]


@pytest.mark.parametrize("where", ["empty", "mid-header", "half", "short by 10 bytes"])
def test_a_truncated_file_is_refused(saved, tmp_path, where):
    saved.save(tmp_path / "room.npz")
    path = tmp_path / "cut.npz"
    path.write_bytes(cut((tmp_path / "room.npz").read_bytes(), where))
    refused(path, "not a saved map|damaged")


def test_a_damaged_file_is_refused(saved, tmp_path):
    saved.save(tmp_path / "room.npz")
    raw = bytearray((tmp_path / "room.npz").read_bytes())
    raw[len(raw) // 3] ^= 0xFF  # inside the compressed log-odds: its CRC no longer matches
    path = tmp_path / "flipped.npz"
    path.write_bytes(bytes(raw))
    refused(path, "is damaged or truncated")


def patch_central_directory(path: Path, edit) -> None:
    """Apply ``edit(data, start)`` to the archive's first central-directory record."""
    data = bytearray(path.read_bytes())
    edit(data, data.find(b"PK\x01\x02"))
    path.write_bytes(bytes(data))


def needs_version_10_9(data, start):
    struct.pack_into("<H", data, start + 6, 109)  # the version needed to extract


def a_name_that_is_not_utf8(data, start):
    flags = struct.unpack_from("<H", data, start + 8)[0]
    struct.pack_into("<H", data, start + 8, flags | 0x800)  # the name is flagged UTF-8 ...
    data[start + 46] = 0xFF  # ... but is not


@pytest.mark.parametrize(
    "edit",
    [needs_version_10_9, a_name_that_is_not_utf8],
    ids=["a zip version this reader lacks", "a name flagged UTF-8 that is not"],
)
def test_a_damaged_central_directory_is_refused(saved, tmp_path, edit):
    path = tmp_path / "room.npz"
    saved.save(path)
    patch_central_directory(path, edit)
    refused(path, "is damaged")


def test_a_text_file_an_npy_file_and_a_folder_are_refused(tmp_path):
    text = tmp_path / "notes.npz"
    text.write_text("not a map", "utf-8")
    array = tmp_path / "array.npz"
    with array.open("wb") as file:
        np.save(file, np.zeros(3))
    for path in (text, array, tmp_path):
        refused(path, "not a saved map")


def test_a_missing_file_is_refused_naming_it(tmp_path):
    refused(tmp_path / "missing.npz", "does not exist")


def lie_about_size(path: Path, member: str, size: int) -> None:
    """Rewrite ``member``'s uncompressed size in the archive's central directory as ``size``."""
    data = bytearray(path.read_bytes())
    start = 0
    while (start := data.find(b"PK\x01\x02", start)) >= 0:
        name_length = struct.unpack_from("<H", data, start + 28)[0]
        if data[start + 46 : start + 46 + name_length].decode() == member:
            struct.pack_into("<I", data, start + 24, size)
            path.write_bytes(bytes(data))
            return
        start += 4
    raise AssertionError(f"no member {member}")


@pytest.mark.parametrize("method", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA], ids=["bzip2", "lzma"])
def test_a_member_compressed_another_way_is_refused_before_any_member_is_opened(
    saved, tmp_path, monkeypatch, method
):
    """zipfile bounds each read's inflation only for deflate: bzip2 and lzma inflate a whole
    block first, so a small file whose directory lies about a member's size inflates far past
    its cap before the lie shows."""
    members = file_members(saved)
    honest = len(members["format.npy"])
    members["format.npy"] += bytes(16 * 2**20)  # 16 MiB of zeros, a few kilobytes compressed
    path = tmp_path / "bomb.npz"
    with zipfile.ZipFile(path, "w", method) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    lie_about_size(path, "format.npy", honest)
    opened = []
    real_open = zipfile.ZipFile.open
    monkeypatch.setattr(
        zipfile.ZipFile,
        "open",
        lambda self, name, *a, **k: opened.append(name) or real_open(self, name, *a, **k),
    )
    tracemalloc.start()
    try:
        refused(path, "compressed with")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert opened == [], "no member may be opened"
    assert peak < 4 * 2**20, f"loading peaked at {peak / 2**20:.1f} MiB"


def test_stored_members_load_as_well_as_deflated_ones(saved, tmp_path):
    path = tmp_path / "stored.npz"
    with path.open("wb") as file:
        np.savez(file, **file_arrays(saved))  # np.savez stores, uncompressed
    with zipfile.ZipFile(path) as archive:
        assert {info.compress_type for info in archive.infolist()} == {zipfile.ZIP_STORED}
    assert_same_map(SavedMap.load(path), saved)


@pytest.mark.parametrize(
    "shape",
    [(0, 2**100), (2**100, 0), (0, 2**62), (-20, -20), (-1, 400)],
    ids=["0 by 2^100", "2^100 by 0", "0 by 2^62", "negative", "one unknown"],
)
def test_a_header_with_a_dimension_no_member_could_hold_is_refused(saved, tmp_path, shape):
    """A zero beside it makes the declared size 0, but reading such a shape overflows."""
    members = file_members(saved)
    members["log_odds.npy"] = header_only("<f8", shape) + bytes(3200)
    refused(write_members(tmp_path / "huge.npz", members), "'log_odds' declares a dimension of")


@pytest.mark.parametrize(
    ("key", "shape"),
    [("place_names", (10**7,)), ("meta", ())],
    ids=["ten million empty names", "an empty meta"],
)
def test_a_member_of_a_zero_width_type_is_refused(saved, tmp_path, key, shape):
    """Its header declares 0 bytes for any number of elements: ten million names would pass
    every size check, then take seconds to iterate."""
    members = file_members(saved)
    members[f"{key}.npy"] = header_only("<U0", shape)
    refused(write_members(tmp_path / "empty.npz", members), rf"'{key}' .*zero-width")


def test_too_many_place_names_are_refused_before_they_are_read(saved, tmp_path):
    count = MAX_PLACES + 1
    arrays = file_arrays(saved) | {
        "place_names": np.array([f"p{k}" for k in range(count)]),  # short names: under the cap
        "place_poses": np.tile([0.5, 0.5, 0.0], (count, 1)),
    }
    refused(write_npz(tmp_path / "many.npz", arrays), rf"'place_names' holds {count} names")


# --- Refusing content that breaks format version 1's rules ---------------------------------------


def with_places(arrays, names, poses):
    return arrays | {
        "place_names": np.array(names, dtype=f"<U{MAX_NAME_LENGTH + 8}"),
        "place_poses": np.array(poses, dtype=np.float64).reshape(-1, 3),
    }


def bad_cell(arrays, value, observed=True):
    log_odds, mask = arrays["log_odds"].copy(), arrays["observed"].copy()
    log_odds[0, 0], mask[0, 0] = value, observed
    return arrays | {"log_odds": log_odds, "observed": mask}


BAD_CONTENT = {
    "log-odds NaN": (lambda a: bad_cell(a, np.nan), "log_odds"),
    "log-odds above the clamp": (lambda a: bad_cell(a, LIDAR_LOG_ODDS.l_max + 0.1), "log_odds"),
    "log-odds below the clamp": (lambda a: bad_cell(a, LIDAR_LOG_ODDS.l_min - 0.1), "log_odds"),
    "evidence in an unobserved cell": (lambda a: bad_cell(a, 0.5, observed=False), "observed"),
    "log-odds as float32": (
        lambda a: a | {"log_odds": a["log_odds"].astype(np.float32)},
        "log_odds",
    ),
    "log-odds in 1 dimension": (lambda a: a | {"log_odds": a["log_odds"].ravel()}, "log_odds"),
    "observed of another shape": (lambda a: a | {"observed": a["observed"][1:]}, "observed"),
    "observed as integers": (lambda a: a | {"observed": a["observed"].astype(int)}, "observed"),
    "version as a float": (lambda a: a | {"version": np.array(1.0)}, "version"),
    "zero resolution": (lambda a: a | {"resolution": np.array(0.0)}, "resolution"),
    "negative resolution": (lambda a: a | {"resolution": np.array(-0.05)}, "resolution"),
    "infinite resolution": (lambda a: a | {"resolution": np.array(np.inf)}, "resolution"),
    "the smallest resolution": (lambda a: a | {"resolution": np.array(5e-324)}, "planning_box"),
    "a subnormal resolution": (lambda a: a | {"resolution": np.array(1e-310)}, "planning_box"),
    "a box a float's range wide": (
        lambda a: (
            a
            | {
                "origin": np.array([-1.7e308, -1.7e308]),
                "planning_box": np.array([0.0, 0.0, 1.7e308, 1.7e308]),
            }
        ),
        "planning_box",
    ),
    # "origin must be": the box's refusal names the origin too
    "origin NaN": (lambda a: a | {"origin": np.array([np.nan, 0.0])}, "origin must be"),
    "origin of 3 values": (lambda a: a | {"origin": np.zeros(3)}, "origin"),
    "a model with the wrong sign": (
        lambda a: a | {"log_odds_model": np.array([-1.0, -0.2, -2.0, 3.5])},
        "log_odds_model",
    ),
    "a box off the cell lines": (
        lambda a: a | {"planning_box": np.array([0.0, 0.0, 3.02, 2.0])},
        "planning_box",
    ),
    "a box outside the grid": (
        lambda a: a | {"planning_box": np.array([0.0, 0.0, 5.0, 2.0])},
        "planning_box",
    ),
    "names and poses of different lengths": (
        lambda a: with_places(a, ["dock"], [[0.5, 0.5, 0.0], [1.0, 1.0, 0.0]]),
        "place",
    ),
    "an empty name": (lambda a: with_places(a, [""], [[0.5, 0.5, 0.0]]), "place"),
    "a name with a leading space": (lambda a: with_places(a, [" dock"], [[0.5, 0.5, 0]]), "place"),
    "a name with =": (lambda a: with_places(a, ["a=b"], [[0.5, 0.5, 0.0]]), "place"),
    "a name with a comma": (lambda a: with_places(a, ["a,b"], [[0.5, 0.5, 0.0]]), "place"),
    "a name with a newline": (lambda a: with_places(a, ["a\nb"], [[0.5, 0.5, 0.0]]), "place"),
    "a name with a control character": (
        lambda a: with_places(a, ["bell\x07"], [[0.5, 0.5, 0.0]]),
        "place",
    ),
    "a name too long": (
        lambda a: with_places(a, ["x" * (MAX_NAME_LENGTH + 1)], [[0.5, 0.5, 0.0]]),
        "place",
    ),
    "a repeated name": (
        lambda a: with_places(a, ["dock", "dock"], [[0.5, 0.5, 0.0], [1.0, 1.0, 0.0]]),
        "place",
    ),
    "a heading of pi": (lambda a: with_places(a, ["dock"], [[0.5, 0.5, math.pi]]), "place"),
    "a pose NaN": (lambda a: with_places(a, ["dock"], [[np.nan, 0.5, 0.0]]), "place"),
    "a place right of the box": (lambda a: with_places(a, ["dock"], [[3.5, 0.5, 0.0]]), "place"),
    "a place above the box": (lambda a: with_places(a, ["dock"], [[0.5, 2.5, 0.0]]), "place"),
    "too many places": (
        lambda a: with_places(
            a,
            [f"p{k}" for k in range(MAX_PLACES + 1)],
            np.tile([0.5, 0.5, 0.0], (MAX_PLACES + 1, 1)),
        ),
        "place",
    ),
    "meta a list": (lambda a: a | {"meta": np.array("[1, 2]")}, "meta"),
    "meta not JSON": (lambda a: a | {"meta": np.array("{oops")}, "meta"),
    "meta with an integer of 5000 digits": (
        lambda a: a | {"meta": np.array('{"a": ' + "1" * 5000 + "}")},
        "meta",
    ),
}


@pytest.mark.parametrize("case", list(BAD_CONTENT), ids=list(BAD_CONTENT))
def test_content_that_breaks_a_rule_of_the_format_is_refused_naming_the_key(saved, tmp_path, case):
    change, key = BAD_CONTENT[case]
    path = write_npz(tmp_path / "bad.npz", change(file_arrays(saved)))
    refused(path, key)


def tiny_map(log_odds, observed, box=(0, 0, 1, 1)):
    return SavedMap(log_odds, observed, 1.0, (0, 0), LIDAR_LOG_ODDS, box)


SIDE = math.isqrt(MAX_CELLS) + 1
BAD_BUILDS = {
    "evidence in an unobserved cell": (
        lambda grid: tiny_map(np.ones((2, 2)), np.zeros((2, 2), bool)),
        "observed",
    ),
    "observed as integers": (
        lambda grid: tiny_map(np.ones((2, 2)), np.ones((2, 2), int)),
        "observed",
    ),
    "a name with =": (
        lambda grid: SavedMap.from_grid(grid, BOX, places={"a=b": (0.5, 0.5, 0.0)}),
        "place",
    ),
    "meta not serialisable": (
        lambda grid: SavedMap.from_grid(grid, BOX, meta={"when": object()}),
        "meta",
    ),
    "meta too deep": (
        lambda grid: SavedMap.from_grid(grid, BOX, meta=json.loads(nested(MAX_META_DEPTH + 1))),
        "meta",
    ),
    "meta too long": (
        lambda grid: SavedMap.from_grid(grid, BOX, meta={"notes": "x" * MAX_META_CHARS}),
        "meta",
    ),
    "too many places": (
        lambda grid: SavedMap.from_grid(
            grid, BOX, places={f"p{k}": (1, 1, 0) for k in range(MAX_PLACES + 1)}
        ),
        "place",
    ),
    "the smallest resolution": (
        lambda grid: SavedMap(
            np.zeros((2, 2)), np.zeros((2, 2), bool), 5e-324, (0, 0), LIDAR_LOG_ODDS, (0, 0, 1, 1)
        ),
        "planning_box",
    ),
    "too many cells": (
        lambda grid: tiny_map(np.zeros((SIDE, SIDE)), np.zeros((SIDE, SIDE), bool), BOX),
        "log_odds",
    ),
}


@pytest.mark.parametrize("case", list(BAD_BUILDS), ids=list(BAD_BUILDS))
def test_a_saved_map_refuses_bad_content_when_built_too(grid, case):
    build, field = BAD_BUILDS[case]
    with pytest.raises(ValueError, match=field):
        build(grid)


def test_a_place_on_the_boxs_edge_and_the_largest_name_are_accepted(grid):
    name = "x" * MAX_NAME_LENGTH
    saved = SavedMap.from_grid(grid, BOX, places={name: (3.0, 2.0, -math.pi), "é café": (0, 0, 0)})
    assert list(saved.places) == [name, "é café"]


# --- Saving --------------------------------------------------------------------------------------


def test_save_refuses_an_existing_file_unless_told_to_overwrite(saved, grid, tmp_path, monkeypatch):
    path = tmp_path / "room.npz"
    path.write_bytes(b"an older map")
    written = []
    real_savez = saved_map_module.np.savez_compressed
    monkeypatch.setattr(
        saved_map_module.np,
        "savez_compressed",
        lambda file, **arrays: written.append(file) or real_savez(file, **arrays),
    )
    with pytest.raises(FileExistsError, match="room.npz already exists"):
        saved.save(path)
    assert written == [], "refused before the map is written"
    assert path.read_bytes() == b"an older map"
    saved.save(path, overwrite=True)
    assert_same_map(SavedMap.load(path), saved)


@needs_symlinks
def test_save_refuses_a_link_where_the_file_would_go_even_a_dangling_one(saved, tmp_path):
    link = tmp_path / "room.npz"
    link.symlink_to(tmp_path / "elsewhere.npz")
    with pytest.raises(FileExistsError, match="room.npz"):
        saved.save(link)
    assert not (tmp_path / "elsewhere.npz").exists(), "nothing written through the link"


@pytest.mark.parametrize("name", ["room.npy", "room", "room.npz.txt"])
def test_save_needs_an_npz_name(saved, tmp_path, name):
    with pytest.raises(ValueError, match=r"\.npz"):
        saved.save(tmp_path / name)
    assert list(tmp_path.iterdir()) == []


def test_save_takes_an_npz_suffix_in_any_case(saved, tmp_path):
    saved.save(tmp_path / "ROOM.NPZ")
    assert_same_map(SavedMap.load(tmp_path / "ROOM.NPZ"), saved)


def test_save_refuses_a_stale_partial_file_and_leaves_it(saved, tmp_path):
    stale = tmp_path / "room.npz.partial"
    stale.write_bytes(b"left by a save that was cut off")
    with pytest.raises(FileExistsError, match="partial"):
        saved.save(tmp_path / "room.npz")
    assert not (tmp_path / "room.npz").exists()
    assert stale.read_bytes() == b"left by a save that was cut off"


@pytest.mark.parametrize("existing", [False, True])
def test_a_save_that_fails_leaves_the_target_as_it_was_and_no_partial(
    saved, tmp_path, monkeypatch, existing
):
    path = tmp_path / "room.npz"
    if existing:
        path.write_bytes(b"an older map")

    def fail(file, **arrays):
        file.write(b"half a map")
        raise OSError("the disk is full")

    monkeypatch.setattr(saved_map_module.np, "savez_compressed", fail)
    with pytest.raises(OSError, match="disk is full"):
        saved.save(path, overwrite=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == (["room.npz"] if existing else [])
    if existing:
        assert path.read_bytes() == b"an older map"


def test_a_partial_that_cannot_be_removed_after_a_failure_keeps_the_failure(
    saved, tmp_path, monkeypatch
):
    """A scanner holding the partial must not hide why the save failed."""
    path = tmp_path / "room.npz"

    def fail(file, **arrays):
        raise OSError("the disk is full")

    def held(self, missing_ok=False):
        raise PermissionError(13, "held by another program", str(self))

    monkeypatch.setattr(saved_map_module.np, "savez_compressed", fail)
    monkeypatch.setattr(saved_map_module.Path, "unlink", held)
    with (
        pytest.warns(RuntimeWarning, match=r"room\.npz\.partial could not be removed"),
        pytest.raises(OSError, match="disk is full"),
    ):
        saved.save(path)


def record_file_calls(monkeypatch, events):
    """Record each fsync, link, rename and replace the save makes, in order, and make them."""
    os_module = saved_map_module.os
    reals = {
        "fsync": os_module.fsync,
        "link": os_module.link,
        "rename": os_module.rename,
        "replace": os_module.replace,
    }
    for name, real in reals.items():

        def recorded(*args, _name=name, _real=real):
            events.append(_name)
            return _real(*args)

        monkeypatch.setattr(os_module, name, recorded)


# A new file takes its name without replacing one: a rename on Windows (which refuses an existing
# target), a hard link elsewhere. On POSIX the folder is synced after, so the name lasts.
NEW_NAME = "rename" if os.name == "nt" else "link"
FOLDER_SYNC = [] if os.name == "nt" else ["fsync"]


@pytest.mark.parametrize(
    ("overwrite", "move"),
    [(False, NEW_NAME), (True, "replace")],
    ids=["a new file", "overwriting: replaced"],
)
def test_a_save_is_synced_to_disk_before_it_takes_the_targets_name(
    saved, tmp_path, monkeypatch, overwrite, move
):
    events = []
    record_file_calls(monkeypatch, events)
    saved.save(tmp_path / "room.npz", overwrite=overwrite)
    assert events == ["fsync", move, *FOLDER_SYNC]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["room.npz"]
    assert_same_map(SavedMap.load(tmp_path / "room.npz"), saved)


def another_writer_first(path, real):
    """``real`` (a link or a rename), called just after another program made ``path``."""

    def call(*args):
        path.write_bytes(b"another program's file")  # after the save checked the name was free
        return real(*args)

    return call


def test_a_file_made_at_the_target_while_saving_is_not_overwritten(saved, tmp_path, monkeypatch):
    path = tmp_path / "room.npz"
    os_module = saved_map_module.os
    monkeypatch.setattr(os_module, "link", another_writer_first(path, os_module.link))
    monkeypatch.setattr(os_module, "rename", another_writer_first(path, os_module.rename))
    with pytest.raises(FileExistsError):
        saved.save(path)
    assert path.read_bytes() == b"another program's file"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["room.npz"], "no partial left"


def posix_os(**calls):
    """``os`` as the save sees it on POSIX, whatever this machine is, with ``calls`` replaced."""
    real = {
        "fsync": os.fsync,
        "link": os.link,
        "rename": os.rename,
        "replace": os.replace,
        "unlink": os.unlink,
        "open": os.open,
        "close": os.close,
        "O_RDONLY": os.O_RDONLY,
        "O_WRONLY": os.O_WRONLY,
        "O_CREAT": os.O_CREAT,
        "O_EXCL": os.O_EXCL,
    }
    return SimpleNamespace(name="posix", **(real | calls))


def failing(code):
    def call(*args):
        raise OSError(code, os.strerror(code))

    return call


# Where the folder cannot be opened to be synced (this machine on Windows), the save says so.
IGNORE_FOLDER_SYNC = pytest.mark.filterwarnings("ignore:.*could not be synced:RuntimeWarning")


@IGNORE_FOLDER_SYNC
def test_on_posix_a_new_file_is_linked_and_its_partial_removed(saved, tmp_path, monkeypatch):
    monkeypatch.setattr(saved_map_module, "os", posix_os())
    path = tmp_path / "room.npz"
    saved.save(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["room.npz"]
    assert_same_map(SavedMap.load(path), saved)


@IGNORE_FOLDER_SYNC
def test_on_posix_a_file_made_at_the_target_while_saving_is_not_overwritten(
    saved, tmp_path, monkeypatch
):
    path = tmp_path / "room.npz"
    monkeypatch.setattr(saved_map_module, "os", posix_os(link=another_writer_first(path, os.link)))
    with pytest.raises(FileExistsError):
        saved.save(path)
    assert path.read_bytes() == b"another program's file"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["room.npz"], "no partial left"


@IGNORE_FOLDER_SYNC
@pytest.mark.parametrize(
    "code",
    [errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS],
    ids=["EPERM", "ENOTSUP", "EOPNOTSUPP", "ENOSYS"],
)
def test_without_hard_links_a_new_file_reserves_its_name_then_replaces_it(
    saved, tmp_path, monkeypatch, code
):
    """FAT and some network file systems have no hard links: the name is taken with an exclusive
    create, which a file that appeared meanwhile refuses, and the map is renamed over it."""
    monkeypatch.setattr(saved_map_module, "os", posix_os(link=failing(code)))
    path = tmp_path / "room.npz"
    saved.save(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["room.npz"]
    assert_same_map(SavedMap.load(path), saved)


@IGNORE_FOLDER_SYNC
def test_without_hard_links_a_file_made_meanwhile_is_still_not_overwritten(
    saved, tmp_path, monkeypatch
):
    path = tmp_path / "room.npz"
    monkeypatch.setattr(
        saved_map_module, "os", posix_os(link=another_writer_first(path, failing(errno.EPERM)))
    )
    with pytest.raises(FileExistsError):
        saved.save(path)
    assert path.read_bytes() == b"another program's file"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["room.npz"], "no partial left"


def test_without_hard_links_a_rename_that_fails_leaves_neither_name_nor_partial(
    saved, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        saved_map_module, "os", posix_os(link=failing(errno.EPERM), replace=failing(errno.EIO))
    )
    with pytest.raises(OSError, match=os.strerror(errno.EIO)):
        saved.save(tmp_path / "room.npz")
    assert list(tmp_path.iterdir()) == [], "the reserved name is given back"


def test_a_link_that_fails_for_another_reason_fails_the_save(saved, tmp_path, monkeypatch):
    monkeypatch.setattr(saved_map_module, "os", posix_os(link=failing(errno.EIO)))
    with pytest.raises(OSError, match=os.strerror(errno.EIO)):
        saved.save(tmp_path / "room.npz")
    assert list(tmp_path.iterdir()) == [], "nothing written, no partial"


@IGNORE_FOLDER_SYNC
def test_a_partial_that_cannot_be_removed_after_the_link_is_a_warning(saved, tmp_path, monkeypatch):
    """The map has its name by then: raising would report a saved map as failed."""
    monkeypatch.setattr(saved_map_module, "os", posix_os(unlink=failing(errno.EACCES)))
    path = tmp_path / "room.npz"
    with pytest.warns(RuntimeWarning, match=r"room\.npz\.partial could not be removed"):
        saved.save(path)
    assert_same_map(SavedMap.load(path), saved)


def test_a_folder_that_cannot_be_synced_is_a_warning(saved, tmp_path, monkeypatch):
    monkeypatch.setattr(saved_map_module, "os", posix_os(open=failing(errno.EACCES)))
    path = tmp_path / "room.npz"
    with pytest.warns(RuntimeWarning, match="could not be synced"):
        saved.save(path, overwrite=True)
    assert_same_map(SavedMap.load(path), saved)


def test_the_format_constants_are_version_1s():
    assert (MAP_FORMAT, MAP_FORMAT_VERSION) == ("rl_navigation.saved_map", 1)
    assert (MAX_CELLS, MAX_PLACES, MAX_NAME_LENGTH, MAX_META_CHARS) == (2048**2, 1000, 64, 65536)

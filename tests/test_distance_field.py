"""The distance field of an occupancy grid: hand-worked distances, bilinear samples and their
gradients against finite differences, and the incremental update against the whole field."""

import math

import numpy as np
import pytest

from rl_navigation.mapping import fields
from rl_navigation.mapping.fields import PATCH_MAX_FLIPS, DistanceField, distance_field
from tests.helpers import assert_gradients_match

RESOLUTION = 0.1


def _one_cell(shape=(7, 7), cell=(3, 3)):
    occupied = np.zeros(shape, dtype=bool)
    occupied[cell] = True
    return occupied


def test_distances_from_one_occupied_cell_by_hand():
    field = distance_field(_one_cell(), RESOLUTION, 0.25)
    assert field[3, 3] == 0.0
    assert field[3, 4] == pytest.approx(0.1, abs=1e-15)
    assert field[4, 4] == pytest.approx(0.1 * math.sqrt(2.0), abs=1e-15)
    assert field[3, 5] == pytest.approx(0.2, abs=1e-15)
    assert field[1, 2] == pytest.approx(math.hypot(0.2, 0.1), abs=1e-15)
    assert field[5, 5] == 0.25, "0.28 m is beyond the clamp."
    assert field[3, 6] == 0.25, "0.3 m is beyond the clamp."
    assert field[0, 0] == 0.25


def test_an_empty_grid_is_the_clamp_everywhere():
    field = distance_field(np.zeros((4, 5), dtype=bool), RESOLUTION, 0.3)
    np.testing.assert_array_equal(field, np.full((4, 5), 0.3))


def test_a_clamp_that_is_no_multiple_of_the_resolution():
    field = distance_field(_one_cell(), RESOLUTION, 0.15)
    assert field[4, 4] == pytest.approx(0.1 * math.sqrt(2.0), abs=1e-15)
    assert field[3, 5] == 0.15
    assert field[3, 4] == pytest.approx(0.1, abs=1e-15)


def test_a_distance_equal_to_the_clamp_reads_the_clamp():
    field = distance_field(_one_cell(), RESOLUTION, 0.2)
    assert field[3, 5] == 0.2
    assert field[3, 4] == pytest.approx(0.1, abs=1e-15)


def test_the_nearest_of_several_cells_wins():
    occupied = _one_cell()
    occupied[3, 6] = True
    field = distance_field(occupied, RESOLUTION, 1.0)
    assert field[3, 5] == pytest.approx(0.1, abs=1e-15)
    assert field[3, 4] == pytest.approx(0.1, abs=1e-15)
    assert field[3, 1] == pytest.approx(0.2, abs=1e-15)


def test_distance_field_refuses_bad_arguments():
    with pytest.raises(ValueError, match="resolution"):
        distance_field(_one_cell(), 0.0, 0.2)
    with pytest.raises(ValueError, match="max_distance"):
        distance_field(_one_cell(), RESOLUTION, -0.1)
    with pytest.raises(ValueError, match="2-D"):
        distance_field(np.zeros(5, dtype=bool), RESOLUTION, 0.2)


def _field(occupied=None, max_distance=0.25, origin=(-0.3, 0.2)):
    occupied = _one_cell() if occupied is None else occupied
    return DistanceField.from_occupied(occupied, RESOLUTION, max_distance, origin)


def _centre(field, i, j):
    x0, y0 = field.origin
    return np.array([x0 + (j + 0.5) * RESOLUTION, y0 + (i + 0.5) * RESOLUTION])


def test_a_sample_at_a_cell_centre_is_that_cells_distance():
    field = _field()
    points = np.array([_centre(field, i, j) for i, j in ((3, 3), (3, 4), (4, 4), (2, 5), (1, 1))])
    sample = field.sample(points)
    np.testing.assert_allclose(
        sample.values, field.values[[3, 3, 4, 2, 1], [3, 4, 4, 5, 1]], atol=1e-12
    )
    assert sample.inside.all()


def test_a_sample_between_centres_is_bilinear():
    field = _field()
    between = 0.5 * (_centre(field, 3, 3) + _centre(field, 3, 4))
    sample = field.sample(between[None])
    assert sample.values[0] == pytest.approx(0.05, abs=1e-12)
    # On the line through the two centres the cell above is the one sampled: dD/dy blends the
    # rises to row 4 at both ends, (0.1 - 0) and (0.1 sqrt 2 - 0.1), half each, over 0.1 m.
    np.testing.assert_allclose(sample.gradients[0], [1.0, 0.5 * math.sqrt(2.0)], atol=1e-12)
    corner = 0.25 * sum(_centre(field, i, j) for i in (3, 4) for j in (3, 4))
    expected = 0.25 * (0.0 + 0.1 + 0.1 + 0.1 * math.sqrt(2.0))
    assert field.sample(corner[None]).values[0] == pytest.approx(expected, abs=1e-12)


def test_the_sampled_gradients_match_finite_differences():
    field = _field()
    rng = np.random.default_rng(5)
    # Away from the lines through cell centres, where the bilinear surface has creases.
    cells = rng.integers(1, 5, (12, 2))
    fractions = rng.uniform(0.1, 0.9, (12, 2))
    x0, y0 = field.origin
    points = np.column_stack(
        [
            x0 + (cells[:, 1] + 0.5 + fractions[:, 0]) * RESOLUTION,
            y0 + (cells[:, 0] + 0.5 + fractions[:, 1]) * RESOLUTION,
        ]
    )
    weights = rng.uniform(0.5, 2.0, 12)

    def loss():
        return float(weights @ field.sample(points).values)

    analytic = weights[:, None] * field.sample(points).gradients
    assert_gradients_match(loss, {"points": points}, {"points": analytic}, rtol=1e-6, atol=1e-9)


def test_a_point_without_four_cell_centres_around_it_is_outside():
    field = _field()
    x0, y0 = field.origin
    points = np.array(
        [[x0 + 0.01, y0 + 0.35], [x0 - 1.0, y0], [x0 + 0.69, y0 + 0.35], [x0 + 0.35, y0 + 0.35]]
    )
    sample = field.sample(points)
    np.testing.assert_array_equal(sample.inside, [False, False, False, True])
    np.testing.assert_array_equal(sample.values[:3], [0.25, 0.25, 0.25])
    np.testing.assert_array_equal(sample.gradients[:3], np.zeros((3, 2)))


def test_the_field_values_are_read_only():
    field = _field()
    with pytest.raises(ValueError):
        field.values[0, 0] = 1.0


def _brute_force(occupied, resolution, max_distance):
    """Every occupied cell against every cell: the definition, written out."""
    cells = np.argwhere(occupied)
    rows, cols = np.indices(occupied.shape)
    field = np.full(occupied.shape, max_distance)
    for i, j in cells:
        field = np.minimum(field, resolution * np.hypot(rows - i, cols - j))
    return np.minimum(field, max_distance)


@pytest.mark.parametrize("max_distance", [0.07, 0.15, 0.2207, 0.5])
def test_the_separable_field_is_the_brute_force_one(max_distance):
    rng = np.random.default_rng(int(max_distance * 1e4))
    occupied = rng.random((23, 31)) < 0.04
    np.testing.assert_allclose(
        distance_field(occupied, 0.05, max_distance),
        _brute_force(occupied, 0.05, max_distance),
        rtol=0,
        atol=1e-15,
    )


# The incremental field: DistanceField.updated recomputes only the cells within the reach of a
# changed cell, reading the mask a reach beyond them, and must give distance_field's bytes.
# (shape, resolution, max_distance): reach 3.4 cells on a non-square grid; exactly 4 cells; and 12
# cells, more than the grid's 7 x 10.
UPDATE_GRIDS = {
    "non-square, fractional reach": ((41, 57), 0.05, 0.17),
    "whole-number reach": ((36, 36), 0.25, 1.0),
    "reach beyond the grid": ((7, 10), 0.05, 0.6),
}


def _flips(rng, shape, border):
    """One scan's changed cells: up to six within three cells of a random centre, or anywhere on
    the grid's border rows and columns (corners included) when ``border``."""
    rows, cols = shape
    count = int(rng.integers(1, 7))
    if border:
        edge = np.concatenate(
            [
                np.column_stack([np.zeros(cols, int), np.arange(cols)]),
                np.column_stack([np.full(cols, rows - 1), np.arange(cols)]),
                np.column_stack([np.arange(rows), np.zeros(rows, int)]),
                np.column_stack([np.arange(rows), np.full(rows, cols - 1)]),
            ]
        )
        picked = edge[rng.integers(0, len(edge), count)]
        return picked[:, 0], picked[:, 1]
    centre = rng.integers(0, shape)
    cells = np.clip(centre + rng.integers(-3, 4, (count, 2)), 0, np.array(shape) - 1)
    return cells[:, 0], cells[:, 1]


@pytest.mark.parametrize("border", [False, True], ids=["clustered flips", "border flips"])
@pytest.mark.parametrize("grid", list(UPDATE_GRIDS.values()), ids=list(UPDATE_GRIDS))
def test_an_updated_field_is_the_field_of_the_new_mask_bit_for_bit(grid, border):
    """Several scans change the mask between two updates, so each update is asked for the change
    since the field's own mask, not since the last scan; cells flip both ways."""
    shape, resolution, max_distance = grid
    rng = np.random.default_rng(sum(shape) + int(border))
    mask = rng.random(shape) < 0.06
    field = DistanceField.from_occupied(mask, resolution, max_distance, (0.4, -1.2))
    for update in range(15):
        after = mask.copy()
        for _ in range(int(rng.integers(1, 4))):  # the scans mapped since the last update
            i, j = _flips(rng, shape, border)
            after[i, j] = ~after[i, j]
        earlier, earlier_bytes = field, field.values.tobytes()
        field = field.updated(mask, after)
        assert (
            field.values.tobytes() == distance_field(after, resolution, max_distance).tobytes()
        ), f"update {update}: the updated field should be the new mask's, bit for bit"
        assert not field.values.flags.writeable, "an updated field's values should be read-only"
        assert earlier.values.tobytes() == earlier_bytes, (
            f"update {update}: updating should leave the earlier field's values as they were"
        )
        assert (field.resolution, field.max_distance, field.origin) == (
            resolution,
            max_distance,
            (0.4, -1.2),
        )
        mask = after


@pytest.mark.parametrize("grid", list(UPDATE_GRIDS.values()), ids=list(UPDATE_GRIDS))
def test_the_patch_itself_is_bit_for_bit_with_tiles_overhanging_or_larger_than_the_grid(
    grid, monkeypatch
):
    """With both limits lifted, every update is patched, even where the fallback would rebuild:
    tiles that overhang the grid's edge, and tiles larger than the whole grid."""
    monkeypatch.setattr(fields, "PATCH_MAX_FLIPS", 10**9)
    monkeypatch.setattr(fields, "PATCH_MAX_SHARE", 10.0)
    shape, resolution, max_distance = grid
    rng = np.random.default_rng(7 * sum(shape))
    mask = rng.random(shape) < 0.06
    field = DistanceField.from_occupied(mask, resolution, max_distance)
    for update in range(15):
        after = mask.copy()
        i, j = _flips(rng, shape, border=bool(update % 2))
        after[i, j] = ~after[i, j]
        with monkeypatch.context() as patched:
            patched.setattr(fields, "distance_field", _no_rebuild)
            field = field.updated(mask, after)
        assert (
            field.values.tobytes() == distance_field(after, resolution, max_distance).tobytes()
        ), f"update {update}: the patched field should be the new mask's, bit for bit"
        mask = after


def _no_rebuild(*args, **kwargs):
    raise AssertionError("the field should be patched, not rebuilt")


def test_an_update_without_a_change_is_the_same_field():
    mask = np.random.default_rng(5).random((12, 17)) < 0.1
    field = DistanceField.from_occupied(mask, RESOLUTION, 0.25)
    same = field.updated(mask, mask.copy())
    assert same is field, "an update without a change should return the same field"


def test_clearing_the_last_occupied_cell_leaves_the_clamp_everywhere_and_back():
    one = _one_cell((9, 13), (0, 12))
    none = np.zeros_like(one)
    field = DistanceField.from_occupied(one, RESOLUTION, 0.25).updated(one, none)
    np.testing.assert_array_equal(field.values, np.full(one.shape, 0.25))
    again = field.updated(none, one)
    assert again.values.tobytes() == distance_field(one, RESOLUTION, 0.25).tobytes()


def test_an_update_refuses_masks_of_another_shape():
    field = _field()
    with pytest.raises(ValueError, match="shape"):
        field.updated(_one_cell(), _one_cell((7, 8)))
    with pytest.raises(ValueError, match="shape"):
        field.updated(_one_cell((8, 7)), _one_cell())


@pytest.fixture
def whole_fields(monkeypatch):
    """The shapes of the masks whose whole field :func:`distance_field` computes from now on."""
    shapes = []
    whole = fields.distance_field

    def counting(occupied, resolution, max_distance):
        shapes.append(np.shape(occupied))
        return whole(occupied, resolution, max_distance)

    monkeypatch.setattr(fields, "distance_field", counting)
    return shapes


def _block(shape, count, corner=(40, 40)):
    """``count`` occupied cells filling a square block row by row from ``corner``."""
    side = math.isqrt(count - 1) + 1
    mask = np.zeros(shape, dtype=bool)
    mask[corner[0] : corner[0] + side, corner[1] : corner[1] + side].flat[:count] = True
    return mask


@pytest.mark.parametrize(
    ("count", "whole"), [(PATCH_MAX_FLIPS, False), (PATCH_MAX_FLIPS + 1, True), (1, False)]
)
def test_more_changed_cells_than_the_limit_rebuild_the_whole_field(whole_fields, count, whole):
    """Up to :data:`PATCH_MAX_FLIPS` changed cells, the field is patched around them; above it, it
    is rebuilt whole. The block is compact, so the patch would cover little of the grid."""
    shape = (120, 130)
    before = np.zeros(shape, dtype=bool)
    before[5, 7] = before[100, 3] = True
    field = DistanceField.from_occupied(before, RESOLUTION, 0.2)
    after = before | _block(shape, count)
    whole_fields.clear()
    updated = field.updated(before, after)
    assert whole_fields == ([shape] if whole else []), (
        f"{count} changed cells should {'rebuild the whole field' if whole else 'be patched'}"
    )
    assert updated.values.tobytes() == distance_field(after, RESOLUTION, 0.2).tobytes()


def test_changes_spread_over_most_of_the_grid_rebuild_the_whole_field(whole_fields):
    """Fewer changed cells than the limit, but within the reach of nearly every cell: patching
    would recompute most of the grid, so it is rebuilt whole."""
    shape = (60, 50)
    before = np.zeros(shape, dtype=bool)
    field = DistanceField.from_occupied(before, RESOLUTION, 0.2)
    after = before.copy()
    after[::4, ::4] = True  # 195 cells, each within 2 cells of every cell near it
    assert after.sum() <= PATCH_MAX_FLIPS
    whole_fields.clear()
    updated = field.updated(before, after)
    assert whole_fields == [shape], "changes near every cell should rebuild the whole field"
    assert updated.values.tobytes() == distance_field(after, RESOLUTION, 0.2).tobytes()

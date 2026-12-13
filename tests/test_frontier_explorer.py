"""rl_navigation.planning.explorer: which frontier the robot drives to, when it decides again,
hysteresis between clusters, the blacklist, the stop rule, the timeout and the lost stop.

The maps are hand-built 5 cm scenes (``tests/test_frontiers.py``'s convention: -1 known free,
+1 occupied, 0 unknown), handed to the explorer as a new map whenever the scene changes. The
navigator is a fake whose status the test sets and which records the goals it is given.
"""

import math

import numpy as np
import pytest

from rl_navigation.planning.explorer import (
    COMPLETE,
    EXPLORING,
    LOST,
    STARTING,
    TIMEOUT,
    ExplorerParams,
    FrontierExplorer,
)
from rl_navigation.planning.follower import FollowerParams
from rl_navigation.planning.frontiers import find_frontiers
from rl_navigation.planning.navigator import FOLLOWING, NO_PATH
from tests.test_frontiers import RES, UNKNOWN, centre, room_behind_a_gap, scene, world

V_MAX, OMEGA_MAX, DT = 0.5, 2.0, 0.1
FOLLOWER = FollowerParams(v_max=V_MAX, omega_max=OMEGA_MAX, dt=DT)
PARAMS = ExplorerParams()
OCCUPIED = 1.0


class FakeNavigator:
    """A navigator whose status the test sets; it records every goal it is given."""

    def __init__(self, status=FOLLOWING):
        self.status = status
        self.goals = []
        self.squeezes = []

    def retarget(self, goal, *, squeeze=False):
        self.goals.append(None if goal is None else np.array(goal, dtype=float))
        self.squeezes.append(squeeze)


def two_ends(left=10, right=90, cols=100):
    """A seen room 3 m high with unknown space beyond column ``right`` and before ``left``."""
    log_odds = scene(60, cols)
    log_odds[:, :left] = UNKNOWN
    log_odds[:, right:] = UNKNOWN
    return log_odds


def one_end(right=90):
    log_odds = scene(60, 100)
    log_odds[:, right:] = UNKNOWN
    return log_odds


def explorer(**kwargs):
    return FrontierExplorer(ExplorerParams(**kwargs), FOLLOWER)


def cell_of(point):
    return int(point[1] // RES), int(point[0] // RES)


def run(agent, world_map, pose, navigator, steps):
    return [agent.step(world_map, pose, navigator) for _ in range(steps)]


# ---------------------------------------------------------------------------
# Test 10: the choice, the continuing cluster and hysteresis
# ---------------------------------------------------------------------------


def test_the_first_target_is_the_best_frontier_and_driven_to_at_once():
    log_odds = two_ends(left=10, right=80)  # more unknown on the right
    pose = centre(30, 40)
    best = find_frontiers(world(log_odds), pose, PARAMS.frontier)[0]
    agent, navigator = explorer(), FakeNavigator()
    assert agent.status == STARTING and agent.target is None
    assert agent.step(world(log_odds), pose, navigator) is True
    assert agent.status == EXPLORING
    np.testing.assert_array_equal(agent.target, best.point)
    assert len(navigator.goals) == 1, "retargeted on the step it was chosen"
    np.testing.assert_array_equal(navigator.goals[0], best.point)
    assert agent.switches == 0, "a first choice is not a switch"


def test_between_evaluations_it_decides_again_only_every_reselect_every_steps():
    agent, navigator = explorer(), FakeNavigator()
    world_map, pose = world(one_end()), centre(30, 40)
    run(agent, world_map, pose, navigator, 10)
    assert agent.evaluations == 1, "the target stands for reselect_every steps"
    agent.step(world_map, pose, navigator)
    assert agent.evaluations == 2
    assert len(navigator.goals) == 1, "the same target again: the navigator keeps its plan"


def test_a_frontier_pushed_back_within_match_radius_is_the_same_cluster():
    """The robot pushes a frontier back as it drives: the cluster found next has no cell in common
    with the last one, but its target lies within match_radius, v_max * reselect_every * dt =
    0.5 m. It is the same frontier, so the other end, better now by less than the hysteresis
    factor, is not taken."""
    agent, navigator = explorer(), FakeNavigator()
    pose = centre(30, 66)
    agent.step(world(two_ends(left=30, right=100, cols=130)), pose, navigator)
    first = agent.target
    assert first[0] > 3.0, "the right end, nearer"
    pushed = two_ends(left=30, right=105, cols=130)  # the right end seen 0.25 m farther
    left, right = sorted(
        find_frontiers(world(pushed), pose, PARAMS.frontier), key=lambda f: f.point[0]
    )
    assert 1.0 < left.score / right.score < 1.0 + PARAMS.hysteresis, "the scene's premise"
    agent.step(world(pushed), pose, navigator)
    assert agent.evaluations == 2, "the old target closed: decided again at once"
    np.testing.assert_array_equal(agent.target, right.point)
    assert agent.switches == 0 and len(navigator.goals) == 2
    np.testing.assert_array_equal(navigator.goals[-1], right.point)


def test_a_cluster_sharing_cells_with_the_last_one_is_the_same_cluster():
    """A frontier that grows: its target moves 2 m, but the cluster keeps the cells it had."""
    log_odds = scene(120, 130)
    log_odds[:20, 100:] = UNKNOWN
    agent, navigator = explorer(), FakeNavigator()
    pose = centre(60, 50)
    agent.step(world(log_odds), pose, navigator)
    first = agent.target
    log_odds[:, 100:] = UNKNOWN
    agent.step(world(log_odds), pose, navigator)
    assert math.hypot(*(agent.target - first)) > 4 * agent.match_radius
    assert agent.switches == 0 and len(navigator.goals) == 2


def _ratio(log_odds, pose):
    """The score of the right frontier over the left one's."""
    left, right = sorted(
        find_frontiers(world(log_odds), pose, PARAMS.frontier), key=lambda f: f.point[0]
    )
    return right.score / left.score


@pytest.mark.parametrize(
    "col, switches", [(52, 0), (56, 1)], ids=["better-by-less", "better-by-more"]
)
def test_another_cluster_is_taken_only_when_better_by_the_hysteresis_factor(col, switches):
    """Two equal ends: the robot first picks the left one (nearer). Moved right, the right end's
    score exceeds the left's by exp(0.5 * delta_d): by less than 1.25 at column 52, more at 56."""
    log_odds = two_ends()
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(log_odds), centre(30, 45), navigator)
    left = agent.target
    assert left[0] < 2.5
    ratio = _ratio(log_odds, centre(30, col))
    assert (ratio > 1.0 + PARAMS.hysteresis) is bool(switches), f"the scene's ratio is {ratio:.3f}"
    run(agent, world(log_odds), centre(30, col), navigator, 10)
    assert agent.evaluations == 2 and agent.switches == switches
    if switches:
        assert agent.target[0] > 2.5 and len(navigator.goals) == 2
    else:
        np.testing.assert_array_equal(agent.target, left)
        assert len(navigator.goals) == 1


# ---------------------------------------------------------------------------
# Test 11: two equal frontiers either side
# ---------------------------------------------------------------------------


def test_two_equal_frontiers_either_side_do_not_make_it_dither():
    """The robot sways about the middle, so that the best end flips at every evaluation (by a
    factor of at most exp(0.5 * 0.2) = 1.105). It keeps its first choice until that is closed,
    then takes the other end: its one switch."""
    log_odds = two_ends(left=10, right=91, cols=101)
    agent, navigator = explorer(), FakeNavigator()
    for k in range(60):
        pose = centre(30, 50 + (2 if k // 10 % 2 else -2))
        agent.step(world(log_odds), pose, navigator)
    assert agent.evaluations == 6 and agent.switches == 0 and len(navigator.goals) == 1
    first = agent.target
    closed = log_odds.copy()
    if first[0] < 2.5:
        closed[:, :10] = -1.0
    else:
        closed[:, 91:] = -1.0
    agent.step(world(closed), centre(30, 50), navigator)
    assert abs(agent.target[0] - first[0]) > 3.5, "the other end, once the first is closed"
    assert agent.switches == 1, "the one switch, once the first end is closed"


# ---------------------------------------------------------------------------
# Tests 12 to 14: the blacklist
# ---------------------------------------------------------------------------


def _blacklisted(agent, point):
    return bool(agent.blacklist is not None and agent.blacklist[cell_of(point)])


@pytest.mark.parametrize("steps, blacklisted", [(31, False), (32, True)])
def test_no_path_for_a_whole_rescan_turn_blacklists_the_target(steps, blacklisted):
    """A rescan turn is ceil(2 pi / (omega_max dt)) = 32 steps at 2 rad/s and 0.1 s."""
    agent, navigator = explorer(), FakeNavigator()
    world_map, pose = world(two_ends()), centre(30, 45)
    agent.step(world_map, pose, navigator)
    first = agent.target
    navigator.status = NO_PATH
    run(agent, world_map, pose, navigator, steps)
    assert _blacklisted(agent, first) is blacklisted
    moved = math.hypot(*(agent.target - first))
    assert (moved > PARAMS.blacklist_radius) is blacklisted


def test_no_path_steps_need_not_be_in_a_row_with_the_target_but_must_be_in_a_row():
    agent, navigator = explorer(), FakeNavigator()
    world_map, pose = world(two_ends()), centre(30, 45)
    agent.step(world_map, pose, navigator)
    first = agent.target
    navigator.status = NO_PATH
    run(agent, world_map, pose, navigator, 31)
    navigator.status = FOLLOWING
    agent.step(world_map, pose, navigator)
    navigator.status = NO_PATH
    run(agent, world_map, pose, navigator, 31)
    assert not _blacklisted(agent, first), "a path found in between starts the count again"


def test_a_target_still_open_settle_steps_after_arrival_is_blacklisted():
    agent, navigator = explorer(), FakeNavigator()
    world_map = world(two_ends())
    agent.step(world_map, centre(30, 45), navigator)
    first = agent.target
    at_target = np.array([*first, 0.0])
    run(agent, world_map, at_target, navigator, 5)  # arrives, then 4 steps of settling
    assert not _blacklisted(agent, first)
    agent.step(world_map, at_target, navigator)
    assert _blacklisted(agent, first), "still open 5 steps after arriving: it never closes"
    cells = agent.blacklist
    distances = np.hypot(*(np.argwhere(cells) - cell_of(first)).T) * RES
    assert distances.max() <= PARAMS.blacklist_radius + RES, "only the cells near the target"
    assert math.hypot(*(agent.target - first)) > PARAMS.blacklist_radius


def test_a_target_closed_on_arrival_is_left_at_once_and_not_blacklisted():
    log_odds = two_ends()
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(log_odds), centre(30, 45), navigator)
    first = agent.target
    at_target = np.array([*first, 0.0])
    agent.step(world(log_odds), at_target, navigator)
    log_odds[:, :10] = -1.0  # the left end seen: the target is no frontier any more
    agent.step(world(log_odds), at_target, navigator)
    assert agent.evaluations == 2, "a closed target is decided again on the step it closes"
    assert agent.target[0] > 2.5 and not _blacklisted(agent, first)


def test_the_blacklist_keeps_every_target_it_was_given():
    agent, navigator = explorer(), FakeNavigator(status=NO_PATH)
    world_map, pose = world(two_ends()), centre(30, 45)
    agent.step(world_map, pose, navigator)
    first = agent.target
    run(agent, world_map, pose, navigator, agent.no_path_steps)
    second = agent.target
    assert _blacklisted(agent, first) and not _blacklisted(agent, second)
    assert agent.blacklisted == 1, "targets blacklisted, counted"
    run(agent, world_map, pose, navigator, agent.no_path_steps)
    assert _blacklisted(agent, first) and _blacklisted(agent, second)
    assert agent.blacklisted == 2


def test_the_no_path_count_starts_again_with_a_new_target():
    log_odds = two_ends()
    agent, navigator = explorer(), FakeNavigator(status=NO_PATH)
    pose = centre(30, 45)
    agent.step(world(log_odds), pose, navigator)
    run(agent, world(log_odds), pose, navigator, 20)
    log_odds[:, :10] = -1.0  # the first target closes: the other end is the target now
    run(agent, world(log_odds), pose, navigator, 12)
    second = agent.target
    assert second[0] > 2.5 and agent.blacklist is None, "12 steps of no_path for the new one"


def test_a_target_that_turns_out_occupied_is_decided_again_at_once():
    log_odds = two_ends()
    agent, navigator = explorer(), FakeNavigator()
    pose = centre(30, 45)
    agent.step(world(log_odds), pose, navigator)
    log_odds[cell_of(agent.target)] = OCCUPIED
    agent.step(world(log_odds), pose, navigator)
    assert agent.evaluations == 2


def test_a_target_whose_budget_runs_out_is_blacklisted():
    """The budget is 2 d / v_max + 10 s, d the target's distance when chosen."""
    log_odds = two_ends()
    pose = centre(30, 45)
    distance = find_frontiers(world(log_odds), pose, PARAMS.frontier)[0].distance
    budget = math.ceil((2.0 * distance / V_MAX + 10.0) / DT - 1e-9)
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(log_odds), pose, navigator)
    first = agent.target
    run(agent, world(log_odds), pose, navigator, budget - 1)
    assert not _blacklisted(agent, first)
    agent.step(world(log_odds), pose, navigator)
    assert _blacklisted(agent, first), f"{budget} steps after it was chosen"


# ---------------------------------------------------------------------------
# A target that vanishes on approach and reopens from afar (a ghost)
# ---------------------------------------------------------------------------
#
# Found on tuning layout 12120 and judged layouts 80486, 80017 and 80126: a target against a
# surface reads reachable from afar, where rays grazing the surface leave its cells free, and drops
# out of the search up close, where the surface cells read occupied and the target falls in the
# inflation band; its cell stays a frontier cell. Driving away it reopens and wins again.

GHOST_ROWS, GHOST_COLS = (20, 40), (78, 88)
NEAR_GHOST = centre(30, 68)  # from here the ghost scores 1.73 times the left end
BAND = centre(16, 82)  # above the block, 0.1 m from the hidden ring: in the band, not arrived


def ghost_scene(hidden, left=10, rows=GHOST_ROWS, cols=GHOST_COLS):
    """A room with a real frontier at its left end and an unknown block, an obstacle's unseen
    inside, ringed by known free cells: frontier cells. ``hidden``: the ring two cells out reads
    occupied, the surface seen up close, which encloses those frontier cells and leaves them
    known free beside the unknown."""
    log_odds = scene(60, 100)
    log_odds[:, :left] = UNKNOWN
    (r0, r1), (c0, c1) = rows, cols
    log_odds[r0:r1, c0:c1] = UNKNOWN
    if hidden:
        ring = log_odds[r0 - 2 : r1 + 2, c0 - 2 : c1 + 2]
        ring[[0, -1], :] = OCCUPIED
        ring[:, [0, -1]] = OCCUPIED
    return log_odds


def _on_ghost(point, rows=GHOST_ROWS, cols=GHOST_COLS):
    row, col = cell_of(point)
    return rows[0] - 1 <= row <= rows[1] and cols[0] - 1 <= col <= cols[1]


def _one_vanishing(agent, navigator, pose=NEAR_GHOST, **scene_kwargs):
    """The ghost in view until an evaluation chooses it, then hidden until the next one."""
    rows = scene_kwargs.get("rows", GHOST_ROWS)
    cols = scene_kwargs.get("cols", GHOST_COLS)
    for hidden in (False, True):
        evaluations = agent.evaluations
        while agent.evaluations == evaluations:
            agent.step(world(ghost_scene(hidden, **scene_kwargs)), pose, navigator)
        if not hidden:
            assert _on_ghost(agent.target, rows=rows, cols=cols), "premise: the ghost is chosen"


def test_a_ghost_is_blacklisted_when_it_vanishes_vanish_limit_times():
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(ghost_scene(False)), NEAR_GHOST, navigator)
    assert _on_ghost(agent.target), "the scene's premise: the ghost is chosen first"
    run(agent, world(ghost_scene(True)), NEAR_GHOST, navigator, PARAMS.reselect_every)
    assert agent.target[0] < 1.0 and agent.blacklisted == 0, "one vanishing: the left end"
    run(agent, world(ghost_scene(False)), NEAR_GHOST, navigator, PARAMS.reselect_every)
    assert _on_ghost(agent.target), "it reopened and won again"
    run(agent, world(ghost_scene(True)), NEAR_GHOST, navigator, PARAMS.reselect_every)
    assert agent.blacklisted == 1, "the second vanishing bans the place"
    run(agent, world(ghost_scene(False)), NEAR_GHOST, navigator, 3 * PARAMS.reselect_every)
    assert agent.target[0] < 1.0, "the ghost does not come back"


def test_a_later_vanishing_at_a_banned_place_bans_again():
    """A remnant of the ghost, 0.3 m along beyond the banned cells (the block seen 6 cells
    farther west), vanishes once: within match_radius of the place, it is banned at once."""
    agent, navigator = explorer(), FakeNavigator()
    _one_vanishing(agent, navigator)
    _one_vanishing(agent, navigator)
    assert agent.blacklisted == 1
    _one_vanishing(agent, navigator, pose=centre(30, 64), cols=(72, 82))
    assert agent.blacklisted == 2


def test_the_ban_covers_a_ghost_cluster_longer_than_the_blacklist_disk():
    ghost = find_frontiers(world(ghost_scene(False)), NEAR_GHOST, PARAMS.frontier)[0]
    assert ghost.extent > 2 * PARAMS.blacklist_radius, "the scene's premise"
    agent, navigator = explorer(), FakeNavigator()
    _one_vanishing(agent, navigator)
    _one_vanishing(agent, navigator)
    assert agent.blacklisted == 1
    assert agent.blacklist[ghost.cells[:, 0], ghost.cells[:, 1]].all(), "every cell of it"
    left = find_frontiers(
        world(ghost_scene(False)), NEAR_GHOST, PARAMS.frontier, excluded=agent.blacklist
    )
    assert [f.point[0] < 1.0 for f in left] == [True], "only the left end is left"


def test_a_target_closed_because_it_was_explored_is_never_counted():
    """The same place closes (seen) and opens again (unseen) twice: each loss is a target that
    is no frontier cell any more, not a ghost."""
    agent, navigator = explorer(), FakeNavigator()
    pose = centre(30, 45)
    for _ in range(3):
        agent.step(world(one_end(right=80)), pose, navigator)
        assert agent.target is not None
        agent.step(world(scene(60, 100)), pose, navigator)  # the right end seen
        assert agent.target is None
    assert agent.blacklisted == 0 and agent.status == EXPLORING


def test_an_outscored_target_is_never_counted():
    agent, navigator = explorer(), FakeNavigator()
    pose = centre(30, 50)
    for _ in range(4):  # each end in turn far better than the other, both still found
        run(agent, world(two_ends(left=20, right=90)), pose, navigator, PARAMS.reselect_every)
        run(agent, world(two_ends(left=10, right=80)), pose, navigator, PARAMS.reselect_every)
    assert agent.switches >= 6, "the scene's premise: it switches every time"
    assert agent.blacklisted == 0


def test_a_target_the_existing_blacklist_expired_is_not_counted_again():
    """Blacklisted after a rescan turn of "no_path": its loss is that ban's, not a vanishing, even
    with vanish_limit 1 and its cell still a frontier cell."""
    log_odds = scene(60, 100)
    log_odds[26:34, 95:] = UNKNOWN  # a short frontier, which one blacklisting covers
    agent, navigator = explorer(vanish_limit=1), FakeNavigator()
    agent.step(world(log_odds), centre(30, 60), navigator)
    navigator.status = NO_PATH
    run(agent, world(log_odds), centre(30, 60), navigator, agent.no_path_steps)
    assert agent.blacklisted == 1


def test_an_arrived_ghost_is_counted():
    """Arrived but not yet settled: the vanishing comes before the settle check would fire."""
    agent, navigator = explorer(), FakeNavigator()
    for _ in range(2):
        run(agent, world(ghost_scene(False)), NEAR_GHOST, navigator, PARAMS.reselect_every - 2)
        target = agent.target
        assert _on_ghost(target)
        at_target = np.array([target[0] - 0.15, target[1], 0.0])  # within arrival_radius
        run(agent, world(ghost_scene(False)), at_target, navigator, 1)
        run(agent, world(ghost_scene(True)), at_target, navigator, 1)
        run(agent, world(ghost_scene(True)), NEAR_GHOST, navigator, PARAMS.reselect_every)
    assert agent.blacklisted == 1


def test_places_farther_apart_than_match_radius_keep_their_own_counts():
    """Two ghosts 1.75 m apart vanish once each: no ban; vanish_limit 1 bans each at once."""
    for limit, bans in ((2, 0), (1, 2)):
        agent, navigator = explorer(vanish_limit=limit), FakeNavigator()
        for rows in ((5, 15), (40, 50)):
            _one_vanishing(agent, navigator, centre(sum(rows) // 2, 68), rows=rows, left=0)
        assert agent.blacklisted == bans and agent.status == EXPLORING


def test_each_place_keeps_its_count_while_another_vanishes_in_between():
    agent, navigator = explorer(), FakeNavigator()
    for rows, bans in (((5, 15), 0), ((40, 50), 0), ((5, 15), 1)):
        _one_vanishing(agent, navigator, centre(sum(rows) // 2, 68), rows=rows, left=0)
        assert agent.blacklisted == bans


def test_a_vanishing_with_the_robot_in_the_band_counts_when_other_frontiers_are_found():
    agent, navigator = explorer(), FakeNavigator()
    _one_vanishing(agent, navigator)
    _one_vanishing(agent, navigator, pose=BAND)  # in view from afar, hidden from the band
    assert agent.blacklisted == 1 and agent.target[0] < 1.0


def test_in_the_band_with_nothing_found_the_kept_target_is_not_counted():
    band = BAND
    agent, navigator = explorer(), FakeNavigator()
    only_ghost = {"left": 0}
    for _ in range(3):
        run(
            agent,
            world(ghost_scene(False, **only_ghost)),
            NEAR_GHOST,
            navigator,
            PARAMS.reselect_every,
        )
        assert _on_ghost(agent.target)
        run(agent, world(ghost_scene(True, **only_ghost)), band, navigator, PARAMS.reselect_every)
        assert agent.target is not None, "kept for the escape"
    assert agent.blacklisted == 0


def test_a_ghost_banned_when_nothing_else_is_found_lets_the_exploration_complete():
    agent, navigator = explorer(), FakeNavigator()
    only_ghost = {"left": 0}
    _one_vanishing(agent, navigator, **only_ghost)
    assert agent.status == EXPLORING and agent.blacklisted == 0
    _one_vanishing(agent, navigator, **only_ghost)
    assert agent.blacklisted == 1 and agent.target is None
    run(agent, world(ghost_scene(False, **only_ghost)), NEAR_GHOST, navigator, 2)
    assert agent.status == COMPLETE, "three empty evaluations: the ghost is not found again"


# ---------------------------------------------------------------------------
# Test 15: the stop rule
# ---------------------------------------------------------------------------


def test_three_empty_evaluations_in_a_row_complete_the_exploration_for_good():
    agent, navigator = explorer(), FakeNavigator()
    seen = world(scene(60, 100))
    pose = centre(30, 50)
    assert run(agent, seen, pose, navigator, 2) == [False, False]
    assert agent.status == EXPLORING
    assert agent.step(seen, pose, navigator) is False
    assert agent.status == COMPLETE and agent.evaluations == 3, "one evaluation a step when idle"
    assert run(agent, world(one_end()), pose, navigator, 20) == [False] * 20
    assert agent.status == COMPLETE and agent.evaluations == 3, "complete for good"


def test_a_frontier_after_two_empty_evaluations_starts_the_count_again():
    agent, navigator = explorer(), FakeNavigator()
    seen, pose = world(scene(60, 100)), centre(30, 50)
    run(agent, seen, pose, navigator, 2)
    assert agent.step(world(one_end()), pose, navigator) is True
    assert agent.status == EXPLORING and agent.target is not None
    log_odds = one_end()
    log_odds[:, 90:] = -1.0
    run(agent, world(log_odds), pose, navigator, 2)
    assert agent.status == EXPLORING, "two empty evaluations since the frontier"
    assert navigator.goals[-1] is None, "with no frontier the navigator has no goal"
    agent.step(world(log_odds), pose, navigator)
    assert agent.status == COMPLETE


def _walled():
    log_odds = scene(60, 100)
    log_odds[:, 50] = OCCUPIED
    return log_odds


def test_a_robot_in_the_band_keeps_its_target_and_does_not_complete():
    """Its own cell is blocked in the configuration space: with a target to keep, the navigator's
    escape moves it out before "nothing reachable" counts towards the stop."""
    log_odds = _walled()
    log_odds[:, 90:] = UNKNOWN
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(log_odds), centre(30, 60), navigator)
    target = agent.target
    assert target is not None
    band = centre(30, 52)  # 0.1 m from the wall's cells: in the band
    run(agent, world(_walled()), band, navigator, 20)  # the frontier seen: nothing left
    assert agent.status == EXPLORING and agent.evaluations == 21
    np.testing.assert_array_equal(agent.target, target)
    assert len(navigator.goals) == 1, "the navigator keeps the goal that will take it out"
    run(agent, world(_walled()), centre(30, 60), navigator, 2)
    assert agent.status == EXPLORING, "evaluations in the band did not count towards the stop"
    agent.step(world(_walled()), centre(30, 60), navigator)
    assert agent.status == COMPLETE


def test_a_target_blacklisted_in_the_band_is_dropped_and_the_exploration_completes():
    """Found by the PR 2 tuning run (E-truepose 12159, E-slam 12116; corridor 1 in the probes): a
    target blacklisted while the robot sat in the band with "no_path" and nothing else reachable
    was kept for an escape that never came, and blacklisted again every rescan turn until the
    timeout. A blacklisted target is no target to escape towards."""
    log_odds = _walled()
    log_odds[26:34, 95:] = UNKNOWN  # a short frontier, which one blacklisting covers
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(log_odds), centre(30, 60), navigator)
    navigator.status = NO_PATH
    band = centre(30, 52)
    run(agent, world(log_odds), band, navigator, agent.no_path_steps)
    assert agent.blacklisted == 1 and agent.target is None
    assert navigator.goals[-1] is None
    run(agent, world(log_odds), band, navigator, 3 * agent.no_path_steps)
    assert agent.status == COMPLETE and agent.blacklisted == 1


def _budget_ban(log_odds, pose):
    """An explorer whose first target on ``log_odds`` was blacklisted when its budget ran out,
    and the steps that took."""
    distance = find_frontiers(world(log_odds), pose, PARAMS.frontier)[0].distance
    budget = math.ceil((2.0 * distance / V_MAX + 10.0) / DT - 1e-9)
    agent, navigator = explorer(), FakeNavigator()
    run(agent, world(log_odds), pose, navigator, budget + 1)
    assert agent.blacklisted == 1
    return agent, navigator


def test_after_a_ban_the_next_target_in_the_same_cluster_gets_its_own_budget():
    """The long frontier goes on past the blacklisted stretch: the next target continues the
    cluster, yet its budget is its own, from its own distance, and so is its "no_path" count."""
    log_odds, pose = one_end(right=90), centre(30, 45)
    agent, navigator = _budget_ban(log_odds, pose)
    assert agent.switches == 0, "the same cluster"
    excluded = np.asarray(agent.blacklist)
    distance = find_frontiers(world(log_odds), pose, PARAMS.frontier, excluded=excluded)[0].distance
    budget = math.ceil((2.0 * distance / V_MAX + 10.0) / DT - 1e-9)
    run(agent, world(log_odds), pose, navigator, budget - 1)
    assert agent.blacklisted == 1, f"not within its own budget of {budget} steps"
    agent.step(world(log_odds), pose, navigator)
    assert agent.blacklisted == 2


def test_after_a_ban_and_a_new_target_a_robot_in_the_band_keeps_it():
    """The new target is not the blacklisted one: in the band with nothing found, it is kept
    for the escape and the evaluation does not count towards the stop."""
    log_odds = _walled()
    log_odds[:, 90:] = UNKNOWN
    agent, navigator = _budget_ban(log_odds, centre(30, 60))
    target = agent.target
    assert target is not None
    run(agent, world(_walled()), centre(30, 52), navigator, 10)
    assert agent.status == EXPLORING
    np.testing.assert_array_equal(agent.target, target)


def test_a_ban_starts_the_no_path_count_again_even_without_an_evaluation():
    """Blacklisted after a rescan turn without a path, then nowhere on the map for a few steps
    (no evaluation, so no new choice): the count starts from zero, not from 32."""
    agent, navigator = explorer(), FakeNavigator()
    world_map = world(one_end())
    agent.step(world_map, centre(30, 50), navigator)
    navigator.status = NO_PATH
    run(agent, world_map, [math.nan, 1.0, 0.0], navigator, agent.no_path_steps + 5)
    assert agent.blacklisted == 1


def test_a_robot_in_the_band_without_a_target_completes():
    """With no target there is nothing for the navigator to escape towards, and find_frontiers
    already searched from the escape bubble: nothing reachable is the answer."""
    agent, navigator = explorer(), FakeNavigator()
    run(agent, world(_walled()), centre(30, 52), navigator, 2)
    assert agent.status == EXPLORING
    agent.step(world(_walled()), centre(30, 52), navigator)
    assert agent.status == COMPLETE and agent.evaluations == 3


def test_no_path_carries_over_while_the_target_moves_within_its_cluster():
    """A target cell that moves by a cell at each evaluation (the frontier seen one column
    farther, then nearer) is the same cluster: the 32 steps of "no_path" still blacklist it."""
    agent, navigator = explorer(), FakeNavigator()
    pose = centre(30, 45)
    scenes = [world(one_end(right=90)), world(one_end(right=91))]
    agent.step(scenes[0], pose, navigator)
    navigator.status = NO_PATH
    for k in range(agent.no_path_steps):
        agent.step(scenes[(k + 1) % 2], pose, navigator)
    assert len(navigator.goals) > 10, "the target moved at almost every step"
    assert agent.switches == 0 and agent.blacklist is not None, "32 steps without a path"


def test_the_budget_carries_over_while_the_target_moves_within_its_cluster():
    log_odds = one_end(right=90)
    pose = centre(30, 45)
    distance = find_frontiers(world(log_odds), pose, PARAMS.frontier)[0].distance
    budget = math.ceil((2.0 * distance / V_MAX + 10.0) / DT - 1e-9)
    agent, navigator = explorer(), FakeNavigator()
    scenes = [world(one_end(right=90)), world(one_end(right=91))]
    agent.step(scenes[0], pose, navigator)
    for k in range(budget - 1):
        agent.step(scenes[(k + 1) % 2], pose, navigator)
    assert agent.blacklist is None
    agent.step(scenes[budget % 2], pose, navigator)
    assert agent.blacklist is not None, f"{budget} steps after the cluster was chosen"


def test_the_counters_and_the_blacklist_are_read_only():
    agent, navigator = explorer(), FakeNavigator(status=NO_PATH)
    world_map, pose = world(two_ends()), centre(30, 45)
    run(agent, world_map, pose, navigator, agent.no_path_steps + 1)
    assert not agent.blacklist.flags.writeable
    with pytest.raises(AttributeError):
        agent.match_radius = 0.0
    with pytest.raises(AttributeError):
        agent.no_path_steps = 0
    with pytest.raises(AttributeError):
        agent.evaluations = 0
    with pytest.raises(AttributeError):
        agent.switches = 0


@pytest.mark.parametrize("pose", [[math.nan, 1.0, 0.0], [-0.5, 1.0, 0.0]], ids=["nan", "outside"])
def test_a_pose_outside_the_window_is_never_counted_towards_the_stop(pose):
    agent, navigator = explorer(), FakeNavigator()
    seen = world(scene(60, 100))
    run(agent, seen, pose, navigator, 5)
    assert agent.status == EXPLORING and agent.evaluations == 0, "no search without a place"
    run(agent, seen, centre(30, 50), navigator, 2)
    assert agent.status == EXPLORING
    agent.step(seen, centre(30, 50), navigator)
    assert agent.status == COMPLETE


def test_a_pose_outside_the_window_keeps_the_current_target():
    agent, navigator = explorer(), FakeNavigator()
    world_map = world(one_end())
    agent.step(world_map, centre(30, 50), navigator)
    target = agent.target
    run(agent, world_map, [math.nan, 1.0, 0.0], navigator, 15)
    np.testing.assert_array_equal(agent.target, target)
    assert len(navigator.goals) == 1


# ---------------------------------------------------------------------------
# The last resort: what it tries before it completes
# ---------------------------------------------------------------------------
#
# Found on the judged layouts 81087 and 81151 (and 80409 on the true pose): the only exit is a gap
# the robot fits through, which its own map draws too narrow for the half-cell allowance.

HERE = centre(30, 10)  # the near side of ``room_behind_a_gap``'s wall


def _gap(gap_cells=6, unknown_cols=20):
    """``room_behind_a_gap`` with ``unknown_cols`` unknown columns of 60 cells, 0.15 m^2 each."""
    log_odds = room_behind_a_gap(gap_cells)
    log_odds[:, 41 : 80 - unknown_cols] = -1.0
    log_odds[:, 80 - unknown_cols :] = UNKNOWN
    return log_odds


def _resorted(log_odds, **kwargs):
    """An explorer after the ``stop_confirm`` evaluations that used to complete it."""
    agent, navigator = explorer(**kwargs), FakeNavigator()
    run(agent, world(log_odds), HERE, navigator, agent.params.stop_confirm - 1)
    assert agent.status == EXPLORING and agent.target is None and not agent.last_resort
    agent.step(world(log_odds), HERE, navigator)
    return agent, navigator


@pytest.mark.parametrize("gap_cells, found", [(4, False), (5, True), (6, True)])
def test_before_completing_it_tries_the_gaps_the_robot_itself_fits_through(gap_cells, found):
    agent, navigator = _resorted(_gap(gap_cells))
    assert agent.evaluations == 3, "within the evaluation that used to complete it"
    assert agent.status == (EXPLORING if found else COMPLETE)
    assert agent.last_resort, "begun, whatever it found"
    if found:
        assert cell_of(agent.target)[1] == 59 and navigator.squeezes == [True]


def test_with_nothing_to_squeeze_into_it_completes_on_the_same_step_as_before():
    agent, _ = _resorted(scene(60, 80))
    assert agent.status == COMPLETE and agent.steps == 3 and agent.evaluations == 3


def test_without_a_last_resort_area_it_completes_as_before():
    agent, navigator = _resorted(_gap(), last_resort_area=None)
    assert agent.status == COMPLETE and not agent.last_resort
    assert navigator.goals == [None]


def test_a_frontier_found_by_the_normal_search_is_never_squeezed_to_before_the_last_resort():
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(_gap(7)), HERE, navigator)
    assert navigator.squeezes == [False] and not agent.last_resort


@pytest.mark.parametrize("seen, found", [(0, True), (1, False)], ids=["1.5 m2", "a cell less"])
def test_it_starts_towards_a_tight_frontier_only_for_last_resort_area(seen, found):
    log_odds = _gap(unknown_cols=10)  # 600 cells of 25 cm^2: 1.5 m^2
    log_odds[0, 79 : 79 + seen] = -1.0
    agent, _ = _resorted(log_odds)
    assert agent.status == (EXPLORING if found else COMPLETE)


def test_a_tight_frontier_it_is_driving_to_is_kept_when_the_region_shrinks():
    """Seen on the way, the region falls below the area: it goes on rather than turn back."""
    agent, _ = _resorted(_gap(unknown_cols=12))
    first = agent.target
    small = _gap(unknown_cols=7)
    agent.step(world(small), HERE, navigator := FakeNavigator())
    assert agent.target is not None and agent.target[0] > first[0]
    assert navigator.squeezes == [True]
    assert _resorted(small)[0].status == COMPLETE, "the premise: too small to start towards"


def test_the_last_resort_ends_after_stop_confirm_empty_evaluations():
    agent, _ = _resorted(_gap())
    closed = world(scene(60, 80))
    run(agent, closed, HERE, FakeNavigator(), 2)
    assert agent.status == EXPLORING and agent.last_resort
    agent.step(closed, HERE, FakeNavigator())
    assert agent.status == COMPLETE


def test_between_the_walls_a_tight_target_that_is_gone_is_dropped():
    """In the gap the robot's cell is blocked at r + res/2 but free at r, where the last resort
    searched from: there is no band to escape from first, so the target must not be kept."""
    agent, navigator = _resorted(_gap())
    between, closed = centre(30, 40), world(_gap(unknown_cols=0))
    assert [bool(closed.grid(i).blocked[30, 40]) for i in (0.125, 0.1)] == [True, False]
    run(agent, closed, between, navigator, PARAMS.reselect_every)
    assert agent.target is None and navigator.goals[-1] is None
    run(agent, closed, between, navigator, PARAMS.stop_confirm - 1)
    assert agent.status == COMPLETE


def test_between_the_walls_a_normal_target_is_kept_in_the_last_resort_too():
    """Between thick walls the normal search reaches nothing from inside the band, and the tight
    one finds only the near side's 0.75 m2, too little to start towards: the robot must leave the
    band towards the target it has, not stop there (tuning layout 12057)."""
    agent, navigator = _resorted(_gap())
    near_side = _gap(unknown_cols=0)
    near_side[:, 35:41] = near_side[:, 40:41]
    near_side[:, :5] = UNKNOWN
    run(agent, world(near_side), HERE, navigator, PARAMS.reselect_every)
    target, between = agent.target, centre(30, 39)
    assert target[0] < 1.0
    assert not find_frontiers(world(near_side), between, PARAMS.frontier)
    run(agent, world(near_side), between, navigator, 2 * PARAMS.reselect_every)
    assert agent.status == EXPLORING
    np.testing.assert_array_equal(agent.target, target)


def test_only_a_tight_target_is_exempt_from_the_area_as_its_region_shrinks():
    """A normal target whose way closes to a gap is a new tight one: 0.75 m2 is too little."""
    agent, navigator = _resorted(_gap())
    run(agent, world(_gap(10, unknown_cols=5)), HERE, navigator, PARAMS.reselect_every)
    assert agent.target is not None
    run(agent, world(_gap(6, unknown_cols=5)), HERE, navigator, PARAMS.reselect_every)
    assert agent.target is None


def test_in_the_last_resort_the_normal_search_comes_first_and_its_targets_may_squeeze():
    """A frontier opens on the near side on the way: it is taken before the tight one, and the
    navigator may squeeze to it as well."""
    agent, navigator = _resorted(_gap())
    opened = _gap()
    opened[:, :5] = UNKNOWN
    run(agent, world(opened), HERE, navigator, PARAMS.reselect_every)
    assert agent.target[0] < 1.0 and navigator.squeezes == [True, True]


def test_a_tight_target_passed_over_for_a_normal_one_has_not_vanished():
    """A near-side frontier that flickers takes the target over twice; a ghost at that count, the
    tight one was only not searched for."""
    agent, navigator = _resorted(_gap())
    tight = agent.target
    opened = _gap()
    opened[:, :5] = UNKNOWN
    for _ in range(PARAMS.vanish_limit + 1):
        run(agent, world(opened), HERE, navigator, PARAMS.reselect_every)
        assert agent.target[0] < 1.0
        run(agent, world(_gap()), HERE, navigator, PARAMS.reselect_every)
        np.testing.assert_array_equal(agent.target, tight)
    assert agent.blacklisted == 0


def test_a_tight_target_the_tight_search_loses_has_vanished():
    """The gap closes to four cells twice, with another tight frontier to go to."""

    def two_gaps(first):
        log_odds = scene(120, 80)
        log_odds[:60], log_odds[60:] = _gap(first), _gap()
        log_odds[58:62, 41:] = OCCUPIED  # two rooms
        return log_odds

    agent, navigator = explorer(), FakeNavigator()
    pose = centre(30, 30)
    run(agent, world(two_gaps(6)), pose, navigator, 3)
    for closing in range(PARAMS.vanish_limit):
        assert agent.target[1] < 3.0 and agent.blacklisted == 0, f"before closing {closing}"
        run(agent, world(two_gaps(4)), pose, navigator, PARAMS.reselect_every)
        assert agent.target[1] > 3.0, "the other room"
        run(agent, world(two_gaps(6)), pose, navigator, PARAMS.reselect_every)
    assert agent.blacklisted == 1


def test_a_tight_target_without_a_path_is_banned_from_the_tight_search_too():
    agent, navigator = _resorted(_gap())
    tight = agent.target
    navigator.status = NO_PATH
    run(agent, world(_gap()), HERE, navigator, agent.no_path_steps)
    assert agent.blacklisted == 1
    assert math.hypot(*(agent.target - tight)) > PARAMS.blacklist_radius


def test_the_target_it_already_had_is_given_again_with_the_squeeze():
    """A 7-cell gap drawn a cell narrower on the way: the navigator has the goal already, and must
    be told that it may squeeze."""
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(_gap(7)), HERE, navigator)
    first = agent.target
    run(agent, world(_gap(6)), HERE, navigator, PARAMS.reselect_every + PARAMS.stop_confirm)
    np.testing.assert_array_equal(agent.target, first)
    assert navigator.squeezes == [False, False, True] and navigator.goals[1] is None


def _short_end():
    """One short frontier, which one ban covers; no gap."""
    log_odds = scene(60, 100)
    log_odds[26:34, 95:] = UNKNOWN
    return log_odds


def _settled(agent, navigator):
    """Arrive at the target and stay until the settle rule bans it."""
    at_target = np.array([*agent.target, 0.0])
    bans = agent.blacklisted
    run(agent, world(_short_end()), at_target, navigator, PARAMS.settle_steps + 1)
    assert agent.blacklisted == bans + 1 and agent.target is None


def test_a_target_banned_for_not_settling_is_forgiven_once():
    """81151: the target in the exit could not close from there, every beam through it finding no
    echo. The last resort goes back to it, once."""
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(_short_end()), centre(30, 60), navigator)
    first = agent.target
    _settled(agent, navigator)  # its last step was the first empty evaluation
    run(agent, world(_short_end()), centre(30, 60), navigator, 2)
    assert agent.status == EXPLORING and agent.last_resort
    np.testing.assert_array_equal(agent.target, first)
    _settled(agent, navigator)
    run(agent, world(_short_end()), centre(30, 60), navigator, 2)
    assert agent.status == COMPLETE and agent.blacklisted == 2, "not twice"


def test_a_target_banned_without_a_path_is_not_forgiven():
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(_short_end()), centre(30, 60), navigator)
    navigator.status = NO_PATH
    run(agent, world(_short_end()), centre(30, 60), navigator, agent.no_path_steps + 2)
    assert agent.blacklisted == 1 and agent.status == COMPLETE


def test_another_cause_on_the_settle_step_is_not_forgiven():
    """Arrived 5 steps before the 32nd without a path: both rules fire on one step."""
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(_short_end()), centre(30, 60), navigator)
    at_target = np.array([*agent.target, 0.0])
    navigator.status = NO_PATH
    before = agent.no_path_steps - PARAMS.settle_steps - 1
    run(agent, world(_short_end()), centre(30, 60), navigator, before)
    run(agent, world(_short_end()), at_target, navigator, PARAMS.settle_steps)
    assert agent.blacklisted == 0
    agent.step(world(_short_end()), at_target, navigator)
    assert agent.blacklisted == 1
    run(agent, world(_short_end()), centre(30, 60), navigator, 2)
    assert agent.status == COMPLETE


def test_a_ghost_is_not_forgiven():
    agent, navigator = explorer(), FakeNavigator()
    _one_vanishing(agent, navigator, left=0)
    _one_vanishing(agent, navigator, left=0)
    banned = agent.blacklist.copy()
    run(agent, world(ghost_scene(False, left=0)), NEAR_GHOST, navigator, 2)
    assert agent.last_resort and agent.status == COMPLETE
    np.testing.assert_array_equal(agent.blacklist, banned)


def test_a_ghost_the_normal_search_finds_is_still_counted_in_the_last_resort():
    agent, navigator = explorer(), FakeNavigator()
    agent.step(world(_short_end()), centre(30, 60), navigator)
    _settled(agent, navigator)
    run(agent, world(_short_end()), centre(30, 60), navigator, 2)
    assert agent.last_resort and agent.blacklisted == 1
    _one_vanishing(agent, navigator)
    _one_vanishing(agent, navigator)
    assert agent.blacklisted == 2


# ---------------------------------------------------------------------------
# Test 16: starting, timeout, lost
# ---------------------------------------------------------------------------


def test_before_the_first_mapped_scan_it_waits():
    agent, navigator = explorer(), FakeNavigator()
    assert agent.step(world(one_end()), centre(30, 50), navigator, ready=False) is False
    assert agent.status == STARTING and agent.evaluations == 0 and navigator.goals == []


def test_after_max_steps_it_times_out_for_good():
    agent, navigator = explorer(max_steps=5), FakeNavigator()
    world_map, pose = world(one_end()), centre(30, 50)
    agent.step(world_map, pose, navigator, ready=False)
    assert run(agent, world_map, pose, navigator, 4) == [True] * 4
    assert agent.step(world_map, pose, navigator) is False
    assert agent.status == TIMEOUT and navigator.goals[-1] is None and agent.steps == 6
    assert agent.step(world_map, pose, navigator) is False and agent.status == TIMEOUT


def test_halt_stops_it_for_good_as_lost():
    agent, navigator = explorer(), FakeNavigator()
    world_map, pose = world(one_end()), centre(30, 50)
    agent.step(world_map, pose, navigator)
    agent.halt(navigator)
    assert agent.status == LOST and navigator.goals[-1] is None
    assert agent.step(world_map, pose, navigator) is False and agent.status == LOST


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_the_derived_settings_follow_the_robot():
    agent = explorer()
    assert agent.match_radius == pytest.approx(V_MAX * PARAMS.reselect_every * DT)
    assert agent.no_path_steps == 32


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"reselect_every": 0}, "reselect_every"),
        ({"settle_steps": 0}, "settle_steps"),
        ({"stop_confirm": 0}, "stop_confirm"),
        ({"max_steps": 0}, "max_steps"),
        ({"arrival_radius": -0.1}, "arrival_radius"),
        ({"hysteresis": -0.1}, "hysteresis"),
        ({"blacklist_radius": math.nan}, "blacklist_radius"),
        ({"budget_slack": -1.0}, "budget_slack"),
        ({"vanish_limit": 0}, "vanish_limit"),
        ({"vanish_limit": True}, "vanish_limit"),
        ({"last_resort_area": -0.1}, "last_resort_area"),
        ({"last_resort_area": math.nan}, "last_resort_area"),
    ],
)
def test_explorer_params_refuse_values_out_of_range(kwargs, name):
    with pytest.raises(ValueError, match=name):
        ExplorerParams(**kwargs)

# Exploration: mapping an arena nobody described

[Planning](planning.md) needs a goal: a point on the map to drive to. A robot dropped into a room it has never seen has
no goal, and not even a map to plan on. *Exploration* is the missing step: the robot chooses its own goals, one after
another, so that the map it builds with [SLAM](slam.md) grows until the whole arena it can reach is on it, and then it
stops. The classical answer, Yamauchi's frontier-based exploration, is short to say: drive to the boundary
between what you have seen to be free and what you have not seen at all, look, and repeat.

This page builds that answer as this repository has it, the rules that make it behave on a real lidar's map, and how it
is measured. The explorer runs on the robot: `rl_navigation.planning.FrontierExplorer` imports NumPy,
`rl_navigation.sim` and `rl_navigation.planning` only, and `rl_navigation.autonomy.SlamExplorer` puts it on the SLAM
front end of [the last page](slam.md#scan-matching) and the navigator of [planning](planning.md) (CHANGELOG.md,
2026-12-08).

```mermaid
flowchart LR
    Scan["lidar scan, encoders"] --> Slam["SLAM: pose and occupancy grid"]
    Slam --> Frontiers["find_frontiers: clusters with a target and a score"]
    Frontiers --> Choose["FrontierExplorer: keep, switch or stop"]
    Choose -->|"retarget(goal)"| Nav["Navigator: plan and follow"]
    Nav --> Robot["command v, omega"]
    Robot -->|"next scan"| Scan
    Choose -->|"nothing reachable, three times"| Last["last resort, once: tighter gaps, forgiven targets"]
    Last -->|"something found"| Nav
    Last -->|"nothing"| Done["complete: zero commands"]
```

## What a frontier is

The map is a grid of log-odds, and each cell is in one of three states. *Known free* means observed with log-odds below
zero; *occupied* means above zero; *unknown* means never observed. A **frontier cell** is a known free cell with an
unknown cell beside it (an edge neighbour): the robot has seen that the floor is there, and has not seen what lies past
it. Driving to such a cell and looking is the only way to learn more, so the frontier cells are the places worth
visiting (`rl_navigation.planning.frontiers.frontier_mask`).

![A SLAM map mid-exploration with its frontier clusters coloured](../../images/exploration_frontiers.png)

The picture is layout 12000, one of the tuning layouts (TESTING.md `EXPL-1`), four seconds in: grey is unknown, white
known free, black occupied. Each coloured line is a cluster of frontier cells, numbered by score, and the star is the
target the explorer has chosen. The map is the explorer's own, built on SLAM's pose, and the figures are drawn by
`scripts/exploration_figures.py` from the real code.

A raw list of frontier cells would send the robot to many places that are not worth a trip. Four filters, in this order,
turn it into a short list of targets (`rl_navigation.planning.frontiers.find_frontiers`).

**1. View gaps.** The robot's lidar has 360 beams, but its range is only 4 m, and beyond 2.86 m neighbouring beams land
more than one 5 cm cell apart. Single cells between two beams stay unknown, and every one of them would make a frontier
cell with nothing behind it. So an unknown pocket smaller than the robot's footprint, fewer than 13 cells at 5 cm for a
0.1 m robot, is counted as seen: it makes no frontier and the robot may cross it
(`rl_navigation.planning.frontiers.view_gap_pockets`) (CHANGELOG.md, 2026-12-08).

**2. Clusters.** The frontier cells that touch, diagonals included, are one *cluster*: one doorway or one edge of the
explored patch is one place to go, not a hundred
(`rl_navigation.planning.frontiers.frontier_clusters`) (CHANGELOG.md, 2026-12-08).

**3. Too narrow.** A cluster shorter than the robot's diameter is an opening the robot cannot pass, so it is dropped
(`rl_navigation.planning.frontiers.cluster_extent`) (CHANGELOG.md, 2026-12-08). The dark grey cells in the picture are
frontier cells that did not survive the filters.

**4. Reachability.** A cluster counts only when the robot can drive to it through space it has already seen to be free.
The test is made on the navigator's own configuration-space grid at its smallest inflation, so the explorer never picks
a frontier the planner would then refuse. A mapped gap passes only when some cell centre in it lies farther than the
robot's radius plus half a cell from both sides: 7 free cells (0.35 m) at 5 cm for a 0.1 m robot, and 6 do not pass.
Unlike the planner, which treats unknown cells as free, a frontier counts only when the way to it has been seen. If the
robot's own cell sits in an obstacle's inflation band, the search starts from the navigator's escape bubble
(`rl_navigation.planning.grid.escape_bubble`), so it does not wrongly decide that nothing is left (CHANGELOG.md,
2026-12-08).

The last filter is why the explorer can finish: a room behind a gap too narrow to pass leaves a frontier no cluster can
reach, so the explorer stops with that room unexplored rather than driving at its door for ever.

## Which frontier first

Each reachable cluster gets a target, its reached cell nearest its centre, and a score from two numbers. The *gain* is
the unknown area within a radius of the target (1.0 m by default) (CHANGELOG.md, 2026-12-08): how much there is to
learn. The *distance* is the way there on the grid, in metres: what it costs. The score is González-Baños and
Latombe's utility:

```text
score = gain * exp(-lambda * distance)        lambda = 0.5 per metre
```

A large gain pulls the robot toward big unknown regions; the exponential makes a far one worth less, so the robot
usually finishes the near work before crossing the room. With `lambda` at zero the distance is ignored; a large one
always picks the nearest frontier. The legend of the picture above lists each cluster's gain, distance and score; the
numbers are the defaults of `rl_navigation.planning.frontiers.FrontierParams` at work (CHANGELOG.md, 2026-12-08). Note
that the star is on cluster 2, not on cluster 1, which scores higher: it does not score 1.25 times as much, so the
explorer keeps the choice it made before, as the next section explains.

## Deciding and re-deciding

Scoring a whole map is the explorer's expensive step, and a robot that re-scores every step would also dither. So
`rl_navigation.planning.FrontierExplorer` runs a search only when one is due, and it has rules for keeping a choice.
Its settings are `rl_navigation.planning.explorer.ExplorerParams`.

- **Reselect.** With a target, it checks cheaply each step and runs the search once a second (every 10 steps at 10 Hz),
  and at once when the target closes (stops being a frontier cell) or is reached within 0.2 m
  (CHANGELOG.md, 2026-12-08).
- **Hysteresis.** A cluster *continues* the current target when it shares a cell with the target's cluster or its target
  lies within 0.5 m of the old one, the farthest the robot and so a frontier it pushes back can move between searches
  (CHANGELOG.md, 2026-12-08).
  The best continuing cluster is kept unless another scores more than 1.25 times as much. Two frontiers of nearly equal
  score would otherwise swap the target at every search, and the robot would shuttle between them.
- **Blacklist.** Some targets never work. A target still open 5 steps after arrival (a frontier that never closes), one
  that runs past its budget of `2 d / v_max + 10 s`, and one the navigator finds no path to for a whole rescan turn
  are *blacklisted*: the cells within 0.3 m of it are excluded for the rest of the run (CHANGELOG.md, 2026-12-08).
  So is a *ghost*, a target against a surface (CHANGELOG.md, 2026-12-11). From afar, rays that graze the surface leave
  its cells free and the target looks reachable; up close they read occupied, the target falls inside the inflation
  band and drops out of the search, though its cell is still a frontier cell; driving away, it reopens and wins again.
  When a target vanishes that way twice at one place (within `match_radius`, 0.5 m here), the place is blacklisted
  with its whole cluster.
  A target that closes because it was explored is not a ghost, and is never counted.
- **Stop.** When no reachable frontier is found at 3 searches in a row, and the last resort below finds none either, the
  exploration is `"complete"` and the robot commands zero for good. A search that cannot place the robot, or that finds
  nothing while the robot is in an inflation band and holds a target, does not count. It also ends `"timeout"` after
  3000 steps (300 s) and `"lost"` when SLAM diverges (CHANGELOG.md, 2026-12-08).

### The last resort

The map is a little more crowded than the room. A wall that ends in the middle of a cell fills that cell, and the
navigator keeps half a cell more than the robot's radius on top. A real opening of 0.34 m can so be six free cells on
the map, one too few for a robot 0.2 m wide. When that opening is the only way out of the corner the robot starts in,
the explorer used to report `"complete"` with almost the whole arena unseen (CHANGELOG.md, 2026-12-13).

So the third empty search in a row now starts a *last resort*, once, which lasts for the rest of the run
(CHANGELOG.md, 2026-12-13):

- Targets blacklisted only because they stayed open after arrival are allowed again, once. Such a target may be the exit
  itself: a beam that finds no echo within 4 m clears no cells, so a gap onto a large room can stay unknown however long
  the robot looks through it (CHANGELOG.md, 2026-12-13).
- Where the normal search finds nothing, a second one uses the robot's radius alone, without the half cell: 5 free cells
  pass. A gap found that way is tried only when at least 1.5 m² of unknown space lies behind it, `last_resort_area`
  (CHANGELOG.md, 2026-12-13), so that the robot does not squeeze through gaps to look at a corner
  (`rl_navigation.planning.frontiers.opens_onto`). That leaves a known limit: a narrow dead-end strip beside an
  obstacle, open in truth but closed on the map because the 5 cm grid drew its walls up to a cell thick, opens onto
  less than that and is never seen. Lowering the area gained one layout in 100 on SLAM at a cost in time, or more
  layouts with a collision, so the fix belongs to the map (CHANGELOG.md, 2026-12-25). SLAM's map now has 2.5 cm
  cells, planned on in 5 cm blocks: on the tuning layouts `E-slam` reached coverage 0.99 on 191 of 200 against 176,
  and the cells seen but not free fell by about half; its least clearance fell from 0.164 to 0.123 m. The judged run
  on fresh layouts bore it out: 486 of 500 at 0.99 against develop's 454 ([What the judged runs
  showed](#what-the-judged-runs-showed); CHANGELOG.md, 2026-12-31).
- The navigator may follow it there: `Navigator.retarget(goal, squeeze=True)` adds one last rung to the
  [margin ladder](planning.md#the-navigator), and the wider rungs are still tried first. Once it plans on that rung, a
  wider one counts again only when the robot's own cell is free on it. Otherwise the navigator's way out of an inflated
  wall, which frees the cells around the robot, would free the jamb's too, and the path would cut its corner: 14 of 400
  stress runs hit a wall before this rule (CHANGELOG.md, 2026-12-13).

If there is nothing to squeeze into, the run ends on the same step as it would have without the last resort. The price
is clearance: on the whole drive to such a gap, the open floor before it included, the robot's edge may pass about a
centimetre from an obstacle. `E-oracle` therefore runs without
it, its map being exact, and so does the ROS 2 navigator unless `last_resort` is set in
`rl_ros.navigator_core.NavigatorCoreParams` (CHANGELOG.md, 2026-12-13).

The blacklist and the stop rule were each tuned against a failure. The first tuning run, before two fixes, had 76 and
85 blacklistings, one of the fixes being for a target blacklisted while the robot sat in an obstacle's inflation band:
it was kept and banned again at every rescan turn until the timeout. After them, `E-slam` had 7 blacklistings in 6
episodes (TESTING.md `EXPL-1`).

![The true arena with the path and region, beside the built map](../../images/exploration_map.png)

The finished run on the same layout: the left panel is the true arena, the blue line the region the explorer should see,
the orange line the path the robot really drove. The right panel is its map. Gaps in the outer walls are wall the lidar
never faced squarely; they are what *surface recall* below counts.

## How it is evaluated

`rl_navigation.exploration_comparison` plays the explorer on seeded layouts and scores what it did;
`compare_explorer.py` at the repository root is its command line, and TESTING.md `EXPL-1` is the procedure. Like the
planner's comparison it is a desk tool: the robot's code never imports it. Five rows
(`rl_navigation.exploration_comparison.ROWS`):

| Row | What it is | Why it is there |
| :--- | :--- | :--- |
| `E-slam` | `SlamExplorer` on scan-matching SLAM | The product |
| `E-truepose` | The same explorer, its grid mapped at the true pose | SLAM's cost, isolated: the reference for map quality |
| `E-oracle` | The same frontier code on the true map's knowledge | The reference for distance and time |
| `E-edge` | `E-slam` on hand-built arenas: a door, a corridor, a room behind a gap, lidar dropout | Edge cases; reported only |
| `E-big` | `E-slam` on arenas ten metres on a side | Scale; reported only |

None of the references is an optimal tour (that problem is NP-hard); they only bound what the explorer loses to SLAM and
to the map it builds (CHANGELOG.md, 2026-12-08).

**Coverage** is the first measure: the share of the *region* the robot could see that ends up known free. The region
(`rl_navigation.exploration_comparison.coverage_region`) is built from the true arena: the cells the robot's centre can
reach from the start, grown by the robot's reach, less the cells touching an obstacle. A room behind a gap the robot
cannot pass is not in it. So a run can complete at full coverage without ever entering such a room, and a run that
completes below 90 % coverage is counted a *premature stop*. **Occupied precision** is the share of the cells the map
calls occupied that really hold an obstacle; **surface recall** is the share of the obstacle surfaces next to the region
with an occupied cell within one cell of them: how much of the true wall is on the map
(`rl_navigation.exploration_comparison.map_scores`). What coverage misses is split in two, reported only: cells
**never seen**, a pocket no lidar ray reached, and cells **seen but not free**, in practice a wall the map draws thicker
than it is; the two shares add up to one minus coverage. The other columns are completion with its Wilson interval,
collisions, the least clearance (apart for the steps in a squeeze), the distance and time medians, target switches and
blacklistings, and each row paired with the references layout by layout (CHANGELOG.md, 2026-12-08).

![Coverage against time on one layout, on SLAM and on the true pose](../../images/exploration_coverage.png)

The two curves are one layout explored twice, on `E-slam` and `E-truepose`. They rise together at first, and the
paths part where a small difference in the map gives a different choice. The figure shows one
layout, so it says what the measures mean, not which row is better; the tuning below does that.

## What tuning showed

The explorer was tuned, and the first measurement taken, on layouts 12000 to 12199, from a frozen copy of the tree
(TESTING.md `EXPL-1`). These are **tuning numbers, not judged ones**: the layouts are the ones the settings were chosen
on.

- `E-slam` completed 200 of 200 layouts (Wilson interval 98.1 to 100 %), with no collision and none lost; the least
  clearance was 0.149 m. Coverage had a median of 0.993, a 5th percentile of 0.983 and a minimum of 0.912; occupied
  precision averaged 0.998. The median run drove 11.4 m in 28.5 s. `E-truepose` and `E-oracle` also completed 200 of
  200, and no row stopped prematurely (TESTING.md `EXPL-1`).
- Against the references, `E-slam`'s median distance and time were 1.010 and 1.009 times `E-truepose`'s, and 1.400 and
  1.407 times `E-oracle`'s: SLAM costs almost nothing in driving, and the explorer without the true map drives about
  40 % farther than the one with it (TESTING.md `EXPL-1`).
- `E-edge` completed 12 of 12 cases. The three gap cases end at once, the room behind the gap being outside the region:
  they test the stop rule only (TESTING.md `EXPL-1`).
- A claim written down before the run **failed**: that surface recall would average at least 0.95. It was 0.715, against
  0.976 on the true pose. SLAM's pose error is the likely cause (centimetre errors may blur the walls, which are two
  cells thick); that mechanism is plausible, not measured. Surface recall is reported, not gated (TESTING.md `EXPL-1`).
- `E-big` is reported only: in tuning it explored 199 of 200 ten-metre arenas (1 timeout), with no collision and a
  coverage median of 0.992 (TESTING.md `EXPL-1`).

Open problems are on the roadmap: lidar rays grazing a surface clear its cells (the root cause of the frontiers that
kept reopening, which the explorer now blacklists), and the last resort sometimes drives to a gap that hides nothing
but the inside of an obstacle (the "Frontier exploration follow-ups" item of [docs/roadmap.md](../../roadmap.md)). Map
walls drawn a cell thicker than the arena's close narrow passages the region counts as open, of which the last resort
opens only some; SLAM's 2.5 cm map opens more of them, at the cost of a slightly longer tour ("The map draws walls a
cell too thick" in the roadmap) (CHANGELOG.md, 2026-12-31).

## What the judged runs showed

The gates were registered from the tuning run before layouts 80000 to 80499 were read, and those layouts were then
played once (CHANGELOG.md, 2026-12-09). Eight of the ten gates pass: `E-slam`
explored 499 of 500 layouts with no collision and no premature stop, a coverage median of 0.9938 and an occupied
precision mean of 0.9980. Two **fail**: its median distance and time were 1.493 and 1.533 times `E-oracle`'s, against
bounds of 1.461 and 1.472.

What the records show, and what they do not. On the same layouts the explorer on the true pose drove 1.458 times as far
as `E-oracle` (just under the distance bound) and took 1.506 times as long (over the time bound), and `E-slam` drove
1.008 times as far as the true-pose run: SLAM costs almost nothing. Whether the rest comes from choosing frontiers on a
map still being built, or from `E-oracle` knowing the whole arena when it orders its targets, is not tested. The bound
was also tight: the tuning median's own 95 % interval, 1.31 to 1.49, held both the bound and almost the judged value,
and the bound was simulated around that median without its error. Three runs timed out with 69 to 76 target switches,
the signature of frontiers that keep reopening. A failed gate is kept as a failure, not moved after the fact; the lesson
goes into how the next ratio gate is set (TESTING.md `EXPL-2`).

After the fix for those reopening frontiers (CHANGELOG.md, 2026-12-11), the same gates were judged again on fresh
layouts 81000 to 81499 (CHANGELOG.md, 2026-12-12). All ten pass: every layout
explored, no collision and no timeout, distance and time 1.429 and 1.4706 times `E-oracle`'s. The time gate passed by
0.0014, and the true-pose run was above it at 1.486, so the explorer's longer tour is still there; the two runs played
different layouts, so the pass does not measure what the fix changed. Two layouts stopped early on both the SLAM and
the true-pose run, a cause that predates the fix.

That cause was a gap the map drew too narrow, and [the last resort](#the-last-resort) answers it. Played again on the
same 500 layouts, the explorer stops early on none, with no collision. Its time ratio rises from 1.4706 to 1.4781, over
the 1.472 bound: a few robots now drive to a gap that shows them nothing new. These layouts had been read before, so
this is a check, not a third judgement, and the miss is recorded as one (CHANGELOG.md, 2026-12-13).

The third judgement came with SLAM's [2.5 cm matching grid](slam.md), on fresh layouts 83000 to 83499
([the judged results](../../benchmarks/exploration_results.md)). Nine of the ten gates pass: every layout explored, no
collision and no premature stop, a coverage median of 0.9953, and a distance 1.452 times `E-oracle`'s. The time ratio
fails at 1.4847 against 1.472. SLAM is not what costs the time: the same explorer on the true pose is at 1.5178, and
`E-slam`'s median time against it is 1.000 times. Surface recall, reported only, averaged 0.803 (CHANGELOG.md,
2026-12-18).

The fourth came after SLAM's [match gate](slam.md) was loosened to 0.999999, on fresh layouts 85000 to 85499. The
verdict is the same, nine of ten: every layout explored with no collision and no premature stop, a coverage median of
0.9953, a distance 1.440 times `E-oracle`'s, and the time ratio over its bound at 1.4906, with the explorer on the true
pose at 1.5121. On the ten-metre arenas, reported only, every one of the 500 was explored and none lost, where three
were lost on layouts 83000 to 83499 (CHANGELOG.md, 2026-12-21).

The fifth judged SLAM's map itself at 2.5 cm, planned on in 5 cm blocks, on fresh layouts 86000 to 86499, with
develop's explorer played on the same layouts beside it. The map gained what it was meant to: 486 layouts reached
coverage 0.99 against develop's 454, and the cells seen but not free fell from 0.0049 to 0.0023 of the region on
average, with no collision and a least clearance of 0.131 m. Ten of twelve gates pass. The time ratio fails at 1.5643,
as was written down before the run, and so does the distance ratio, at 1.5025 against 1.461, which was not expected:
develop's explorer on the same layouts is at 1.4214. Layout by layout, the tour on the finer map is a little longer
(a median of 1.012 times develop's, longer on 279 of 500), as much where coverage rose as where it did not, so it is
not the price of the extra coverage; why it is longer is not tested (CHANGELOG.md, 2026-12-31).

Continue with [Export to the robot](export-to-robot.md), the last step of the track.

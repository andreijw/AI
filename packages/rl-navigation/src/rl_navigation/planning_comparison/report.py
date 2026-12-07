"""The comparison's Markdown report: every row, the registered gates of each planner family the
run played, each SLAM row paired with its reference on the true pose and map, and each policy
paired with each planner of its sensor on the same setting, the like-for-like pairings (a policy
against the online planner of its own action kind) marked primary. The SLAM rows' columns and
section appear only in a report that holds SLAM rows, so the others read as before."""

import math
from collections.abc import Sequence

from rl_navigation.planning_comparison.controllers import (
    PLANNER_ROWS,
    POLICY_SENSOR,
    planner_family,
)
from rl_navigation.planning_comparison.metrics import (
    G4_SCOPE,
    GATE_SETS,
    REPLAN_PERIOD,
    GateSet,
    GateVerdict,
    common_successes,
    gate_verdicts,
    mcnemar,
    speed_verdict,
    summarize,
)
from rl_navigation.planning_comparison.records import Row

#: The family a planner row of no known name is judged with.
_DEFAULT_FAMILY = "P"

#: The family of the rows that steer on SLAM's own estimate.
_SLAM_FAMILY = "S"


def _setting(row: Row) -> str:
    if row.setting is None:
        return "nominal | –"
    return f"{row.setting} | {row.value:g}"


def _number(value: float, digits: int) -> str:
    return "–" if math.isnan(value) else f"{value:.{digits}f}"


def _family(row: Row) -> str:
    return planner_family(row.name) or _DEFAULT_FAMILY


def _families(planners: Sequence[Row]) -> list[str]:
    """The families of ``planners`` in :data:`GATE_SETS` order, or the default one for none."""
    present = {_family(r) for r in planners}
    return [f for f in GATE_SETS if f in present] or [_DEFAULT_FAMILY]


def _slam_cells(row: Row) -> str:
    """A row's lost, divergence and pose-error cells (dashes for a row with no estimate)."""
    if _family(row) != _SLAM_FAMILY or row.kind != "planner":
        return " – | – | – | – | – | – |"
    s = summarize(row.episodes)
    return (
        f" {s.halted} | {s.divergences} | {_number(s.pose_rmse_mean, 3)} "
        f"| {_number(s.pose_rmse_p95, 3)} | {_number(s.pose_error_max, 3)} "
        f"| {_number(s.heading_rmse_mean, 3)} |"
    )


def _rows_table(rows: Sequence[Row]) -> list[str]:
    planners = [r for r in rows if r.kind == "planner"]
    families = _families(planners)
    with_time = any(GATE_SETS[f].time_to_goal for f in families)
    with_slam = _SLAM_FAMILY in families
    lines = [
        "| Row | Setting | Value | Episodes | Success (95% CI) | Collisions | Timeouts | SPL "
        "| Min Clearance (m) | Clearance p5 (m) | Reduced Margin | Step Max (ms) "
        f"| Sliding {REPLAN_PERIOD}-Step p99 (ms) |"
        + (" Time to Goal, median (s) |" if with_time else "")
        + (
            " Lost | Undetected Divergences | Pose RMSE, mean (m) | Pose RMSE p95 (m) "
            "| Pose Error Max (m) | Heading RMSE, mean (rad) |"
            if with_slam
            else ""
        ),
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: "
        "| :---: | :---: |"
        + (" :---: |" if with_time else "")
        + (" :---: |" * 6 if with_slam else ""),
    ]
    for row in rows:
        s = summarize(row.episodes)
        low, high = s.success_interval
        reduced = "–" if row.kind == "policy" else str(s.reduced_margin)
        lines.append(
            f"| {row.name} | {_setting(row)} | {s.episodes} | {s.success_rate * 100:.1f}% "
            f"({low * 100:.1f}–{high * 100:.1f}) | {s.collisions} | {s.timeouts} | {s.spl:.3f} "
            f"| {s.min_clearance:.3f} | {s.clearance_p5:.3f} | {reduced} | {s.step_ms_max:.1f} "
            f"| {s.sliding_ms_p99:.2f} |"
            + (f" {_number(s.time_to_goal_median, 1)} |" if with_time else "")
            + (_slam_cells(row) if with_slam else "")
        )
    return lines


def _robot_radius(rows: Sequence[Row]) -> float:
    radii = {row.robot_radius for row in rows}
    if len(radii) != 1:
        raise ValueError(f"a report needs one robot radius across its rows, got {sorted(radii)}")
    return radii.pop()


def _g4_rows(planners: Sequence[Row], family: str = _DEFAULT_FAMILY) -> list[Row | str]:
    """The planner rows of ``family`` its speed gate judges, by :data:`~.metrics.G4_SCOPE`: each
    of the family's gated nominal rows in :data:`PLANNER_ROWS` order, or its name where the run has
    none, then any nominal planner row of no known name (default family), then (``"every"``)
    the perturbed rows."""
    planners = [r for r in planners if _family(r) == family]
    nominal = {r.name: r for r in planners if r.setting is None}
    names = [name for name, row in PLANNER_ROWS.items() if row.family == family and row.gated]
    judged: list[Row | str] = [nominal.get(name, name) for name in names]
    judged += [r for r in nominal.values() if r.name not in PLANNER_ROWS]
    if G4_SCOPE == "every":
        judged += [r for r in planners if r.setting is not None]
    return judged


def _same_text(verdict: GateVerdict) -> str:
    if verdict.gate.same_as is None:
        return "–"
    return {True: "yes", False: "no", None: "not played"}[verdict.same]


def _family_gates(
    gate_set: GateSet,
    verdicts: dict[str, GateVerdict],
    planners: Sequence[Row],
    timed: Sequence[Row] | None,
    timing_source: str | None,
    radius: float,
) -> list[str]:
    """One family's gate list, its gates' table and its speed gate's table. The speed gate is
    judged on ``timed`` (the solo run's rows of this family) when given, else on ``planners``."""
    speed = gate_set.speed_gate
    same = any(g.same_as is not None for g in gate_set.gates)
    ratio = any(g.max_time_ratio is not None for g in gate_set.gates)
    pose = any(
        g.max_pose_rmse_mean is not None or g.max_pose_rmse_p95 is not None for g in gate_set.gates
    )
    diverged = any(g.max_divergences is not None for g in gate_set.gates)
    scope = "each planner's nominal row" if G4_SCOPE == "nominal" else "every planner row"

    def bound(gate) -> str:
        text = gate.bound_text()
        return text if gate.same_as is None else f"{text}, every episode as {gate.same_as}'s"

    if not gate_set.gates and gate_set.speed_bounds is None:
        lines = [f"{gate_set.registered}."]
    else:
        lines = [
            f"{gate_set.registered} on the nominal rows, with r = {radius:g} m:",
            "",
            *(f"- **{g.name}** ({g.row}): {bound(g)}" for g in gate_set.gates),
        ]
    if gate_set.speed_bounds is not None:
        sliding_p99, step_max = gate_set.speed_bounds
        lines.append(
            f"- **{speed}** ({scope}): the 99th percentile of the {REPLAN_PERIOD}-step sliding "
            f"mean ≤ {sliding_p99:g} ms and every step ≤ {step_max:g} ms"
        )
    if gate_set.gates:
        lines += [
            "",
            "| Gate | Row | Success | Collisions | Min Clearance (m) |"
            + (" Same Episodes |" if same else "")
            + (" Time Ratio |" if ratio else "")
            + (" Pose RMSE Mean / p95 (mm) |" if pose else "")
            + (" Undetected Divergences |" if diverged else "")
            + " Verdict |",
            "| :--- | :--- | :---: | :---: | :---: |"
            + (" :---: |" if same else "")
            + (" :---: |" if ratio else "")
            + (" :---: |" if pose else "")
            + (" :---: |" if diverged else "")
            + " :---: |",
        ]
    for gate in gate_set.gates:
        if gate.name not in verdicts:
            lines.append(
                f"| {gate.name} | {gate.row} | – | – | – |"
                + (" – |" if same else "")
                + (" – |" if ratio else "")
                + (" – |" if pose else "")
                + (" – |" if diverged else "")
                + " not played |"
            )
            continue
        v = verdicts[gate.name]
        s = v.summary
        lines.append(
            f"| {gate.name} | {gate.row} | {s.success_rate * 100:.1f}% "
            f"({s.successes}/{s.episodes}) | {s.collisions} ({s.collision_rate * 100:.1f}%) "
            f"| {s.min_clearance:.3f} |"
            + (f" {_same_text(v)} |" if same else "")
            + (f" {'–' if v.time_ratio is None else f'{v.time_ratio:.3f}'} |" if ratio else "")
            + (
                f" {_number(s.pose_rmse_mean * 1e3, 2)} / {_number(s.pose_rmse_p95 * 1e3, 2)} |"
                if pose
                else ""
            )
            + (f" {s.divergences} |" if diverged else "")
            + f" {'pass' if v.passed else 'FAIL'} |"
        )
    if timed is None:
        timed = planners
        source = (
            f"{speed} below is from this run's step times, measured beside whatever else the "
            "machine was running (the header's load averages): not the solo timing run "
            f"{speed} is judged from."
        )
    else:
        source = (
            f"{speed} is judged from the solo timing run, {timing_source}: the planner rows played "
            "alone on the machine. This run's step times are in the rows table, reported only."
        )
    lines += [
        "",
        source,
        "Perturbed rows' step times are reported, not gated.",
        "",
        f"| {speed} Row | Setting | Value | Sliding {REPLAN_PERIOD}-Step p99 (ms) | Step Max (ms) "
        "| Verdict |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for row in _g4_rows(timed, gate_set.family):
        if isinstance(row, str):
            lines.append(f"| {row} | nominal | – | – | – | not played |")
            continue
        summary = summarize(row.episodes)
        if gate_set.speed_bounds is None:
            text = "reported only"
        else:
            text = "pass" if speed_verdict(summary, gate_set.speed_bounds).passed else "FAIL"
        lines.append(
            f"| {row.name} | {_setting(row)} | {summary.sliding_ms_p99:.2f} "
            f"| {summary.step_ms_max:.1f} | {text} |"
        )
    return lines


def _gates(
    rows: Sequence[Row], timing_rows: Sequence[Row] | None, timing_source: str | None
) -> list[str]:
    """The gates of every family the run or the solo timing run played, each family under its
    own sub-heading when there are several. A family whose rows the run played only as another
    family's references (``same_as``, such as P-true-c for L1, a gate's ``reference``, or a
    family's ``references``, such as L-true-c for S-slam-c) is not judged: its gates were
    registered for other layouts, so a line names the rows instead of a block."""
    planners = [r for r in rows if r.kind == "planner"]
    timed_all = [r for r in timing_rows or () if r.kind == "planner"]
    verdicts = {
        v.gate.name: v for v in gate_verdicts({r.name: r for r in planners if r.setting is None})
    }
    radius = _robot_radius(rows)
    present = _families([*planners, *timed_all])
    references = {
        name
        for f in present
        for name in (
            *(g.same_as for g in GATE_SETS[f].gates),
            *(g.reference for g in GATE_SETS[f].gates),
            *GATE_SETS[f].references.values(),
        )
        if name
    }
    reference_only = [
        f
        for f in present
        if len(present) > 1
        and not any(_family(r) == f for r in timed_all)
        and all(r.name in references for r in planners if _family(r) == f)
    ]
    families = [f for f in present if f not in reference_only]
    lines = ["## Gates", ""]
    for family in reference_only:
        names = ", ".join(r.name for r in planners if _family(r) == family)
        lines += [
            f"{names} played as references only (the same episodes the gates below compare "
            f"against): the {GATE_SETS[family].label}' own gates are not judged on these layouts.",
            "",
        ]
    for i, family in enumerate(families):
        gate_set = GATE_SETS[family]
        if len(families) > 1:
            lines += [*([""] if i else []), f"### {gate_set.label} ({family})", ""]
        timed = [r for r in timed_all if _family(r) == family]
        lines += _family_gates(
            gate_set,
            verdicts,
            planners,
            timed if timing_rows is not None and (timed or len(families) == 1) else None,
            timing_source,
            radius,
        )
    return lines


def _slam_pairings(rows: Sequence[Row]) -> list[str]:
    """Each nominal SLAM row against its reference (the same navigator on the true pose and map,
    :attr:`~.metrics.GateSet.references`), or nothing when the run has no SLAM row."""
    nominal = {r.name: r for r in rows if r.kind == "planner" and r.setting is None}
    slam = [r for r in nominal.values() if _family(r) == _SLAM_FAMILY]
    if not slam:
        return []
    references = GATE_SETS[_SLAM_FAMILY].references
    lines = [
        "## SLAM against the true pose and map",
        "",
        "Each SLAM row against the row that drives the same navigator and action kind on the "
        "true pose and map, layout by layout: both reached the goal, only the SLAM row, only the "
        "reference; the exact McNemar test on the discordant pairs; the median times to goal on "
        "the layouts both reached, and their ratio (SLAM over reference). SLAM is given the "
        "layout's true start pose, which defines its map frame, and nothing of the truth after "
        "it. S-slam-c-noisy is given that pose plus SLAM-4's start error, with the goal and the "
        "arena's box in the frame that start defines; its pose error is scored after removing "
        "that known start transform.",
        "",
        "| SLAM Row | Reference | Both | SLAM Only | Reference Only | McNemar p "
        "| Median Time (s), SLAM / Reference | Time Ratio |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in slam:
        name = references.get(row.name, "–")
        if name not in nominal:
            lines.append(f"| {row.name} | {name} | – | – | – | – | – | not played |")
            continue
        test = mcnemar(row.episodes, nominal[name].episodes)
        both = common_successes(row.episodes, nominal[name].episodes)
        ratio = both.first_time / both.second_time if both.count else math.nan
        lines.append(
            f"| {row.name} | {name} | {both.count} | {test.first_only} | {test.second_only} "
            f"| {test.p_value:.3f} | {_number(both.first_time, 1)} / {_number(both.second_time, 1)} "
            f"| {_number(ratio, 3)} |"
        )
    return [*lines, ""]


def _primary(policy: Row, planner: Row) -> bool:
    """Like for like: the online planner of the policy's own action kind."""
    row = PLANNER_ROWS.get(planner.name)
    return row is not None and (row.map_source, row.actions) == ("online", policy.actions)


def _pairs(rows: Sequence[Row]) -> list[tuple[Row, Row]]:
    """Each policy row with each planner row of the policies' sensor (any planner row of no
    known name too) at the same setting and value."""
    planners = [
        r
        for r in rows
        if r.kind == "planner"
        and (r.name not in PLANNER_ROWS or PLANNER_ROWS[r.name].sensor == POLICY_SENSOR)
    ]
    return [
        (policy, planner)
        for policy in rows
        if policy.kind == "policy"
        for planner in planners
        if (planner.setting, planner.value) == (policy.setting, policy.value)
    ]


def _pairings(rows: Sequence[Row]) -> list[str]:
    lines = [
        "## Policies against planners",
        "",
        "Paired layout by layout: both reached the goal, only the policy, only the planner; the "
        "exact McNemar test on the discordant pairs; medians on the layouts both reached. "
        "Reported, not gated. The primary pairings are like for like: each policy against the "
        "online planner of its own action kind (TD3 against P-online-c, DQN against "
        "P-online-d), which sees only the readings the policy sees; the true-map planners are "
        "an oracle upper bound.",
        "",
        "| Policy | Planner | Setting | Value | Both | Policy Only | Planner Only | McNemar p "
        "| Median Path (m), Policy / Planner | Median Time (s), Policy / Planner | Pairing |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for policy, planner in _pairs(rows):
        test = mcnemar(policy.episodes, planner.episodes)
        both = common_successes(policy.episodes, planner.episodes)
        lines.append(
            f"| {policy.name} | {planner.name} | {_setting(policy)} | {both.count} "
            f"| {test.first_only} | {test.second_only} | {test.p_value:.3f} "
            f"| {_number(both.first_path, 2)} / {_number(both.second_path, 2)} "
            f"| {_number(both.first_time, 1)} / {_number(both.second_time, 1)} "
            f"| {'primary' if _primary(policy, planner) else '–'} |"
        )
    return lines


def _spread(rows: Sequence[Row]) -> list[str]:
    """Per agent type with several checkpoints, against each planner on each setting: the range
    of the checkpoints' success rates and of their differences from the planner's. There is no
    pooled claim."""
    groups: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    for policy, planner in _pairs(rows):
        rate = summarize(policy.episodes).success_rate
        difference = rate - summarize(planner.episodes).success_rate
        key = (policy.name.split()[0], planner.name, _setting(policy))
        groups.setdefault(key, []).append((rate, difference))
    lines = [
        f"| {agent} | {planner_name} | {setting} | {len(values)} "
        f"| {min(r for r, _ in values) * 100:.1f} to {max(r for r, _ in values) * 100:.1f}% "
        f"| {min(d for _, d in values) * 100:+.1f} to {max(d for _, d in values) * 100:+.1f} |"
        for (agent, planner_name, setting), values in groups.items()
        if len(values) > 1
    ]
    if not lines:
        return []
    return [
        "## Spread across checkpoints",
        "",
        "Each agent type with several checkpoints: the range of their success rates, and of each "
        "one's success minus the planner's in points.",
        "",
        "| Agent | Planner | Setting | Value | Checkpoints | Success | Difference (points) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
        *lines,
        "",
    ]


def render_report(
    rows: Sequence[Row],
    *,
    title: str,
    header: Sequence[tuple[str, str]],
    timing_rows: Sequence[Row] | None = None,
    timing_source: str | None = None,
) -> str:
    """The Markdown report of ``rows``, with ``header`` as its opening list. G4 is judged on
    ``timing_rows`` (a solo timing run of the planner rows, named by ``timing_source``) when
    given, else on ``rows``' own step times, and the report says which.

    Raises:
        ValueError: If the rows were played with different robot radii.
    """
    return "\n".join(
        [
            f"# {title}",
            "",
            *(f"- **{name}**: {value}" for name, value in header),
            "",
            "Episode i of every row resets with the same seed, so every row plays the same layouts. "
            "SPL weights each success by the shortest path (the planner's on the true map with no "
            "margin) over the longer of it and the path driven. Two biases go with it: that "
            "shortest path is A* on a grid inflated by r plus half a cell, then smoothed, so it "
            "overestimates the true shortest path, which raises every row's SPL a little; and it "
            "runs to the goal's centre while an episode succeeds on entering the goal radius "
            "(0.2 m), so a robot can stop short of the shortest length and its ratio is capped "
            "at 1. Both apply alike to every row. Min clearance is from the robot's centre; "
            "Reduced Margin counts episodes whose plans stepped down the margin ladder.",
            "",
            "## Rows",
            "",
            *_rows_table(rows),
            "",
            *_gates(rows, timing_rows, timing_source),
            "",
            *_slam_pairings(rows),
            *_pairings(rows),
            "",
            *_spread(rows),
        ]
    )

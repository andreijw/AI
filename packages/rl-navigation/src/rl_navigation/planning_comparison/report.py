"""The comparison's Markdown report: every row, the registered gates of each planner family the
run played, and each policy paired with each planner of its sensor on the same setting, the
like-for-like pairings (a policy against the online planner of its own action kind) marked
primary."""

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
    SLIDING_P99_MS,
    STEP_MAX_MS,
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


def _rows_table(rows: Sequence[Row]) -> list[str]:
    planners = [r for r in rows if r.kind == "planner"]
    with_time = any(GATE_SETS[f].time_to_goal for f in _families(planners))
    lines = [
        "| Row | Setting | Value | Episodes | Success (95% CI) | Collisions | Timeouts | SPL "
        "| Min Clearance (m) | Clearance p5 (m) | Reduced Margin | Step Max (ms) "
        f"| Sliding {REPLAN_PERIOD}-Step p99 (ms) |"
        + (" Time to Goal, median (s) |" if with_time else ""),
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: "
        "| :---: | :---: |" + (" :---: |" if with_time else ""),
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
        )
    return lines


def _robot_radius(rows: Sequence[Row]) -> float:
    radii = {row.robot_radius for row in rows}
    if len(radii) != 1:
        raise ValueError(f"a report needs one robot radius across its rows, got {sorted(radii)}")
    return radii.pop()


def _g4_rows(planners: Sequence[Row], family: str = _DEFAULT_FAMILY) -> list[Row | str]:
    """The planner rows of ``family`` its speed gate judges, by :data:`~.metrics.G4_SCOPE`: each
    of the family's nominal rows in :data:`PLANNER_ROWS` order, or its name where the run has
    none, then any nominal planner row of no known name (default family), then (``"every"``)
    the perturbed rows."""
    planners = [r for r in planners if _family(r) == family]
    nominal = {r.name: r for r in planners if r.setting is None}
    names = [name for name, row in PLANNER_ROWS.items() if row.family == family]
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
    scope = "each planner's nominal row" if G4_SCOPE == "nominal" else "every planner row"

    def bound(gate) -> str:
        text = gate.bound_text()
        return text if gate.same_as is None else f"{text}, every episode as {gate.same_as}'s"

    lines = [
        f"{gate_set.registered} on the nominal rows, with r = {radius:g} m:",
        "",
        *(f"- **{g.name}** ({g.row}): {bound(g)}" for g in gate_set.gates),
        f"- **{speed}** ({scope}): the 99th percentile of the {REPLAN_PERIOD}-step sliding mean "
        f"≤ {SLIDING_P99_MS:g} ms and every step ≤ {STEP_MAX_MS:g} ms",
        "",
        "| Gate | Row | Success | Collisions | Min Clearance (m) |"
        + (" Same Episodes |" if same else "")
        + " Verdict |",
        "| :--- | :--- | :---: | :---: | :---: |" + (" :---: |" if same else "") + " :---: |",
    ]
    for gate in gate_set.gates:
        if gate.name not in verdicts:
            lines.append(
                f"| {gate.name} | {gate.row} | – | – | – |"
                + (" – |" if same else "")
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
        verdict = speed_verdict(summarize(row.episodes))
        lines.append(
            f"| {row.name} | {_setting(row)} | {verdict.sliding_ms_p99:.2f} "
            f"| {verdict.step_ms_max:.1f} | {'pass' if verdict.passed else 'FAIL'} |"
        )
    return lines


def _gates(
    rows: Sequence[Row], timing_rows: Sequence[Row] | None, timing_source: str | None
) -> list[str]:
    """The gates of every family the run or the solo timing run played, each family under its
    own sub-heading when there are several. A family whose rows the run played only as another
    family's references (``same_as``, such as P-true-c for L1) is not judged: its gates were
    registered for other layouts, so a line names the rows instead of a block."""
    planners = [r for r in rows if r.kind == "planner"]
    timed_all = [r for r in timing_rows or () if r.kind == "planner"]
    verdicts = {
        v.gate.name: v for v in gate_verdicts({r.name: r for r in planners if r.setting is None})
    }
    radius = _robot_radius(rows)
    present = _families([*planners, *timed_all])
    references = {g.same_as for f in present for g in GATE_SETS[f].gates if g.same_as}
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
            *_pairings(rows),
            "",
            *_spread(rows),
        ]
    )

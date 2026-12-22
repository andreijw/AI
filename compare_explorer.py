"""Play the frontier explorer's rows on seeded layouts and hand-built arenas, and report how they
compare.

The rows (``rl_navigation.exploration_comparison``): ``E-slam``, the explorer on scan-matching
SLAM; ``E-truepose``, on the true pose; ``E-oracle``, on the true map's frontiers; ``E-big``,
``E-slam`` on 10 x 10 m arenas; ``E-edge``, ``E-slam`` on the hand-built arenas (which ignore the
seeds). Every row but ``E-edge`` plays layouts ``--first-seed`` to ``--first-seed + --episodes -
1``. A run split into jobs (``--records`` each) is reported together with ``--from-records``,
which refuses records of different or unknown code. Nothing is written but ``--records`` and
``--report``, and an existing records file is never overwritten.

The header records the seeds, the commit, whether the working tree was clean (else a hash of its
changes), the settings, and the load average at the start and the end, since step times are
measured in the run.
"""

import argparse
import os
from dataclasses import fields

import run_provenance
from rl_navigation.exploration_comparison import (
    EDGE_CASES,
    ROWS,
    Row,
    layout_case,
    merge_records,
    render_report,
    run_episode,
    save_records,
)
from rl_navigation.exploration_comparison.rows import FOLLOWER, NAVIGATOR
from rl_navigation.planning.explorer import ExplorerParams

ROOT = os.path.dirname(os.path.abspath(__file__))
TITLE = "Exploration comparison: the frontier explorer on SLAM, the true pose and the true map"


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", nargs="+", choices=list(ROWS), help="Rows to play")
    parser.add_argument("--first-seed", type=int, help="The first layout's seed")
    parser.add_argument("--episodes", type=int, help="Layouts per row, from --first-seed on")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=ExplorerParams.max_steps,
        help=f"The explorer's step limit (default {ExplorerParams.max_steps})",
    )
    parser.add_argument("--records", help="JSON file to write the episodes to, after each row")
    parser.add_argument("--report", help="Markdown file to write the report to (default: print)")
    parser.add_argument(
        "--from-records",
        nargs="+",
        metavar="RECORDS",
        help="Report these records files of one run together, playing nothing",
    )
    args = parser.parse_args()
    if args.from_records:
        if args.rows or args.first_seed is not None or args.episodes is not None:
            parser.error("--from-records plays nothing: give it only --report")
        return parser, args
    if args.first_seed is None or args.episodes is None:
        parser.error("--first-seed and --episodes are required unless --from-records is given")
    if args.episodes <= 0 or args.max_steps <= 0:
        parser.error("--episodes and --max-steps must be positive integers.")
    if not args.rows:
        parser.error("nothing to play: give --rows")
    if args.records and os.path.exists(args.records):
        parser.error(f"{args.records} exists: give another path")
    return parser, args


def _settings() -> str:
    explorer = ExplorerParams()
    values = ", ".join(
        f"{f.name} {getattr(explorer, f.name)}" for f in fields(explorer) if f.name != "max_steps"
    )
    return (
        f"explorer: {values}; navigator margin {NAVIGATOR.margin:g} m; follower v_max "
        f"{FOLLOWER.v_max:g} m/s, omega_max {FOLLOWER.omega_max:g} rad/s, dt {FOLLOWER.dt:g} s"
    )


def _cases(name, seeds):
    family = ROWS[name].family
    if family == "edge":
        return list(enumerate(EDGE_CASES))
    return [(seed, layout_case(seed, big=family == "big")) for seed in seeds]


def _seeds(rows, first, last, episodes):
    """The header's "Seeds" line: the layouts, and what E-edge plays instead."""
    edge = [name for name in rows if ROWS[name].family == "edge"]
    played = [] if len(edge) == len(rows) else [f"{first} to {last} ({episodes} layouts)"]
    if edge:
        cases = f"E-edge plays its {len(EDGE_CASES)} hand-built cases, whatever the seeds"
        played.append(cases if played else f"none: {cases}")
    return "; ".join(played)


def _play(args):
    """Play every row, saving after each; the rows and header."""
    job = os.path.basename(args.records) if args.records else "this run"
    last = args.first_seed + args.episodes - 1
    header = [
        ("Seeds", _seeds(args.rows, args.first_seed, last, args.episodes)),
        ("Commit", run_provenance.commit(ROOT)),
        ("Working tree", run_provenance.working_tree(ROOT)),
        (f"Load average at start ({job})", run_provenance.load_average()),
        ("Rows", ", ".join(args.rows)),
        ("Max steps", str(args.max_steps)),
        ("Settings", _settings()),
    ]
    rows = []
    for name in args.rows:
        print(f"Playing {name}", flush=True)
        episodes = tuple(
            run_episode(ROWS[name], case, seed, max_steps=args.max_steps)
            for seed, case in _cases(name, range(args.first_seed, last + 1))
        )
        rows.append(Row(name, episodes))
        if args.records:
            save_records(args.records, rows, header)
    header.append((f"Load average at end ({job})", run_provenance.load_average()))
    if args.records:
        save_records(args.records, rows, header)
        print(f"Records saved to '{args.records}'")
    return rows, header


def _merged(parser, paths):
    """The rows and header of one run's records files, refusing files of different or unknown
    code."""
    try:
        rows, header = merge_records(paths)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    refusal = run_provenance.mixed(header, len(paths))
    if refusal:
        parser.error(refusal)
    limits = [value for name, value in header if name == "Max steps"]
    if len(limits) > 1:
        parser.error(f"the records were played with different 'Max steps': {limits}")
    return rows, header


def main():
    """Play the rows, or report records already played, and write what was asked for."""
    parser, args = _parse_args()
    rows, header = _merged(parser, args.from_records) if args.from_records else _play(args)
    report = render_report(rows, title=TITLE, header=header)
    if args.report:  # before the print, which a cp1252 pipe on Windows can refuse
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(report)
    print(report)
    if args.report:
        print(f"Report saved to '{args.report}'")


if __name__ == "__main__":
    main()

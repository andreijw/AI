"""Run a manual-test command and stamp each line of its output with the wall seconds since launch.

For the `TESTING.md` rows an assistant runs itself (the dev-loop skill, "Manual rows you run yourself"):
a virtual-robot run in the viewer prints its own virtual time on each line (``41.10 s  explore task ...``),
and this adds the wall time beside it, so the pacing (`VR-7`: the robot never runs ahead of the wall clock)
and every line the row expects can be read from one transcript instead of a stopwatch.

Usage (the virtual environment's Python; give the command's interpreter as an absolute path, since on
Windows a relative one is not found)::

    python .claude/skills/dev-loop/scripts/timed_run.py --timeout 120 -- \
        C:/dev/AI/.venv/Scripts/python.exe -u -m rl_hardware.virtual --explore --seed 1 --seconds 50

Lines matching ``--drop`` (default: the sonar lines) are left out. ``--until TEXT`` stops the run a few
seconds after the first line containing TEXT, for a run without ``--seconds``. At ``--timeout`` the whole
process tree is stopped: on Windows a venv's ``python.exe`` is a launcher whose child runs the program, so
stopping the launcher alone leaves the window open (2026-12-31). Exit status: the command's, or 124 when
the timeout stopped it, or 0 when ``--until``'s line stopped it.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time

GRACE_S = 3.0  # how long a run goes on after --until's line, for the lines that follow it


def stop_tree(process: subprocess.Popen[str]) -> None:
    """Stop the process and every process it started."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        os.killpg(process.pid, signal.SIGKILL)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--timeout", type=float, required=True, help="wall seconds before the run is stopped"
    )
    parser.add_argument(
        "--until", help="stop a few seconds after the first line containing this text"
    )
    parser.add_argument(
        "--drop", default=r"front .* left .* right ", help="regex of lines to leave out"
    )
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the command, after --")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the command after --")
    drop = re.compile(args.drop) if args.drop else None
    start = time.monotonic()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=os.name != "nt",
    )
    timed_out = threading.Event()

    def on_timeout() -> None:
        timed_out.set()
        stop_tree(process)

    timer = threading.Timer(args.timeout, on_timeout)
    timer.start()
    seen_until = False
    assert process.stdout is not None
    for line in process.stdout:
        if drop is not None and drop.search(line):
            continue
        print(f"[wall {time.monotonic() - start:7.2f} s] {line.rstrip()}", flush=True)
        if args.until and not seen_until and args.until in line:
            seen_until = True
            threading.Timer(GRACE_S, stop_tree, args=(process,)).start()
    status = process.wait()
    timer.cancel()
    if timed_out.is_set():
        print(f"[timed_run] stopped at the {args.timeout:g} s timeout", flush=True)
        return 124
    return 0 if seen_until else status


if __name__ == "__main__":
    sys.exit(main())

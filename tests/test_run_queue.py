"""Tests for the machine-wide run queue (.claude/skills/experiment-runner/scripts/run_queue.py).

The script is not part of the package, so it is loaded from its path. Jobs are tiny
``python -c`` programs and the queue lives in ``tmp_path``. Whether a process is alive is
decided by the tests' own oracle, not the code under test: ``/proc`` on POSIX, and
``WaitForSingleObject`` and ``IsProcessInJob`` through ctypes on Windows.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest

from tests.helpers import needs_posix_signals

WINDOWS = sys.platform == "win32"
posix_only = pytest.mark.skipif(WINDOWS, reason="process groups, zombies and file modes are POSIX")
windows_only = pytest.mark.skipif(not WINDOWS, reason="Job Objects and logon sessions are Windows")

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / ".claude"
    / "skills"
    / "experiment-runner"
    / "scripts"
    / "run_queue.py"
)
SLEEP_CODE = "import time; time.sleep(60)"
SLEEP = [sys.executable, "-c", SLEEP_CODE]
# On Windows a venv's python.exe is a launcher that starts the real interpreter as its child;
# the base interpreter is the process itself, so its pid is the one that sleeps.
BASE_PYTHON = str(Path(sys.base_prefix) / "python.exe") if WINDOWS else sys.executable
CREATE_BREAKAWAY_FROM_JOB = 0x01000000
CREATE_NO_WINDOW = 0x08000000


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    KERNEL32.OpenProcess.restype = wintypes.HANDLE
    KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    KERNEL32.WaitForSingleObject.restype = wintypes.DWORD
    KERNEL32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    KERNEL32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    KERNEL32.CreateJobObjectW.restype = wintypes.HANDLE
    KERNEL32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    KERNEL32.OpenJobObjectW.restype = wintypes.HANDLE
    KERNEL32.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    KERNEL32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    KERNEL32.IsProcessInJob.argtypes = [
        wintypes.HANDLE,
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.BOOL),
    ]
    KERNEL32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]

    def _job_name(job_id: str) -> str:
        return f"Local\\rl-queue-{job_id}"

    def _alive(pid: int) -> bool:
        handle = KERNEL32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return KERNEL32.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: running
        finally:
            KERNEL32.CloseHandle(handle)

    def _kill(pid: int) -> None:
        handle = KERNEL32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
        if handle:
            KERNEL32.TerminateProcess(handle, 1)
            KERNEL32.CloseHandle(handle)

    def _in_job(pid: int, job_id: str) -> bool:
        job = KERNEL32.OpenJobObjectW(0x0004, False, _job_name(job_id))  # JOB_OBJECT_QUERY
        assert job, f"the Job Object of {job_id} should exist"
        process = KERNEL32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        result = wintypes.BOOL()
        try:
            assert KERNEL32.IsProcessInJob(process, job, ctypes.byref(result))
        finally:
            KERNEL32.CloseHandle(process)
            KERNEL32.CloseHandle(job)
        return bool(result.value)

    def _kill_group(job: dict) -> None:
        handle = KERNEL32.OpenJobObjectW(0x0008, False, _job_name(job["id"]))  # TERMINATE
        assert handle, "the job's group should still exist"
        KERNEL32.TerminateJobObject(handle, 1)
        KERNEL32.CloseHandle(handle)

    def _new_group(job_id: str, pid: int) -> int:
        """Create the Job Object the queue would use for ``job_id`` and put ``pid`` in it."""
        job = KERNEL32.CreateJobObjectW(None, _job_name(job_id))
        process = KERNEL32.OpenProcess(0x0100 | 0x0001, False, pid)  # SET_QUOTA | TERMINATE
        try:
            assert KERNEL32.AssignProcessToJobObject(job, process)
        finally:
            KERNEL32.CloseHandle(process)
        return job

    def _close_group(handle: int) -> None:
        KERNEL32.CloseHandle(handle)

else:

    def _alive(pid: int) -> bool:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            return False
        return stat.rsplit(")", 1)[1].split()[0] != "Z"

    def _kill(pid: int) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)

    def _kill_group(job: dict) -> None:
        os.killpg(job["pgid"], signal.SIGKILL)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_queue", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_queue"] = module
    spec.loader.exec_module(module)
    return module


# A program that loads the script the way the tests do (for a second process).
LOAD_IN_CHILD = (
    "import importlib.util as u, sys\n"
    f"s = u.spec_from_file_location('rq', {str(SCRIPT)!r}); m = u.module_from_spec(s)\n"
    "sys.modules['rq'] = m; s.loader.exec_module(m)\n"
)


@pytest.fixture
def rq(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The module, with the queue directory in tmp_path and 2 slots."""
    monkeypatch.setenv("RL_QUEUE_DIR", str(tmp_path / "queue"))
    monkeypatch.setenv("RL_QUEUE_SLOTS", "2")
    monkeypatch.setenv("RL_QUEUE_POLL", "0.05")
    module = _load()
    # Commands that notice queued jobs start a worker; here that is recorded, not done.
    module.real_spawn_worker = module.spawn_worker
    module.spawned = []
    monkeypatch.setattr(module, "spawn_worker", lambda queue: module.spawned.append(1))
    return module


@pytest.fixture
def live_group() -> Iterator[Callable[[str], tuple[subprocess.Popen, dict]]]:
    """Start a sleeper in the process group the queue would give a job id.

    Returns the sleeper and the record fields that name the group: its pgid on POSIX; on
    Windows the group is the Job Object named for the id, whose handle the fixture keeps.
    """
    started: list[tuple[subprocess.Popen, int | None]] = []

    def start(job_id: str) -> tuple[subprocess.Popen, dict]:
        if WINDOWS:
            sleeper = subprocess.Popen([BASE_PYTHON, "-c", SLEEP_CODE])
            started.append((sleeper, _new_group(job_id, sleeper.pid)))
            return sleeper, {"pgid": None}
        sleeper = subprocess.Popen(SLEEP, start_new_session=True)
        started.append((sleeper, None))
        return sleeper, {"pgid": sleeper.pid}

    yield start
    for sleeper, group in started:
        sleeper.kill()
        sleeper.wait()
        if group is not None:
            _close_group(group)


def _is_wrapper(cmd: list[str]) -> bool:
    """Whether a command the worker launches is a job's wrapper (the script re-run on itself)."""
    return str(SCRIPT) in cmd


def _bounded(call: Callable[[], int], timeout: float = 30.0) -> int:
    """Run ``call`` in a thread and fail, rather than hang, if it does not return in time."""
    result: list[int] = []
    thread = threading.Thread(target=lambda: result.append(call()), daemon=True)
    thread.start()
    thread.join(timeout)
    assert result, f"did not return within {timeout} s"
    return result[0]


def _submit(rq: ModuleType, name: str, code: str, item: str = "t", *extra: str) -> None:
    argv = ["submit", "--name", name, "--item", item, "--no-worker", *extra]
    assert rq.main([*argv, "--", sys.executable, "-c", code]) == 0


def _jobs(rq: ModuleType) -> list[dict]:
    """The records, read under the queue lock as every reader of the queue does."""
    queue = rq.Queue(rq.queue_dir())
    with queue.locked():
        return queue.jobs()


def _update(rq: ModuleType, job: dict, **fields: object) -> dict:
    queue = rq.Queue(rq.queue_dir())
    job.update(fields)
    with queue.locked():
        queue.write(job)
    return job


def _remove_record(rq: ModuleType, job_id: str) -> None:
    queue = rq.Queue(rq.queue_dir())
    with queue.locked():
        (queue.jobs_dir / f"{job_id}.json").unlink(missing_ok=True)


def _wait_until(condition: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        time.sleep(0.02)
    return condition()


def _max_overlap(jobs: list[dict]) -> int:
    events = [(j["start"], 1) for j in jobs] + [(j["end"], -1) for j in jobs]
    running = peak = 0
    for _, delta in sorted(events, key=lambda e: (e[0], e[1])):  # an end sorts before a start
        running += delta
        peak = max(peak, running)
    return peak


def test_slot_cap_is_never_exceeded(rq: ModuleType, tmp_path: Path) -> None:
    """At most the cap's 2 jobs run at once, counted from the start and end each job records
    itself, not from the queue's own bookkeeping; and the queue does fill both slots."""
    spans = tmp_path / "spans"
    spans.mkdir()
    job = (  # one file per job: appends from two processes may interleave (Windows)
        "import os, time\n"
        "start = time.monotonic(); time.sleep(0.25)\n"
        f"with open(os.path.join({str(spans)!r}, str(os.getpid())), 'w') as f:\n"
        "    f.write(f'{start} {time.monotonic()}')\n"
    )
    for i in range(5):
        _submit(rq, f"j{i}", job)
    assert rq.main(["run"]) == 0
    jobs = _jobs(rq)
    assert [j["state"] for j in jobs] == ["done"] * 5
    recorded = [
        dict(zip(("start", "end"), map(float, span.read_text().split()), strict=True))
        for span in spans.iterdir()
    ]
    assert len(recorded) == 5
    assert _max_overlap(recorded) <= 2, "More jobs ran at once than the 2 slots"
    assert _max_overlap(jobs) == 2, "The queue should start a job in each free slot"


def test_a_second_worker_exits_at_once_while_one_holds_the_lock(rq: ModuleType) -> None:
    queue = rq.Queue(rq.queue_dir())
    _submit(rq, "waiting", "pass")
    held = rq.try_worker_lock(queue)
    assert held is not None
    assert rq.main(["run"]) == 0  # returns without running anything
    assert _jobs(rq)[0]["state"] == "queued"
    rq.release_worker_lock(held)


def test_queued_jobs_start_in_submission_order(rq: ModuleType) -> None:
    for i in range(6):
        _submit(rq, f"j{i}", "pass")
    rq.main(["run"])
    started = sorted(_jobs(rq), key=lambda j: j["start"])
    assert [j["name"] for j in started[:2]] == ["j0", "j1"]
    assert [j["name"] for j in _jobs(rq)] == [f"j{i}" for i in range(6)]


def test_ids_sort_in_submission_order_within_one_clock_tick(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows' wall clock ticks every few milliseconds, so several submits can read the same
    time; their ids must still sort, and so start, in submission order."""
    monkeypatch.setattr(rq.time, "time_ns", lambda: 1_000_000_000)
    names = [f"same-tick-{i}" for i in range(8)]
    for name in names:
        _submit(rq, name, "pass")
    assert [j["name"] for j in _jobs(rq)] == names


def test_failed_job_records_exit_code(rq: ModuleType) -> None:
    _submit(rq, "bad", "import sys; sys.exit(3)")
    assert rq.main(["run"]) == 0
    (job,) = _jobs(rq)
    assert job["state"] == "failed"
    assert job["exit_code"] == 3


def test_job_gets_single_thread_env_and_its_own_process_group(
    rq: ModuleType, tmp_path: Path
) -> None:
    """On POSIX the job's parent (the wrapper) leads the job's own process group; on Windows the
    job (here the real interpreter behind a venv launcher) is in the job's Job Object."""
    out, go = tmp_path / "out.txt", tmp_path / "go"
    leader = "str(os.getpgrp() == os.getppid())" if not WINDOWS else "'-'"
    code = (
        "import os, time\n"
        f"open({str(out)!r} + '.tmp', 'w').write(' '.join([os.environ['OPENBLAS_NUM_THREADS'],"
        " os.environ['OMP_NUM_THREADS'], os.environ['MKL_NUM_THREADS'], os.environ['X'],"
        f" {leader}, str(os.getpid())]))\n"
        f"os.replace({str(out)!r} + '.tmp', {str(out)!r})\n"
        f"while not os.path.exists({str(go)!r}): time.sleep(0.02)\n"
    )
    _submit(rq, "env", code, "t", "--env", "X=7")
    worker = _start_worker(rq)
    try:
        assert _wait_until(out.exists), "the job should have started"
        *values, pid = out.read_text().split()
        assert values == ["1", "1", "1", "7", "-" if WINDOWS else "True"]
        if WINDOWS:
            assert _in_job(int(pid), _jobs(rq)[0]["id"]), "the job must run inside its group"
        go.touch()
        assert worker.wait(timeout=15) == 0
    finally:
        go.touch()
        worker.kill()
    assert _jobs(rq)[0]["state"] == "done"


def test_cancel_kills_the_job_and_its_child(rq: ModuleType, tmp_path: Path) -> None:
    """The child is started with this venv's python, so on Windows the pid it records is the
    real interpreter behind the launcher: a grandchild of the job that must die too."""
    pid_file = tmp_path / "child.pid"
    child = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    code = (
        "import subprocess, sys, time;"
        f" c = subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(60)"
    )
    _submit(rq, "spawner", code)
    worker = subprocess.Popen([sys.executable, str(SCRIPT), "run"], env=os.environ.copy())
    child = None
    try:
        child = _wait_for(pid_file)
        assert _alive(child)
        job = _jobs(rq)[0]
        assert rq.main(["cancel", job["id"]]) == 0
        assert _wait_until(lambda: not _alive(child), 5), "the job's child should be killed"
        child = None  # dead: its pid may be reused, so it is not killed below
        assert not _alive(job["pid"]), "the wrapper should be killed"
        assert worker.wait(timeout=10) == 0
    finally:
        worker.kill()
        if child is not None:
            _kill(child)
    assert _jobs(rq)[0]["state"] == "cancelled"


def test_cancel_by_item_cancels_queued_jobs(rq: ModuleType) -> None:
    _submit(rq, "a", "pass", "keep")
    _submit(rq, "b", "pass", "drop")
    assert rq.main(["cancel", "--item", "drop"]) == 0
    assert {j["name"]: j["state"] for j in _jobs(rq)} == {"a": "queued", "b": "cancelled"}


def test_wait_returns_nonzero_after_a_failure(rq: ModuleType) -> None:
    _submit(rq, "ok", "pass", "good")
    _submit(rq, "bad", "raise SystemExit(1)", "mixed")
    _submit(rq, "ok2", "pass", "mixed")
    rq.main(["run"])
    assert _bounded(lambda: rq.main(["wait", "--item", "good"])) == 0
    assert _bounded(lambda: rq.main(["wait", "--item", "mixed"])) == 1


def test_stale_running_record_is_reclaimed(rq: ModuleType, capsys: pytest.CaptureFixture) -> None:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    queue = rq.Queue(rq.queue_dir())
    _submit(rq, "ghost", "pass")
    job = queue.jobs()[0]  # the only job so far
    job.update(state="running", pid=dead.pid, pgid=dead.pid, worker=dead.pid, start=time.time())
    queue.write(job)
    _submit(rq, "next", "pass")
    _submit(rq, "after", "pass")
    # Two slots, one taken by the ghost: nothing may overrun, and the ghost must be freed.
    rq.main(["run"])
    states = {j["name"]: j["state"] for j in _jobs(rq)}
    assert states == {"ghost": "failed", "next": "done", "after": "done"}
    assert "lost" in next(j for j in _jobs(rq) if j["name"] == "ghost")["error"]
    capsys.readouterr()
    assert rq.main(["status"]) == 0
    assert "ghost" in capsys.readouterr().out


def test_concurrent_submitters_lose_no_job(rq: ModuleType, tmp_path: Path) -> None:
    env = {**os.environ, "RL_QUEUE_DIR": str(tmp_path / "queue")}

    def submit(tag: str) -> None:
        for i in range(3):
            cmd = [sys.executable, str(SCRIPT), "submit", "--name", f"{tag}{i}", "--item", tag]
            subprocess.run([*cmd, "--no-worker", "--", "true"], env=env, check=True)

    threads = [threading.Thread(target=submit, args=(tag,)) for tag in "ab"]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    jobs = _jobs(rq)
    assert len(jobs) == 6
    assert len({j["id"] for j in jobs}) == 6
    assert {j["name"] for j in jobs} == {f"{t}{i}" for t in "ab" for i in range(3)}


def test_status_lists_one_line_per_job_and_filters_by_item(
    rq: ModuleType, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submit(rq, "one", "pass", "x")
    _submit(rq, "two", "pass", "y")
    capsys.readouterr()
    assert rq.main(["status", "--item", "x"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and "one" in lines[0] and "queued" in lines[0]


# --- worker lock, auto-start and the lost wakeup ---------------------------------------------


def test_worker_rechecks_the_queue_after_releasing_its_lock(rq: ModuleType) -> None:
    """A job submitted in the window after the worker decided it was idle is still run."""
    _submit(rq, "first", "pass")
    calls: list[int] = []

    def late_submit() -> None:
        probe = rq.try_worker_lock(rq.Queue(rq.queue_dir()))
        assert probe is not None, "the worker must have released worker.lock by now"
        rq.release_worker_lock(probe)
        if not calls:
            calls.append(1)
            _submit(rq, "late", "pass")  # the submitter saw the lock held, so spawned nobody

    rq.before_idle_recheck = late_submit
    assert rq.main(["run"]) == 0
    assert {j["name"]: j["state"] for j in _jobs(rq)} == {"first": "done", "late": "done"}


def test_submit_spawns_a_worker_only_when_nobody_holds_the_lock(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned = rq.spawned
    queue = rq.Queue(rq.queue_dir())
    held = rq.try_worker_lock(queue)
    assert held is not None
    assert rq.main(["submit", "--name", "a", "--item", "t", "--", "true"]) == 0
    assert spawned == []
    rq.release_worker_lock(held)
    assert rq.main(["submit", "--name", "b", "--item", "t", "--", "true"]) == 0
    assert spawned == [1]


def test_auto_started_worker_is_unique_and_exits_when_idle(rq: ModuleType, tmp_path: Path) -> None:
    env = {**os.environ, "RL_QUEUE_DIR": str(tmp_path / "queue")}
    code = "import time; time.sleep(0.4)"
    for i in range(3):
        cmd = [sys.executable, str(SCRIPT), "submit", "--name", f"a{i}", "--item", "auto"]
        subprocess.run(
            [*cmd, "--", sys.executable, "-c", code], env=env, check=True, capture_output=True
        )
    assert _bounded(lambda: rq.main(["wait", "--item", "auto"])) == 0
    jobs = _jobs(rq)
    assert [j["state"] for j in jobs] == ["done"] * 3
    assert len({j["worker"] for j in jobs}) == 1
    queue = rq.Queue(rq.queue_dir())
    deadline = time.time() + 5
    lock = None
    while lock is None and time.time() < deadline:
        lock = rq.try_worker_lock(queue)  # free once the worker has exited
        time.sleep(0.05)
    assert lock is not None
    rq.release_worker_lock(lock)


def test_wait_starts_a_worker_for_queued_jobs(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rq, "spawn_worker", rq.real_spawn_worker)
    _submit(rq, "orphan", "pass", "w")
    assert _bounded(lambda: rq.main(["wait", "--item", "w"])) == 0
    assert _jobs(rq)[0]["state"] == "done"


# --- the stale rule, pid reuse and the real exit code -------------------------------------------


def _make_running(rq: ModuleType, **fields: object) -> tuple[object, dict]:
    _submit(rq, "r", "pass")
    job = _update(rq, _jobs(rq)[0], state="running", start=time.time(), **fields)
    return rq.Queue(rq.queue_dir()), job


def _dead_pid() -> int:
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    return dead.pid


def test_job_dead_but_worker_alive_stays_running(rq: ModuleType) -> None:
    queue, job = _make_running(rq, pid=_dead_pid(), pgid=_dead_pid(), worker=os.getpid())
    with queue.locked():
        queue.reclaim_stale()
    assert queue.jobs()[0]["state"] == "running"


def test_worker_dead_but_job_alive_stays_running(rq: ModuleType) -> None:
    sleeper = subprocess.Popen(SLEEP)
    try:
        queue, job = _make_running(
            rq,
            pid=sleeper.pid,
            pgid=sleeper.pid,
            worker=_dead_pid(),
            pid_start=rq.proc_start(sleeper.pid),
        )
        with queue.locked():
            queue.reclaim_stale()
        assert queue.jobs()[0]["state"] == "running"
    finally:
        sleeper.kill()
        sleeper.wait()


def test_reused_pid_is_not_taken_for_the_job(rq: ModuleType) -> None:
    sleeper = subprocess.Popen(SLEEP)
    try:
        queue, job = _make_running(
            rq, pid=sleeper.pid, pgid=sleeper.pid, worker=_dead_pid(), pid_start="1"
        )
        with queue.locked():
            queue.reclaim_stale()
        assert queue.jobs()[0]["state"] == "failed"
    finally:
        sleeper.kill()
        sleeper.wait()


@pytest.mark.parametrize(("written", "state", "code"), [("0", "done", 0), ("5", "failed", 5)])
def test_stale_job_that_finished_keeps_its_real_exit_code(
    rq: ModuleType, written: str, state: str, code: int
) -> None:
    queue, job = _make_running(rq, pid=_dead_pid(), pgid=_dead_pid(), worker=_dead_pid())
    (queue.root / "exit" / job["id"]).write_text(written)
    with queue.locked():
        queue.reclaim_stale()
    got = queue.jobs()[0]
    assert (got["state"], got["exit_code"]) == (state, code)


def test_job_finishing_after_its_worker_was_killed_keeps_its_exit_code(
    rq: ModuleType, tmp_path: Path
) -> None:
    _submit(rq, "orphaned", "import sys, time; time.sleep(1.0); sys.exit(4)")
    worker = _start_worker(rq)
    try:
        deadline = time.time() + 10
        while _jobs(rq)[0]["state"] != "running" and time.time() < deadline:
            time.sleep(0.05)
        worker.kill()
        worker.wait()
        pid = _jobs(rq)[0]["pid"]
        while rq.pid_alive(pid) and time.time() < deadline:  # the job has really finished
            time.sleep(0.05)
        assert rq.main(["status"]) == 0
    finally:
        worker.kill()
    job = _jobs(rq)[0]
    assert (job["state"], job["exit_code"]) == ("failed", 4)


# --- cancel ----------------------------------------------------------------------------------


def _start_worker(rq: ModuleType) -> subprocess.Popen:
    """A worker whose pid is the worker itself (no venv launcher), so killing it is immediate."""
    return subprocess.Popen([BASE_PYTHON, str(SCRIPT), "run"], env=os.environ.copy())


def _wait_for(path: Path) -> int:
    """The pid a job writes to ``path``, once it has."""
    assert _wait_until(lambda: path.exists() and bool(path.read_text())), (
        f"the job should have written {path.name} within 10 s"
    )
    return int(path.read_text())


_IGNORE = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)"


@needs_posix_signals
def test_cancel_escalates_to_sigkill_for_a_job_that_ignores_sigterm(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rq, "KILL_GRACE_SECONDS", 0.3)
    pid_file = tmp_path / "job.pid"
    code = f"{_IGNORE}; import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    _submit(rq, "stubborn", code)
    worker = _start_worker(rq)
    try:
        pid = _wait_for(pid_file)
        assert rq.main(["cancel", _jobs(rq)[0]["id"]]) == 0
        assert not _alive(pid)
        assert worker.wait(timeout=10) == 0
    finally:
        worker.kill()
    assert _jobs(rq)[0]["state"] == "cancelled"


def test_cancel_kills_a_descendant_that_ignores_sigterm(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rq, "KILL_GRACE_SECONDS", 0.3)
    pid_file = tmp_path / "child.pid"
    child = f"{_IGNORE}; import time; time.sleep(60)"
    code = (
        f"import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', {child!r}]);"
        f" open({str(pid_file)!r}, 'w').write(str(c.pid)); time.sleep(60)"
    )
    _submit(rq, "parent", code)
    worker = _start_worker(rq)
    try:
        pid = _wait_for(pid_file)
        assert rq.main(["cancel", _jobs(rq)[0]["id"]]) == 0
        assert not _alive(pid)
        worker.wait(timeout=10)
    finally:
        worker.kill()


@needs_posix_signals
def test_cancel_keeps_the_slot_until_the_processes_are_gone(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rq, "KILL_GRACE_SECONDS", 1.5)
    pid_file = tmp_path / "job.pid"
    code = f"{_IGNORE}; import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    _submit(rq, "stubborn", code)
    worker = _start_worker(rq)
    try:
        _wait_for(pid_file)
        job_id = _jobs(rq)[0]["id"]
        canceller = threading.Thread(target=rq.main, args=(["cancel", job_id],))
        canceller.start()
        deadline = time.time() + 10
        while not _jobs(rq)[0].get("cancelling") and time.time() < deadline:
            time.sleep(0.02)  # the flag is set before the signal; the grace period is 1.5 s
        job = _jobs(rq)[0]
        assert job["state"] == "running" and job["cancelling"] is True
        canceller.join(timeout=10)
        worker.wait(timeout=10)
    finally:
        worker.kill()
    assert _jobs(rq)[0]["state"] == "cancelled"


def test_cancel_leaves_a_finished_job_alone(rq: ModuleType) -> None:
    _submit(rq, "fin", "pass")
    rq.main(["run"])
    rq.main(["cancel", _jobs(rq)[0]["id"]])
    assert _jobs(rq)[0]["state"] == "done"


def test_cancel_does_not_signal_a_reused_pid(rq: ModuleType) -> None:
    """The pid is alive but is a different process (start time differs): not our job's group."""
    bystander = subprocess.Popen(SLEEP, start_new_session=True)
    try:
        _make_running(rq, pid=bystander.pid, pgid=bystander.pid, pid_start="1", worker=_dead_pid())
        rq.main(["cancel", _jobs(rq)[0]["id"]])
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_cancel_of_a_dead_group_just_closes_the_record(rq: ModuleType) -> None:
    _make_running(rq, pid=_dead_pid(), pgid=_dead_pid(), worker=_dead_pid())
    assert rq.main(["cancel", _jobs(rq)[0]["id"]]) in (0, 1)
    assert _jobs(rq)[0]["state"] in ("failed", "cancelled")


# --- usage errors ----------------------------------------------------------------------------


def test_submit_without_a_command_is_a_usage_error(rq: ModuleType) -> None:
    assert rq.main(["submit", "--name", "n", "--item", "i", "--no-worker", "--"]) == 2


def test_env_without_equals_is_a_usage_error(rq: ModuleType) -> None:
    argv = ["submit", "--name", "n", "--item", "i", "--no-worker", "--env", "BAD", "--", "true"]
    assert rq.main(argv) == 2


def test_invalid_slot_count_is_a_usage_error(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RL_QUEUE_SLOTS", "lots")
    assert rq.main(["run"]) == 2


# --- failed writes ---------------------------------------------------------------------------


def _fail_first_write(rq: ModuleType, monkeypatch: pytest.MonkeyPatch, states: tuple[str, ...]):
    real = rq.Queue.write
    failures: list[int] = []

    def write(self: object, job: dict) -> None:
        if job["state"] in states and not failures:
            failures.append(1)
            raise OSError(28, "No space left on device")
        real(self, job)

    monkeypatch.setattr(rq.Queue, "write", write)
    return failures


def test_job_is_not_run_twice_when_the_running_record_cannot_be_written(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "ran.txt"
    code = f"import time; time.sleep(0.3); open({str(marker)!r}, 'a').write('x')"
    _submit(rq, "once", code)
    failures = _fail_first_write(rq, monkeypatch, ("running",))
    assert rq.main(["run"]) == 0
    assert failures == [1]
    assert _jobs(rq)[0]["state"] == "done"
    assert marker.read_text() == "x"


def test_worker_survives_a_failed_write_when_reaping(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submit(rq, "reap", "pass")
    failures = _fail_first_write(rq, monkeypatch, ("done",))
    assert rq.main(["run"]) == 0
    assert failures == [1]
    assert _jobs(rq)[0]["state"] == "done"


def test_failed_write_leaves_no_temp_file_and_old_ones_are_swept(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = rq.Queue(rq.queue_dir())
    _submit(rq, "w", "pass")
    job = queue.jobs()[0]
    with monkeypatch.context() as patch:
        patch.setattr(rq.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("full")))
        with pytest.raises(OSError):
            queue.write(job)
    assert list(queue.jobs_dir.glob("*.tmp*")) == []
    old = queue.jobs_dir / "x.tmp999"
    old.write_text("partial")
    os.utime(old, (1, 1))
    rq.Queue(rq.queue_dir())
    assert not old.exists()


# --- corrupt and vanished records ------------------------------------------------------------


@pytest.mark.parametrize("content", ["{not json", "{}", '{"id": "x", "state": "queued"}'])
def test_unusable_record_is_moved_aside_with_a_note(
    rq: ModuleType, capsys: pytest.CaptureFixture, content: str
) -> None:
    _submit(rq, "good", "pass")
    bad = rq.queue_dir() / "jobs" / "bad.json"
    bad.write_text(content)
    capsys.readouterr()
    assert rq.main(["status"]) == 0
    captured = capsys.readouterr()
    assert "good" in captured.out and "bad.json" in captured.err
    assert not bad.exists() and (rq.queue_dir() / "jobs" / "bad.json.corrupt").exists()


def test_worker_survives_a_record_deleted_while_its_job_runs(rq: ModuleType) -> None:
    _submit(rq, "doomed", "import time; time.sleep(0.4)")
    _submit(rq, "other", "pass")
    worker = _start_worker(rq)
    try:
        deadline = time.time() + 10
        while not any(j["state"] == "running" for j in _jobs(rq)) and time.time() < deadline:
            time.sleep(0.02)
        _remove_record(rq, _jobs(rq)[0]["id"])
        assert worker.wait(timeout=15) == 0
    finally:
        worker.kill()
    assert any(j["name"] == "other" and j["state"] == "done" for j in _jobs(rq))


def test_wait_counts_a_vanished_record_as_a_failure(rq: ModuleType) -> None:
    _submit(rq, "vanish", "import time; time.sleep(0.6)", "v")
    worker = _start_worker(rq)
    job_id = _jobs(rq)[0]["id"]
    threading.Timer(0.3, lambda: _remove_record(rq, job_id)).start()
    try:
        assert _bounded(lambda: rq.main(["wait", "--item", "v"])) == 1
    finally:
        worker.wait(timeout=15)
        worker.kill()


# --- prune -----------------------------------------------------------------------------------


def test_prune_moves_old_finished_records_aside(rq: ModuleType) -> None:
    _submit(rq, "old", "pass")
    _submit(rq, "fresh", "pass")
    _submit(rq, "queued", "pass")
    rq.main(["run"])
    queue = rq.Queue(rq.queue_dir())
    old = next(j for j in queue.jobs() if j["name"] == "old")
    old["end"] = time.time() - 30 * 86400
    queue.write(old)
    _submit(rq, "still-queued", "pass")
    assert rq.main(["prune", "--older-than", "7"]) == 0
    assert {j["name"] for j in _jobs(rq)} == {"fresh", "queued", "still-queued"}
    assert (queue.root / "done" / f"{old['id']}.json").exists()
    assert rq.main(["prune", "--older-than", "0"]) == 0
    assert [j["name"] for j in _jobs(rq)] == ["still-queued"]


# --- round 2: bad logs, record types, submitter environment, starting state, wrapper -------------


def _run_worker_bounded(rq: ModuleType) -> int:
    return _bounded(lambda: rq.main(["run"]))


def _edit(rq: ModuleType, name: str, **fields: object) -> dict:
    return _update(rq, next(j for j in _jobs(rq) if j["name"] == name), **fields)


def _unwritable_log(tmp_path: Path) -> str:
    """A log path whose folder cannot be created: its parent is a regular file."""
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    return str(blocker / "x.log")


def test_job_with_an_unwritable_log_fails_and_does_not_block_the_queue(
    rq: ModuleType, tmp_path: Path
) -> None:
    _submit(rq, "badlog", "pass")
    _submit(rq, "fine", "pass")
    _edit(rq, "badlog", log=_unwritable_log(tmp_path))
    assert _run_worker_bounded(rq) == 0
    states = {j["name"]: j for j in _jobs(rq)}
    assert states["badlog"]["state"] == "failed" and states["badlog"]["error"]
    assert states["fine"]["state"] == "done"


def test_submit_rejects_a_missing_cwd_and_an_uncreatable_log(
    rq: ModuleType, tmp_path: Path
) -> None:
    base = ["submit", "--name", "n", "--item", "i", "--no-worker"]
    assert rq.main([*base, "--cwd", str(tmp_path / "nope"), "--", "true"]) == 2
    assert rq.main([*base, "--log", _unwritable_log(tmp_path), "--", "true"]) == 2
    assert _jobs(rq) == []


def test_auto_started_worker_writes_its_stderr_to_worker_log(rq: ModuleType) -> None:
    queue = rq.Queue(rq.queue_dir())
    (queue.jobs_dir / "junk.json").write_text("{not json")
    rq.real_spawn_worker(queue)
    log = queue.root / "worker.log"
    deadline = time.time() + 10
    while not (log.exists() and "junk.json" in log.read_text()) and time.time() < deadline:
        time.sleep(0.05)
    assert "junk.json" in log.read_text()


@pytest.mark.parametrize(
    "field",
    [
        {"env": []},
        {"env": {"A": 1}},
        {"item": None},
        {"argv": "true"},
        {"state": "weird"},
        {"id": "some-other-id"},
        {"pid": "12"},
        {"name": 5},
    ],
    ids=lambda f: next(iter(f)) + "=" + repr(next(iter(f.values()))),
)
def test_record_with_wrong_types_is_quarantined(
    rq: ModuleType, capsys: pytest.CaptureFixture, field: dict
) -> None:
    _submit(rq, "good", "pass")
    queue = rq.Queue(rq.queue_dir())
    bad = {**queue.jobs()[0], "id": "bad", **field}
    (queue.jobs_dir / "bad.json").write_text(json.dumps(bad))
    capsys.readouterr()
    assert rq.main(["status"]) == 0
    captured = capsys.readouterr()
    assert "good" in captured.out and "bad.json" in captured.err
    assert (queue.jobs_dir / "bad.json.corrupt").exists()
    assert _run_worker_bounded(rq) == 0  # the worker is not killed by it either


def test_each_job_runs_with_its_own_submitters_environment(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "env"
    code = (
        f"import os; open({str(out)!r} + os.environ['TAG'], 'w').write("
        "os.environ['FOO'] + '|' + os.environ['PYTHONPATH'] + '|' + os.environ['OMP_NUM_THREADS'] + '|' + os.environ.get('WORKERONLY', 'absent'))"
    )
    for tag in ("a", "b"):
        monkeypatch.setenv("FOO", f"foo-{tag}")
        monkeypatch.setenv("PYTHONPATH", f"/tree-{tag}")
        monkeypatch.setenv("TAG", tag)
        _submit(rq, tag, code)
    monkeypatch.setenv("FOO", "the-worker")  # the worker's own environment must not leak in
    monkeypatch.setenv("PYTHONPATH", "/worker-tree")
    monkeypatch.setenv("TAG", "worker")
    monkeypatch.setenv("WORKERONLY", "leak")
    assert _run_worker_bounded(rq) == 0
    assert (tmp_path / "enva").read_text() == "foo-a|/tree-a|1|absent"
    assert (tmp_path / "envb").read_text() == "foo-b|/tree-b|1|absent"


def test_starting_record_holds_a_slot_and_is_never_requeued_when_its_worker_died(
    rq: ModuleType,
) -> None:
    queue, job = _make_running(rq, worker=os.getpid(), worker_start=rq.proc_start(os.getpid()))
    job.update(state="starting", start=None)
    queue.write(job)
    assert queue.running_count() == 1
    with queue.locked():
        queue.reclaim_stale()
    assert queue.jobs()[0]["state"] == "starting"  # its worker is alive
    job.update(worker=_dead_pid(), worker_start=None)
    queue.write(job)
    with queue.locked():
        queue.reclaim_stale()
    got = queue.jobs()[0]
    assert got["state"] == "failed" and "lost" in got["error"]


def test_a_job_runs_at_most_once_and_keeps_its_slot_when_the_worker_dies_after_launching_it(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RL_QUEUE_SLOTS", "1")
    marker, second = tmp_path / "ran.txt", tmp_path / "second.txt"
    first_code = (
        "import time; time.sleep(0.8); "
        f"open({str(marker)!r}, 'a').write(str(time.time()) + chr(10))"
    )
    _submit(rq, "once", first_code)
    _submit(rq, "next", f"import time; open({str(second)!r}, 'w').write(str(time.time()))")
    crasher = LOAD_IN_CHILD + (
        "import os\n"
        "real = m.Queue.write\n"
        "def write(self, job):\n"
        "    if job['state'] == 'running': os._exit(9)\n"
        "    real(self, job)\n"
        "m.Queue.write = write\n"
        "m.main(['run'])\n"
    )
    assert subprocess.run([sys.executable, "-c", crasher], env=os.environ.copy()).returncode == 9
    first = _jobs(rq)[0]
    assert first["state"] == "starting"
    pid_file = rq.queue_dir() / "exit" / f"{first['id']}.pid"
    deadline = time.time() + 10
    while not pid_file.exists() and time.time() < deadline:
        time.sleep(0.02)  # the wrapper records itself as its first act
    assert pid_file.exists(), "the wrapper must record its pid, pgid and start time first"
    assert _run_worker_bounded(rq) == 0
    first, nxt = _jobs(rq)
    assert (first["state"], first["exit_code"]) == ("done", 0)  # its real result, not "lost"
    assert nxt["state"] == "done"
    assert len(marker.read_text().splitlines()) == 1  # ran once
    assert float(second.read_text()) >= float(marker.read_text())  # no overlap with the cap of 1


def test_starting_record_without_a_pid_file_is_given_time_to_launch(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue, job = _make_running(rq, worker=_dead_pid())
    job.update(state="starting", start=None, launching=time.time())
    queue.write(job)
    with queue.locked():
        queue.reclaim_stale()
    assert queue.jobs()[0]["state"] == "starting"  # the wrapper may not have started yet
    monkeypatch.setattr(rq, "LAUNCH_GRACE_SECONDS", 0.0)
    with queue.locked():
        queue.reclaim_stale()
    assert queue.jobs()[0]["state"] == "failed"


def _job_with_child(rq: ModuleType, tmp_path: Path, child_code: str = "") -> tuple[Path, Path]:
    pid_file = tmp_path / "child.pid"
    code = (
        f"import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', {child_code!r}"
        f" or 'import time; time.sleep(60)']); open({str(pid_file)!r}, 'w').write(str(c.pid));"
        " c.wait()"
    )
    _submit(rq, "withchild", code)
    return pid_file, tmp_path


def test_killing_the_wrapper_keeps_the_slot_while_the_job_runs(
    rq: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    pid_file, _ = _job_with_child(rq, tmp_path)
    worker = _start_worker(rq)
    child = None
    try:
        child = _wait_for(pid_file)
        job = _jobs(rq)[0]
        _kill(job["pid"])
        time.sleep(0.5)  # several worker passes
        assert _alive(child)
        got = _jobs(rq)[0]
        assert got["state"] == "running" and rq.Queue(rq.queue_dir()).running_count() == 1
        capsys.readouterr()
        rq.main(["status"])
        assert "running(orphan)" in capsys.readouterr().out
        _kill_group(job)
        assert _wait_until(lambda: not _alive(child)), "killing the group kills the child"
        child = None
        assert worker.wait(timeout=15) == 0
    finally:
        worker.kill()
        if child is not None:
            _kill(child)
    final = _jobs(rq)[0]
    # A signal on POSIX; on Windows the wrapper just ends without having written its exit file.
    why = "without its exit file" if WINDOWS else "wrapper killed"
    assert final["state"] == "failed" and why in final["error"]
    assert "job exit unknown" in final["error"]


@needs_posix_signals
def test_wrapper_forwards_sigterm_to_its_child_and_exits_with_it(
    rq: ModuleType, tmp_path: Path
) -> None:
    pid_file = tmp_path / "job.pid"
    code = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    _submit(rq, "plain", code)
    worker = _start_worker(rq)
    try:
        child = _wait_for(pid_file)
        os.kill(_jobs(rq)[0]["pid"], signal.SIGTERM)  # the wrapper only, not the group
        deadline = time.time() + 5
        while _alive(child) and time.time() < deadline:
            time.sleep(0.05)
        assert not _alive(child)
        assert worker.wait(timeout=15) == 0
    finally:
        worker.kill()
    job = _jobs(rq)[0]
    assert job["state"] == "failed" and job["exit_code"] == -signal.SIGTERM


def test_status_shows_pgid_and_starts_a_worker_for_queued_jobs(
    rq: ModuleType, capsys: pytest.CaptureFixture
) -> None:
    _submit(rq, "q", "pass")
    capsys.readouterr()
    assert rq.main(["status"]) == 0
    assert rq.spawned == [1]
    assert "pgid=" in capsys.readouterr().out
    held = rq.try_worker_lock(rq.Queue(rq.queue_dir()))
    assert held is not None
    rq.main(["status"])
    assert rq.spawned == [1]  # a worker holds the lock: none is started
    rq.release_worker_lock(held)


def test_cancel_does_not_mark_a_job_cancelled_while_its_group_survives(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch, live_group: Callable
) -> None:
    monkeypatch.setattr(rq, "term_group", lambda job: None)  # nothing can be killed
    monkeypatch.setattr(rq, "kill_group", lambda job: None)
    monkeypatch.setattr(rq, "KILL_GRACE_SECONDS", 0.2)
    _, job = _make_running(rq, worker=os.getpid(), worker_start=rq.proc_start(os.getpid()))
    sleeper, group = live_group(job["id"])
    _update(rq, job, pid=sleeper.pid, pid_start=rq.proc_start(sleeper.pid), **group)
    assert rq.main(["cancel", job["id"]]) == 1
    job = _jobs(rq)[0]
    assert job["state"] == "running" and job["cancelling"] is True


def test_wait_finds_a_job_that_was_pruned_while_waiting(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submit(rq, "short", "import time; time.sleep(0.2)", "p")
    worker = _start_worker(rq)  # polls every 0.05 s (environment copied now)
    monkeypatch.setenv("RL_QUEUE_POLL", "1.0")  # the waiter looks only once a second
    result: list[int] = []
    waiter = threading.Thread(target=lambda: result.append(rq.main(["wait", "--item", "p"])))
    waiter.daemon = True
    waiter.start()
    try:
        deadline = time.time() + 10
        while _jobs(rq)[0]["state"] != "done" and time.time() < deadline:
            time.sleep(0.05)
        assert rq.main(["prune", "--older-than", "0"]) == 0
        waiter.join(timeout=10)
        assert result == [0]
    finally:
        worker.kill()


def test_orphaned_group_keeps_the_slot_after_both_pid_and_worker_are_gone(
    rq: ModuleType, live_group: Callable
) -> None:
    queue, job = _make_running(rq, pid=_dead_pid(), worker=_dead_pid())
    survivor, group = live_group(job["id"])
    _update(rq, job, **group)
    with queue.locked():
        queue.reclaim_stale()
    assert queue.jobs()[0]["state"] == "running"
    survivor.kill()
    survivor.wait()
    with queue.locked():
        queue.reclaim_stale()
    assert queue.jobs()[0]["state"] == "failed"


# --- round 3: secrets, identity of a group, versions, zombies ---------------------------------


def test_secret_looking_variables_are_not_stored_unless_passed_with_env(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FOO_API_KEY", "key-value")
    monkeypatch.setenv("GH_TOKEN", "token-value")
    monkeypatch.setenv("MY_PASSWORD", "pw")
    monkeypatch.setenv("PLAIN", "kept")
    out = tmp_path / "seen"
    code = (
        f"import os; open({str(out)!r}, 'w').write(' '.join(os.environ.get(k, '-') for k in "
        "('FOO_API_' + 'KEY', 'GH_' + 'TOKEN', 'MY_' + 'PASSWORD', 'PLAIN', 'EXPLICIT_' + 'SECRET')))"
    )
    _submit(rq, "secrets", code, "t", "--env", "EXPLICIT_SECRET=on-purpose")
    record = (rq.queue_dir() / "jobs" / f"{_jobs(rq)[0]['id']}.json").read_text()
    for leaked in ("key-value", "token-value", "FOO_API_KEY", "GH_TOKEN", "MY_PASSWORD"):
        assert leaked not in record
    assert "on-purpose" in record
    assert _run_worker_bounded(rq) == 0
    assert out.read_text() == "- - - kept on-purpose"


def test_explicit_env_may_pass_a_secret_looking_name(rq: ModuleType) -> None:
    _submit(rq, "explicit", "pass", "t", "--env", "GH_TOKEN=abc")
    assert _jobs(rq)[0]["env"]["GH_TOKEN"] == "abc"


@posix_only
def test_record_is_created_private_and_the_queue_directories_are_owner_only(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[tuple[str, int, int]] = []
    real_open = os.open

    def spy(path: str, flags: int, mode: int = 0o777, **kw: object) -> int:
        opened.append((str(path), flags, mode))
        return real_open(path, flags, mode, **kw)

    old_umask = os.umask(0o002)
    try:
        existing = tmp_path / "queue" / "logs"
        existing.mkdir(parents=True)
        existing.chmod(0o775)
        with monkeypatch.context() as patch:
            patch.setattr(rq.os, "open", spy)
            _submit(rq, "private", "pass")
    finally:
        os.umask(old_umask)
    tmps = [o for o in opened if ".tmp" in o[0] and o[0].endswith(tuple("0123456789"))]
    assert tmps and all(mode == 0o600 and flags & os.O_EXCL for _, flags, mode in tmps)
    root = rq.queue_dir()
    for d in (root, root / "jobs", root / "logs", root / "exit", root / "done"):
        assert d.stat().st_mode & 0o777 == 0o700, d
    assert (root / "jobs" / f"{_jobs(rq)[0]['id']}.json").stat().st_mode & 0o777 == 0o600


def test_pid_reused_as_a_group_id_does_not_hold_a_slot(rq: ModuleType) -> None:
    """The job's wrapper is gone; an unrelated process now has that pid, so its group is not ours."""
    bystander = subprocess.Popen(SLEEP, start_new_session=True)
    try:
        queue, _ = _make_running(
            rq, pid=_dead_pid(), pgid=bystander.pid, pid_start="1", worker=_dead_pid()
        )
        with queue.locked():
            queue.reclaim_stale()
        assert queue.jobs()[0]["state"] == "failed"
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


def test_cancel_with_a_live_worker_ignores_a_group_that_is_not_the_jobs(
    rq: ModuleType,
) -> None:
    bystander = subprocess.Popen(SLEEP, start_new_session=True)
    try:
        _make_running(
            rq,
            pid=bystander.pid,
            pgid=bystander.pid,
            pid_start="1",
            worker=os.getpid(),
            worker_start=rq.proc_start(os.getpid()),
        )
        rq.main(["cancel", _jobs(rq)[0]["id"]])
        assert bystander.poll() is None
    finally:
        bystander.kill()
        bystander.wait()


@posix_only
def test_a_group_of_only_zombies_is_not_alive(rq: ModuleType) -> None:
    corpse = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    try:
        deadline = time.time() + 10
        while rq.proc_state(corpse.pid) != "Z" and time.time() < deadline:
            time.sleep(0.02)  # exited, but not reaped by us yet
        assert rq.proc_state(corpse.pid) == "Z"
        assert not rq.group_alive({"id": "z", "pgid": corpse.pid})
    finally:
        corpse.wait()


def test_record_with_an_unknown_version_is_skipped_not_quarantined(
    rq: ModuleType, capsys: pytest.CaptureFixture
) -> None:
    _submit(rq, "now", "pass")
    queue = rq.Queue(rq.queue_dir())
    assert queue.jobs()[0]["v"] == 1
    future = {**queue.jobs()[0], "id": "future", "v": 2, "name": "from-the-future"}
    path = queue.jobs_dir / "future.json"
    path.write_text(json.dumps(future))
    capsys.readouterr()
    assert rq.main(["status"]) == 0
    captured = capsys.readouterr()
    assert "from-the-future" not in captured.out and "now" in captured.out
    assert "version" in captured.err
    assert path.exists() and not (queue.jobs_dir / "future.json.corrupt").exists()


@pytest.mark.parametrize(
    "field",
    [
        {"argv": ["true", "a\x00b"]},
        {"env": {"A=B": "1"}},
        {"env": {"A": "x\x00y"}},
        {"env": {"": "1"}},
    ],
    ids=["nul-in-argv", "equals-in-key", "nul-in-value", "empty-key"],
)
def test_record_that_cannot_be_launched_is_quarantined(rq: ModuleType, field: dict) -> None:
    _submit(rq, "good", "pass")
    queue = rq.Queue(rq.queue_dir())
    bad = {**queue.jobs()[0], "id": "bad", **field}
    (queue.jobs_dir / "bad.json").write_text(json.dumps(bad))
    assert [j["name"] for j in queue.jobs()] == ["good"]
    assert (queue.jobs_dir / "bad.json.corrupt").exists()


def test_launch_errors_other_than_oserror_fail_the_job(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submit(rq, "boom", "pass")
    _submit(rq, "fine", "pass")
    real = subprocess.Popen

    def popen(cmd: list[str], *a: object, **kw: object):
        if "boom" in str(kw.get("env", {})) or kw.get("cwd") == "RAISE":
            raise ValueError("embedded null byte")
        return real(cmd, *a, **kw)

    _edit(rq, "boom", cwd="RAISE")
    monkeypatch.setattr(rq.subprocess, "Popen", popen)
    assert _run_worker_bounded(rq) == 0
    states = {j["name"]: j["state"] for j in _jobs(rq)}
    assert states == {"boom": "failed", "fine": "done"}


# --- round 4: Windows, the lock, reads and writes that meet a busy file -------------------------


def test_the_queue_lock_excludes_another_process_and_is_freed_when_it_dies(
    rq: ModuleType,
) -> None:
    holder_code = (
        LOAD_IN_CHILD
        + "import time\nq = m.Queue(m.queue_dir())\n"
        + "with q.locked():\n    print('held', flush=True)\n    time.sleep(60)\n"
    )
    holder = subprocess.Popen(
        [BASE_PYTHON, "-c", holder_code], stdout=subprocess.PIPE, text=True, env=os.environ.copy()
    )
    got = threading.Event()

    def take() -> None:
        with rq.Queue(rq.queue_dir()).locked():
            got.set()

    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        threading.Thread(target=take, daemon=True).start()
        assert not got.wait(0.5), "the queue lock must exclude another process"
        holder.kill()
        holder.wait()
        assert got.wait(10), "the lock must be freed when its holder dies"
    finally:
        holder.kill()
        holder.wait()


def test_concurrent_reads_and_writes_lose_and_quarantine_nothing(
    rq: ModuleType, tmp_path: Path
) -> None:
    """A second process runs ``status`` while this one rewrites every record as a worker does.

    On Windows a file being replaced cannot be opened and a file held open cannot be replaced;
    readers and writers that share the lock never meet, and a stray hold is retried.
    """
    for i in range(3):
        _submit(rq, f"r{i}", "pass")
    for job in _jobs(rq):
        _update(rq, job, state="done", end=time.time())  # nothing queued: no worker is started
    reader_code = LOAD_IN_CHILD + (
        "import contextlib, io, time\n"
        "counts = []\n"
        "end = time.time() + 2.0\n"
        "while time.time() < end:\n"
        "    out = io.StringIO()\n"
        "    with contextlib.redirect_stdout(out):\n"
        "        assert m.main(['status']) == 0\n"
        "    counts.append(len(out.getvalue().splitlines()))\n"
        "print(' '.join(map(str, counts)))\n"
    )
    reader = subprocess.Popen(
        [BASE_PYTHON, "-c", reader_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )
    queue = rq.Queue(rq.queue_dir())
    rewrites = 0
    while reader.poll() is None:
        with queue.locked():
            for job in queue.jobs():
                queue.write(job)
                rewrites += 1
    out, err = reader.communicate(timeout=30)
    counts = [int(c) for c in out.split()]
    assert reader.returncode == 0, err
    assert counts and set(counts) == {3}, f"status lost records: {counts}"
    assert "unusable" not in err and "skipped" not in err, err
    assert list(queue.jobs_dir.glob("*.corrupt")) == []
    assert len(_jobs(rq)) == 3 and rewrites > 3


def _refuse_reads(monkeypatch: pytest.MonkeyPatch, path: Path, times: int) -> list[int]:
    """Make ``path.read_text`` raise PermissionError ``times`` times, as a busy file does."""
    real = Path.read_text
    refused: list[int] = []

    def read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self == path and len(refused) < times:
            refused.append(1)
            raise PermissionError(13, "The process cannot access the file", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    return refused


@windows_only
def test_a_record_that_is_busy_for_a_moment_is_read_on_a_retry(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submit(rq, "busy", "pass")
    queue = rq.Queue(rq.queue_dir())
    record = queue.jobs_dir / f"{queue.jobs()[0]['id']}.json"
    refused = _refuse_reads(monkeypatch, record, 2)
    assert [j["name"] for j in queue.jobs()] == ["busy"]
    assert refused == [1, 1]


def test_an_unreadable_record_is_skipped_on_windows_and_quarantined_on_posix(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """On Windows a PermissionError is a file another process holds: retried, then skipped this
    time. On POSIX it is a record nobody can read, moved aside as before (no retries there)."""
    _submit(rq, "busy", "pass")
    _submit(rq, "free", "pass")
    queue = rq.Queue(rq.queue_dir())
    record = queue.jobs_dir / f"{queue.jobs()[0]['id']}.json"
    refused = _refuse_reads(monkeypatch, record, 10**6)
    capsys.readouterr()
    assert [j["name"] for j in queue.jobs()] == ["free"]
    assert record.name in capsys.readouterr().err
    corrupt = record.with_name(record.name + ".corrupt")
    if WINDOWS:
        assert len(refused) > 1, "a busy record should be retried"
        assert record.exists() and not corrupt.exists()
    else:
        assert refused == [1], "POSIX does not retry"
        assert corrupt.exists() and not record.exists()


@windows_only
def test_write_and_prune_retry_a_replace_that_is_refused_for_a_moment(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _submit(rq, "fin", "pass")
    real = os.replace
    refused: list[int] = []

    def replace(src: object, dst: object) -> None:
        if len(refused) % 3 < 2:  # refuse twice, then let one through, and again
            refused.append(1)
            raise PermissionError(13, "Access is denied", str(dst))
        refused.append(0)
        real(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(rq.os, "replace", replace)
        _update(rq, _jobs(rq)[0], state="done", end=0.0)
        assert rq.main(["prune", "--older-than", "1"]) == 0
    assert refused == [1, 1, 0, 1, 1, 0]
    assert _jobs(rq) == []
    assert len(list((rq.queue_dir() / "done").glob("*.json"))) == 1


def test_job_output_goes_to_its_log(rq: ModuleType) -> None:
    _submit(rq, "talk", "import sys; print('to-stdout'); print('to-stderr', file=sys.stderr)")
    assert _run_worker_bounded(rq) == 0
    log = Path(_jobs(rq)[0]["log"]).read_text()
    assert "to-stdout" in log and "to-stderr" in log


def test_the_recorded_pid_is_the_wrapper_itself(rq: ModuleType) -> None:
    """On Windows a venv's python.exe is a launcher; the queue must record the real wrapper,
    the process that wrote exit/<id>.pid, or liveness and cancel look at the wrong process."""
    _submit(rq, "who", "pass")
    assert _run_worker_bounded(rq) == 0
    job = _jobs(rq)[0]
    pidfile = json.loads((rq.queue_dir() / "exit" / f"{job['id']}.pid").read_text())
    assert job["pid"] == pidfile["pid"]


def test_the_slot_is_held_while_a_child_outlives_its_worker_and_wrapper(
    rq: ModuleType, tmp_path: Path
) -> None:
    pid_file, _ = _job_with_child(rq, tmp_path)
    worker = _start_worker(rq)
    child = None
    try:
        child = _wait_for(pid_file)
        job = _jobs(rq)[0]
        worker.kill()
        worker.wait()
        _kill(job["pid"])
        assert _wait_until(lambda: not _alive(job["pid"])), "the wrapper should be dead"
        assert _alive(child)
        assert rq.main(["status"]) == 0
        got = _jobs(rq)[0]
        assert got["state"] == "running", "a live child must keep the job's slot"
        assert rq.Queue(rq.queue_dir()).running_count() == 1
        _kill_group(job)
        assert _wait_until(lambda: not _alive(child)), "killing the group kills the child"
        child = None
        assert rq.main(["status"]) == 0
        assert _jobs(rq)[0]["state"] == "failed"
    finally:
        worker.kill()
        if child is not None:
            _kill(child)


def test_cancel_right_after_the_job_starts_stops_it(rq: ModuleType, tmp_path: Path) -> None:
    """The job is in its group before its record says ``running``, so a cancel that comes at
    once still reaches it (on Windows the wrapper joins its Job Object only as it starts).
    The job waits for a file nobody creates, so it can only end by being killed."""
    go = tmp_path / "never"
    _submit(
        rq, "quick", f"import os, time\nwhile not os.path.exists({str(go)!r}): time.sleep(0.05)"
    )
    worker = _start_worker(rq)
    job = None
    stopped = False
    try:
        assert _wait_until(lambda: _jobs(rq)[0]["state"] != "queued", 10)
        job = _jobs(rq)[0]
        assert rq.main(["cancel", job["id"]]) == 0
        assert not _alive(job["pid"]), "cancel must have killed the wrapper"
        stopped = True
        assert worker.wait(timeout=15) == 0
    finally:
        worker.kill()
        if job is not None and not stopped:  # cancel missed it: the wrapper first, then its group
            _kill(job["pid"])
            with contextlib.suppress(OSError, AssertionError):
                _kill_group(job)
    assert _jobs(rq)[0]["state"] == "cancelled"


@windows_only
def test_cancel_waits_for_the_wrapper_after_its_job_object_reads_empty(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process leaves its Job Object's active count as it starts to exit, before its handle
    is signalled, so a group that reads empty can still hold a live wrapper. Here the count
    always reads 0 (the worst case of that gap): cancel must still stop the wrapper and wait
    for it before it marks the job cancelled. The job can only end by being killed."""
    go = tmp_path / "never"
    _submit(rq, "held", f"import os, time\nwhile not os.path.exists({str(go)!r}): time.sleep(0.05)")
    worker = _start_worker(rq)
    job = None
    stopped = False
    try:
        assert _wait_until(lambda: _jobs(rq)[0]["state"] == "running", 10)
        job = _jobs(rq)[0]
        assert _alive(job["pid"]), "the wrapper should be running before the cancel"
        monkeypatch.setattr(rq, "_active_processes", lambda job: 0)
        assert rq.main(["cancel", job["id"]]) == 0
        assert not _alive(job["pid"]), (
            "cancel reported the job gone while its wrapper was still alive"
        )
        stopped = True
        assert _jobs(rq)[0]["state"] == "cancelled"
        assert worker.wait(timeout=15) == 0
    finally:
        worker.kill()
        if job is not None and not stopped:  # cancel missed it: the wrapper first, then its group
            _kill(job["pid"])
            with contextlib.suppress(OSError, AssertionError):
                _kill_group(job)


@windows_only
def test_an_empty_group_counts_its_wrapper_only_by_pid_and_start_time(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the Job Object empty, the wrapper holds the group only while it is the job's own
    process: a record with no start time cannot tell it from a reused pid, so it does not."""
    monkeypatch.setattr(rq, "_active_processes", lambda job: 0)
    pid = os.getpid()
    assert rq.group_alive({"id": "j", "pid": pid, "pid_start": rq.proc_start(pid)})
    assert not rq.group_alive({"id": "j", "pid": pid, "pid_start": None})
    assert not rq.group_alive({"id": "j", "pid": pid, "pid_start": "not its start"})


@windows_only
@pytest.mark.parametrize("interpreter", ["base", "venv launcher"])
def test_a_child_that_asks_to_break_away_stays_in_the_group(
    rq: ModuleType, tmp_path: Path, interpreter: str
) -> None:
    """Directly in the job's Job Object, CREATE_BREAKAWAY_FROM_JOB is refused; behind a venv
    launcher it leaves only the launcher's own nested job and stays in the queue's."""
    out = tmp_path / "out"
    code = (
        "import subprocess, sys\n"
        "try:\n"
        f"    c = subprocess.Popen({[BASE_PYTHON, '-c', SLEEP_CODE]!r},"
        f" creationflags={CREATE_BREAKAWAY_FROM_JOB})\n"
        "    result = str(c.pid)\n"
        "except OSError:\n"
        "    result = 'refused'\n"
        f"open({str(out)!r} + '.tmp', 'w').write(result)\n"
        "import os, time\n"
        f"os.replace({str(out)!r} + '.tmp', {str(out)!r}); time.sleep(60)\n"
    )
    python = BASE_PYTHON if interpreter == "base" else sys.executable
    argv = ["submit", "--name", "escape", "--item", "t", "--no-worker", "--", python, "-c", code]
    assert rq.main(argv) == 0
    worker = _start_worker(rq)
    escaped = None
    try:
        assert _wait_until(out.exists), "the job should have started"
        result = out.read_text()
        job_id = _jobs(rq)[0]["id"]
        if interpreter == "base":
            assert result == "refused", "a process in the job may not break away from it"
        elif result != "refused":
            escaped = int(result)
            assert _in_job(escaped, job_id), "a breakaway child must stay in the group"
        assert rq.main(["cancel", job_id]) == 0
        if escaped is not None:
            assert not _alive(escaped), "cancel must kill it with the rest of the group"
            escaped = None
        assert worker.wait(timeout=15) == 0
    finally:
        worker.kill()
        if escaped is not None:
            _kill(escaped)


@windows_only
def test_a_record_from_another_logon_session_is_neither_reclaimed_nor_cancelled(
    rq: ModuleType, capsys: pytest.CaptureFixture
) -> None:
    """Job Objects are named per logon session, so another session cannot see the group."""
    queue, job = _make_running(rq, pid=_dead_pid(), worker=_dead_pid(), session=rq.session_id() + 1)
    with queue.locked():
        queue.reclaim_stale()
    assert _jobs(rq)[0]["state"] == "running"
    capsys.readouterr()
    assert rq.main(["cancel", job["id"]]) == 1
    assert "session" in capsys.readouterr().err
    got = _jobs(rq)[0]
    assert got["state"] == "running" and not got.get("cancelling")
    _update(rq, got, session=rq.session_id())  # its own session closes it
    with queue.locked():
        queue.reclaim_stale()
    assert _jobs(rq)[0]["state"] == "failed"


@windows_only
def test_a_worker_that_may_not_leave_its_job_starts_anyway_with_a_warning(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def popen(cmd: list[str], *args: object, **kwargs: object) -> object:
        flags = int(kwargs.get("creationflags", 0))
        calls.append(flags)
        if flags & CREATE_BREAKAWAY_FROM_JOB:
            raise PermissionError(5, "Access is denied")
        return object()

    monkeypatch.setattr(rq.subprocess, "Popen", popen)
    queue = rq.Queue(rq.queue_dir())
    rq.real_spawn_worker(queue)
    assert len(calls) == 2
    assert calls[0] & CREATE_BREAKAWAY_FROM_JOB and not calls[1] & CREATE_BREAKAWAY_FROM_JOB
    assert "breakaway" in (queue.root / "worker.log").read_text().lower()


def test_every_command_reads_the_records_under_the_lock(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows a record being replaced cannot be opened, so readers take the lock that every
    writer holds (a stray hold by antivirus is retried; see the busy-record tests)."""
    depth: list[int] = []
    unlocked: list[str] = []
    real_locked, real_jobs = rq.Queue.locked, rq.Queue.jobs

    @contextlib.contextmanager
    def locked(self: object) -> Iterator[None]:
        with real_locked(self):
            depth.append(1)
            try:
                yield
            finally:
                depth.pop()

    def jobs(self: object) -> list[dict]:
        if not depth:
            unlocked.append(traceback.extract_stack(limit=3)[0].name)
        return real_jobs(self)

    monkeypatch.setattr(rq.Queue, "locked", locked)
    monkeypatch.setattr(rq.Queue, "jobs", jobs)
    _submit(rq, "a", "pass", "x")
    _submit(rq, "b", "pass", "y")
    assert rq.main(["status"]) == 0
    assert rq.main(["cancel", "--item", "x"]) == 0
    assert _bounded(lambda: rq.main(["wait", "--item", "x"])) == 1  # cancelled
    assert rq.main(["run"]) == 0
    assert _bounded(lambda: rq.main(["wait", "--item", "y"])) == 0
    assert rq.main(["prune", "--older-than", "0"]) == 0
    assert unlocked == [], f"records read without the lock in {unlocked}"


def test_a_wrapper_joins_its_group_itself_when_its_worker_died_before_grouping_it(
    rq: ModuleType, tmp_path: Path
) -> None:
    pid_file, _ = _job_with_child(rq, tmp_path)
    crasher = LOAD_IN_CHILD + (
        "import os\n"
        "def join_group(group, pid):\n"
        "    os._exit(9)  # the worker dies right after launching the wrapper\n"
        "m.join_group = join_group\n"
        "m.main(['run'])\n"
    )
    assert subprocess.run([BASE_PYTHON, "-c", crasher], env=os.environ.copy()).returncode == 9
    child = None
    try:
        child = _wait_for(pid_file)
        assert rq.main(["status"]) == 0  # adopts the record from the wrapper's pid file
        job = _jobs(rq)[0]
        assert job["state"] == "running"
        assert rq.main(["cancel", job["id"]]) == 0
        assert _wait_until(lambda: not _alive(child)), "the job's child must be in its group"
        child = None
    finally:
        if child is not None:
            _kill(child)
    assert _jobs(rq)[0]["state"] == "cancelled"


def test_a_wrapper_that_ends_before_the_worker_groups_it_runs_once(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wrapper joins its group itself before starting anything, so one that has already ended
    when the worker groups it (a fast job) is done, not a grouping failure to run again."""
    marker = tmp_path / "ran.txt"
    _submit(rq, "fast", f"open({str(marker)!r}, 'a').write('x')")
    real = subprocess.Popen
    waited: list[int] = []

    def popen(cmd: list[str], *args: object, **kwargs: object) -> subprocess.Popen:
        proc = real(cmd, *args, **kwargs)
        if _is_wrapper(cmd) and not waited:
            waited.append(proc.wait())  # the wrapper has ended before the worker goes on
        return proc

    monkeypatch.setattr(rq.subprocess, "Popen", popen)
    assert _run_worker_bounded(rq) == 0
    assert waited == [0]
    job = _jobs(rq)[0]
    assert (job["state"], job["exit_code"]) == ("done", 0), job.get("error")
    assert marker.read_text() == "x", "the job must have run exactly once"


def test_a_wrapper_that_ends_without_its_exit_file_fails_the_job_once(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrapper that dies before recording the job's exit (here one that just exits 3, before
    the worker even groups it, so it never joined) leaves its own exit code and says the job's
    is unknown, on every platform; the job is not run again."""
    _submit(rq, "lost", "pass")
    real = subprocess.Popen
    ended: list[int] = []

    def popen(cmd: list[str], *args: object, **kwargs: object) -> subprocess.Popen:
        if _is_wrapper(cmd) and not ended:
            proc = real([sys.executable, "-c", "raise SystemExit(3)"], *args, **kwargs)
            ended.append(proc.wait())
            return proc
        return real(cmd, *args, **kwargs)

    monkeypatch.setattr(rq.subprocess, "Popen", popen)
    assert _run_worker_bounded(rq) == 0
    job = _jobs(rq)[0]
    assert ended == [3]
    assert (job["state"], job["exit_code"]) == ("failed", 3), job.get("error")
    assert "without its exit file" in job["error"] and "job exit unknown" in job["error"]


def test_the_wrapper_gets_a_session_or_console_of_its_own(
    rq: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POSIX: a new session (its own process group). Windows: a console with no window, so the
    user's Ctrl+C does not reach it and a detached worker opens no window."""
    _submit(rq, "own", "pass")
    real = subprocess.Popen
    launches: list[dict] = []

    def popen(cmd: list[str], *args: object, **kwargs: object) -> subprocess.Popen:
        if _is_wrapper(cmd):
            launches.append(kwargs)
        return real(cmd, *args, **kwargs)

    monkeypatch.setattr(rq.subprocess, "Popen", popen)
    assert _run_worker_bounded(rq) == 0
    (options,) = launches
    if WINDOWS:
        assert options.get("creationflags", 0) & CREATE_NO_WINDOW
    else:
        assert options.get("start_new_session") is True


def test_a_job_that_cannot_be_put_in_its_group_is_stopped_and_never_run_again(
    rq: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wrapper may already have started the job, so it is not re-queued: at most once."""
    marker = tmp_path / "ran.txt"
    _submit(rq, "ungrouped", f"import time; time.sleep(0.5); open({str(marker)!r}, 'a').write('x')")
    refused: list[int] = []

    def join_group(group: object, pid: int) -> None:
        if not refused:
            refused.append(pid)
            raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(rq, "join_group", join_group)
    assert _run_worker_bounded(rq) == 0
    job = _jobs(rq)[0]
    assert job["state"] == "failed" and "group" in job["error"]
    assert not _alive(refused[0]), "the wrapper must have been stopped"
    time.sleep(0.7)
    assert not marker.exists(), "the job must not have run, now or later"

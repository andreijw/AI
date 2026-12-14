"""JsonLineProcess: a child process that answers one JSON line with one JSON line."""

import contextlib
import gc
import math
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest

from rl_core.environments import (
    JsonLineProcess,
    LineFormatError,
    LineProcessError,
    ProcessExitedError,
    ProcessTimeoutError,
)

CHILD = str(Path(__file__).with_name("line_child.py"))
posix_only = pytest.mark.skipif(os.name != "posix", reason="process groups and fork are POSIX's")


def reader_threads():
    return [t for t in threading.enumerate() if t.name.startswith("line-process")]


@pytest.fixture(autouse=True)
def no_thread_outlives_a_test():
    """A reader thread left running would make a later test that forks unsafe (tests/conftest.py)."""
    yield
    assert reader_threads() == []


@pytest.fixture
def make():
    """Builds processes (not started) and closes them all afterwards."""
    made = []

    def build(start="hello", *args, **kwargs):
        kwargs = {"prefix": "@line ", "start_timeout": 20.0, "reply_timeout": 20.0, **kwargs}
        made.append(JsonLineProcess([sys.executable, CHILD, start, *args], **kwargs))
        return made[-1]

    yield build
    for process in made:
        process.close()


def gone(pid, seconds=5.0):
    """Whether process ``pid`` ends within ``seconds`` (a zombie waiting for init counts as gone)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        with contextlib.suppress(OSError):  # no /proc here, or the process went just now
            stat = Path(f"/proc/{pid}/stat").read_text()
            if stat.rpartition(")")[2].split()[0] == "Z":
                return True
        time.sleep(0.02)
    return False


# --- Asking and answering -----------------------------------------------------------------------


def test_start_returns_the_first_line_and_request_the_answer(make):
    process = make()
    assert not process.running
    assert isinstance(process.start()["hello"], int)
    assert process.running
    assert process.request({"do": "echo", "value": [1, 2.5, None, "é\n"]}) == {
        "echo": [1, 2.5, None, "é\n"]
    }


def test_lines_without_the_prefix_are_dropped(make):
    process = make()
    process.start()
    assert process.request({"do": "noise"}) == {"echo": "after noise"}


def test_a_child_that_floods_both_streams_never_blocks(make):
    process = make()
    process.start()
    assert process.request({"do": "chatter"}) == {"reply": "still here"}


def test_a_request_longer_than_a_pipe_holds_is_answered(make):
    process = make()
    process.start()
    value = "x" * 300_000
    assert process.request({"do": "echo", "value": value}) == {"echo": value}


def test_asking_before_start_or_after_close_is_refused(make):
    process = make()
    with pytest.raises(RuntimeError, match="start"):
        process.request({"do": "echo", "value": 1})
    process.start()
    process.close()
    with pytest.raises(RuntimeError, match="start"):
        process.request({"do": "echo", "value": 1})


def test_starting_twice_is_refused_and_leaves_the_first_running(make):
    process = make()
    process.start()
    with pytest.raises(RuntimeError, match="already"):
        process.start()
    assert process.request({"do": "echo", "value": 1}) == {"echo": 1}


@pytest.mark.parametrize(
    "message",
    [{"value": math.nan}, {"value": np.int64(1)}],
    ids=["nan", "numpy"],
)
def test_a_message_that_cannot_be_sent_is_refused_before_anything_is_written(make, message):
    process = make()
    process.start()
    with pytest.raises((TypeError, ValueError)):
        process.request({"do": "echo", **message})
    assert process.request({"do": "echo", "value": 1}) == {"echo": 1}


# --- Failures -----------------------------------------------------------------------------------


def test_a_command_that_does_not_exist_names_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="no-such-program"):
        JsonLineProcess([str(tmp_path / "no-such-program")]).start()


def test_a_child_that_exits_at_the_start_reports_its_code_and_stderr(make):
    process = make("refuse")
    with pytest.raises(ProcessExitedError, match=r"code 3(?s:.*)no such arena"):
        process.start()
    assert not process.running


def test_a_child_that_never_speaks_is_killed_at_the_start_timeout(make):
    process = make("silent", start_timeout=0.3)
    began = time.monotonic()
    with pytest.raises(ProcessTimeoutError, match=r"0\.3 s"):
        process.start()
    assert time.monotonic() - began < 5.0
    assert not process.running


def test_a_child_that_dies_during_a_request_reports_its_code_and_stderr(make):
    process = make()
    process.start()
    with pytest.raises(ProcessExitedError, match=r"code 7(?s:.*)segment violation"):
        process.request({"do": "exit", "code": 7, "stderr": "segment violation\n"})


def test_an_answer_written_just_before_the_child_dies_is_returned(make):
    process = make()
    process.start()
    assert process.request({"do": "exit", "code": 0, "last words": {"bye": 1}}) == {"bye": 1}
    with pytest.raises(ProcessExitedError):
        process.request({"do": "echo", "value": 1})


def test_a_hung_child_is_killed_at_the_reply_timeout(make):
    process = make(reply_timeout=0.3)
    pid = process.start()["hello"]
    with pytest.raises(ProcessTimeoutError, match=r"0\.3 s(?s:.*)was killed"):
        process.request({"do": "hang"})
    assert not process.running
    if os.name == "posix":
        assert gone(pid)


def test_a_request_to_a_child_that_never_reads_ends_at_the_timeout(make):
    """It is longer than the pipe holds, so writing it would block for ever."""
    process = make("deaf", reply_timeout=0.5)
    process.start()
    began = time.monotonic()
    with pytest.raises(ProcessTimeoutError):
        process.request({"do": "echo", "value": "x" * 300_000})
    assert time.monotonic() - began < 5.0


def test_a_late_reply_never_answers_the_next_request(make):
    process = make(reply_timeout=0.3)
    process.start()
    with pytest.raises(ProcessTimeoutError):
        process.request({"do": "late", "seconds": 0.5})
    with pytest.raises(RuntimeError, match="start"):
        process.request({"do": "echo", "value": 1})
    assert "hello" in process.start()  # a new child, with nothing of the old one's


@pytest.fixture
def ctrl_c_raises():
    """SIGINT raises KeyboardInterrupt, also where pytest was started with it ignored (a shell's
    background job)."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


@posix_only
@pytest.mark.usefixtures("ctrl_c_raises")
def test_ctrl_c_while_waiting_ends_the_child(make):
    process = make()
    pid = process.start()["hello"]
    ctrl_c = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
    with pytest.raises(KeyboardInterrupt):
        ctrl_c.start()
        process.request({"do": "hang"})
    ctrl_c.join()
    assert not process.running
    assert gone(pid)


@posix_only
@pytest.mark.usefixtures("ctrl_c_raises")
def test_ctrl_c_while_closing_still_ends_the_child(monkeypatch):
    """Once: its process group's id is free afterwards, and could be another program's by the time
    the object is dropped."""
    killed = []
    killpg = os.killpg

    def record(group, number):
        killed.append(group)
        killpg(group, number)

    monkeypatch.setattr(os, "killpg", record)
    process = JsonLineProcess([sys.executable, CHILD, "deaf"], prefix="@line ", close_timeout=20.0)
    pid = process.start()["hello"]
    ctrl_c = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
    with pytest.raises(KeyboardInterrupt):
        ctrl_c.start()
        process.close()
    ctrl_c.join()
    assert not process.running
    assert gone(pid)
    del process
    gc.collect()
    assert killed == [pid]


@posix_only
def test_a_child_whose_threads_cannot_start_is_killed(make, monkeypatch):
    started = []
    popen = subprocess.Popen

    def record(*args, **kwargs):
        started.append(popen(*args, **kwargs))
        return started[-1]

    def start_one(thread):  # the first, which waits for a request, and no more
        if reader_threads():
            raise RuntimeError("can't start new thread")
        start(thread)

    start = threading.Thread.start

    process = make("deaf")
    monkeypatch.setattr(subprocess, "Popen", record)
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", start_one)
        with pytest.raises(RuntimeError, match="new thread"):
            process.start()
    assert not process.running
    assert gone(started[0].pid)


@pytest.mark.parametrize(
    "text",
    [
        "@line not json\n",
        "@line [1, 2]\n",
        '@line {"x": NaN}\n',
        '@line {"x": 1e999}\n',
        "@line \xff\n",
        "@line " + "[" * 200_000 + "\n",
    ],
    ids=["not json", "not an object", "NaN", "overflow", "not UTF-8", "too deep"],
)
def test_a_line_that_is_not_a_json_object_is_an_error(make, text):
    process = make()
    process.start()
    with pytest.raises(LineFormatError):
        process.request({"do": "raw", "text": text})
    assert not process.running


def test_a_line_cut_by_the_childs_death_is_not_an_answer(make):
    """A cut line can still be valid JSON: 12 of 123 would be a wrong number, not an error."""
    process = make()
    process.start()
    process.request({"do": "raw", "text": '@line {"ok": 1}\n@line {"cut": 1}'})
    with pytest.raises(ProcessExitedError):
        process.request({"do": "exit", "code": 0})


def test_a_line_nobody_asked_for_is_an_error(make):
    process = make()
    process.start()
    both = '@line {"reply": 1}\n@line {"reply": 2}\n'  # one write, so the reader gets them together
    assert process.request({"do": "raw", "text": both}) == {"reply": 1}
    time.sleep(0.5)
    with pytest.raises(LineFormatError, match="asked"):
        process.request({"do": "echo", "value": 1})


def test_the_error_shows_the_childs_last_output_cut_to_a_readable_length(make):
    process = make()
    process.start()
    process.request(
        {"do": "raw", "text": "engine gave up\n" + "y" * 100_000 + '\n@line {"a": 1}\n'}
    )
    with pytest.raises(ProcessExitedError, match="engine gave up") as caught:
        process.request({"do": "exit", "code": 1, "stderr": "z" * 100_000})
    assert len(str(caught.value)) < 20_000


def test_a_child_that_answers_without_reading_is_an_error(make):
    """Its answers are not to what it was asked; the first request fills the pipe, so the next stay
    unsent."""
    process = make("deaf talker")
    process.start()
    with pytest.raises(LineFormatError, match="without reading"):
        for _ in range(4):
            process.request({"value": "x" * 300_000})


def test_every_failure_is_a_line_process_error():
    for error in (LineFormatError, ProcessExitedError, ProcessTimeoutError):
        assert issubclass(error, LineProcessError)


# --- Closing ------------------------------------------------------------------------------------


def test_close_sends_the_close_message_and_waits(make, tmp_path):
    marker = tmp_path / "marker"
    process = make("hello", str(marker), close_message={"do": "close"})
    process.start()
    process.close()
    assert marker.read_text() == "closed politely"
    assert not process.running
    process.close()  # again: nothing to do


def test_close_without_a_message_ends_the_childs_input(make):
    process = make(close_timeout=20.0)
    process.start()
    began = time.monotonic()
    process.close()
    assert time.monotonic() - began < 10.0, "the end of its input should end it, not the timeout"


def test_a_child_that_ignores_close_is_killed(make):
    process = make("deaf", close_message={"do": "close"}, close_timeout=0.3)
    pid = process.start()["hello"]
    process.close()
    assert not process.running
    if os.name == "posix":
        assert gone(pid)


def test_the_context_manager_starts_and_closes(make):
    with make() as process:
        assert process.request({"do": "echo", "value": 1}) == {"echo": 1}
    assert not process.running


@posix_only
@pytest.mark.parametrize("ending", ["close", "exit", "hang"])
def test_no_ending_leaves_a_grandchild(make, ending):
    process = make(reply_timeout=3.0)
    process.start()
    grandchild = process.request({"do": "grandchild"})["pid"]
    if ending == "close":
        process.close()
    else:
        expected = ProcessExitedError if ending == "exit" else ProcessTimeoutError
        with pytest.raises(expected):
            process.request({"do": ending, "code": 1})
    assert gone(grandchild)


@posix_only
def test_a_dead_child_is_noticed_while_a_grandchild_holds_its_output(make):
    process = make(reply_timeout=60.0)
    process.start()
    process.request({"do": "grandchild"})
    began = time.monotonic()
    with pytest.raises(ProcessExitedError, match="code 5"):
        process.request({"do": "exit", "code": 5})
    assert time.monotonic() - began < 10.0


def test_the_exit_code_is_the_childs_own_when_its_output_ends_first(make):
    """A program closes its output a moment before it exits: killing it then would report the kill."""
    process = make()
    process.start()
    with pytest.raises(ProcessExitedError, match="code 4"):
        process.request({"do": "close output", "seconds": 0.2, "code": 4})


@posix_only
def test_a_grandchild_in_its_own_session_does_not_hold_up_close(make):
    """It survives and holds the output open, so the reader threads cannot end while it lives."""
    process = make()
    process.start()
    helper = process.request({"do": "grandchild", "own session": True})["pid"]
    try:
        began = time.monotonic()
        process.close()
        assert time.monotonic() - began < 5.0
    finally:
        os.kill(helper, signal.SIGKILL)
        for thread in reader_threads():
            thread.join(5.0)


@posix_only
def test_a_process_that_is_dropped_is_killed(make):
    process = JsonLineProcess([sys.executable, CHILD, "deaf"], prefix="@line ")
    pid = process.start()["hello"]
    dropped = weakref.ref(process)
    del process
    gc.collect()
    assert dropped() is None, "the reader thread must not keep it alive"
    assert gone(pid)


@posix_only
def test_the_child_dies_with_an_interpreter_that_never_closed_it():
    code = (
        "import sys\n"
        "from rl_core.environments import JsonLineProcess\n"
        f"process = JsonLineProcess([sys.executable, {CHILD!r}, 'deaf'], prefix='@line ')\n"
        "print(process.start()['hello'])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True
    )
    assert gone(int(done.stdout))


@posix_only
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_copy_neither_uses_nor_ends_the_child(make):
    process = make()
    process.start()

    def refused_and_closes():
        with pytest.raises(RuntimeError, match="forked"):
            process.request({"do": "echo", "value": 1})
        process.close()

    copy = multiprocessing.get_context("fork").Process(target=refused_and_closes)
    copy.start()
    copy.join(10.0)  # locks held by threads the copy does not have could block it for ever
    if copy.is_alive():
        copy.kill()
        copy.join()
    assert copy.exitcode == 0
    assert process.request({"do": "echo", "value": 2}) == {"echo": 2}


# --- Settings -----------------------------------------------------------------------------------


def test_cwd_and_env_reach_the_child(tmp_path):
    code = (
        "import json, os; print(json.dumps({'cwd': os.getcwd(), 'env': os.environ.get('LINE_X')}))"
    )
    env = {**os.environ, "LINE_X": "set"}
    process = JsonLineProcess([sys.executable, "-c", code], cwd=tmp_path, env=env)
    assert process.start() == {"cwd": os.path.realpath(tmp_path), "env": "set"}
    process.close()


@pytest.mark.parametrize("name", ["start_timeout", "reply_timeout", "close_timeout"])
@pytest.mark.parametrize("value", [0, -1.0, math.inf, math.nan, True, "5"])
def test_a_timeout_must_be_a_positive_finite_number(name, value):
    with pytest.raises(ValueError, match=name):
        JsonLineProcess(["program"], **{name: value})


@pytest.mark.parametrize("command", ["program --flag", [], [1]])
def test_the_command_must_be_a_list_of_strings(command):
    """One string would need a shell, which is never used."""
    with pytest.raises(ValueError, match="command"):
        JsonLineProcess(command)

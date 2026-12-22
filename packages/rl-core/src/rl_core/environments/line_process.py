"""A child process that answers one line of JSON with one line of JSON, for an environment whose
simulator is a program of its own.

:class:`JsonLineProcess` is the transport only: it starts the program, gives every wait a deadline
and ends the program afterwards. What the lines mean is the environment's business
(docs/external-challenges.md, "A simulator in its own process").
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import signal
import subprocess  # nosec B404 - the program to run is the caller's, started without a shell
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from types import TracebackType
from typing import IO, Any, NoReturn, Self

_RECENT_LINES = 20  # of what the child printed outside the protocol, for the error messages
_RECENT_BYTES = 500  # of each of those lines
_ALIVE_CHECK_S = 0.25  # how often a wait checks that the child still lives
_LAST_LINE_S = 0.5  # for the reader to hand over what a dead child wrote
_EXIT_S = 1.0  # for a child whose output has ended to exit, so that its own exit code is reported
_REAP_S = 5.0  # for a killed process to end
_JOIN_S = 1.0  # for the threads to end after it, together


class LineProcessError(RuntimeError):
    """The child process failed. It has been ended; ``start`` starts a new one."""


class ProcessExitedError(LineProcessError):
    """The child exited, or closed its output, instead of answering."""


class ProcessTimeoutError(LineProcessError):
    """The child did not answer in time."""


class LineFormatError(LineProcessError):
    """The child wrote a line that is not a JSON object, or one nobody asked for."""


def _read_protocol(
    stream: IO[bytes], prefix: bytes, lines: queue.SimpleQueue[bytes | None], recent: deque[bytes]
) -> None:
    """Queue ``stream``'s lines that start with ``prefix``, without it, then None at its end.

    A last line with no line end was cut by the child's death, so it is not queued."""
    for line in stream:
        if line.startswith(prefix) and line.endswith(b"\n"):
            lines.put(line[len(prefix) :])
        else:
            recent.append(line[:_RECENT_BYTES])
    lines.put(None)


def _read_recent(stream: IO[bytes], recent: deque[bytes]) -> None:
    """Read ``stream`` to its end, keeping its last lines."""
    while line := stream.readline(4096):
        recent.append(line[:_RECENT_BYTES])


def _write_requests(stream: IO[bytes], outgoing: queue.SimpleQueue[bytes | None]) -> None:
    """Write each of ``outgoing`` until None, then close ``stream``. A write waits for as long as the
    child does not read, so it has a thread to itself: the wait for the answer has the deadline."""
    with contextlib.suppress(
        OSError
    ):  # the child ended or closed its input: the wait for the answer tells
        while (request := outgoing.get()) is not None:
            stream.write(request)
            stream.flush()
    with contextlib.suppress(OSError):
        stream.close()


class _Child:
    """One running process with the threads on its three pipes.

    The threads and the finalizer hold this object or its parts, never the JsonLineProcess, which
    can then be garbage collected, and its child ended, while a thread waits for a line.
    """

    def __init__(
        self,
        command: Sequence[str],
        prefix: bytes,
        cwd: str | os.PathLike[str] | None,
        env: Mapping[str, str] | None,
    ) -> None:
        self.owner = os.getpid()
        self.requests: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self.lines: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._printed: deque[bytes] = deque(maxlen=_RECENT_LINES)
        self._errors: deque[bytes] = deque(maxlen=_RECENT_LINES)
        self._threads: list[tuple[IO[bytes], threading.Thread]] = []
        self._ended = False  # the kill below was sent, if one was needed
        self._killed = False  # and the child was alive until then
        # A session of its own (POSIX): Ctrl-C reaches this process only, which then ends the child
        # in order, and the child's own children can be killed with it.
        try:
            self.process = subprocess.Popen(  # nosec B603 - a list, never a shell
                list(command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                env=None if env is None else dict(env),
                start_new_session=True,
            )
        except OSError as error:
            if error.filename is None:  # Windows names no file: "[WinError 2] ... specified"
                error.filename = command[0]
            raise
        try:
            stdin, stdout, stderr = self.process.stdin, self.process.stdout, self.process.stderr
            assert stdin and stdout and stderr  # all three are PIPE
            self._serve(stdin, _write_requests, self.requests)
            self._serve(stdout, _read_protocol, prefix, self.lines, self._printed)
            self._serve(stderr, _read_recent, self._errors)
        except BaseException:  # a thread could not be started, or Ctrl-C
            self.end()
            raise

    def _serve(self, stream: IO[bytes], target: Callable[..., None], *args: Any) -> None:
        thread = threading.Thread(
            target=target, args=(stream, *args), name="line-process", daemon=True
        )
        thread.start()
        self._threads.append((stream, thread))

    def next_line(self, timeout: float) -> bytes | None:
        """The next protocol line, or None if the child ended without one.

        Raises:
            ProcessTimeoutError: Neither happened within ``timeout`` seconds.
        """
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise ProcessTimeoutError(f"no answer within {timeout:g} s")
            try:
                return self.lines.get(timeout=min(left, _ALIVE_CHECK_S))
            except queue.Empty:
                if self.process.poll() is None:
                    continue
            # It is dead, yet its output has not ended: a child of its own holds the pipe.
            try:
                return self.lines.get(timeout=min(left, _LAST_LINE_S))
            except queue.Empty:
                return None

    def end(self, farewell: bytes | None = None, patience: float = 0.0) -> None:
        """End the process and its threads: the ``farewell`` line if any and the end of its input,
        ``patience`` seconds for it to exit, then a kill. Does nothing in a forked copy."""
        if os.getpid() != self.owner:
            return
        try:
            if farewell is not None:
                self.requests.put(farewell)
            self.requests.put(None)
            if patience > 0:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.process.wait(patience)
        finally:  # also when Ctrl-C ends the wait
            self._kill()

    def _kill(self) -> None:
        if (
            not self._ended
        ):  # once: end() runs again if Ctrl-C cut it short, and the id is free then
            self._killed = self.process.poll() is None
            if os.name == "posix":
                # The whole group, also when the child itself has exited: one it started may live on.
                # Its id stays taken until poll() or wait() reaps it, at most moments ago.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(self.process.pid, signal.SIGKILL)
            else:
                self.process.kill()
            self._ended = True
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(_REAP_S)
        deadline = time.monotonic() + _JOIN_S
        for stream, thread in self._threads:
            if thread is threading.current_thread():  # the garbage collector ran the finalizer here
                continue
            thread.join(max(0.0, deadline - time.monotonic()))
            # A program the child started can outlive it and hold the pipe: closing would then wait.
            if not thread.is_alive():
                with contextlib.suppress(OSError):
                    stream.close()

    def describe(self) -> str:
        """The command, how it ended and the last it printed; call it after :meth:`end`."""
        ending = (
            "still running, so it was killed"
            if self._killed
            else f"exited with code {self.process.returncode}"
        )
        parts = [f"{ending}; command: {self.process.args!r}"]
        for name, lines in (("stderr", self._errors), ("other output", self._printed)):
            text = b"\n".join(line.rstrip() for line in lines.copy()).decode("utf-8", "replace")
            if text:
                parts.append(f"last {name}:\n{text}")
        return "\n".join(parts)


def _positive_seconds(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number of seconds, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return float(value)


def _refuse_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not JSON")


def _finite_float(text: str) -> float:
    """A JSON number as a float, refusing one too large for it (1e999 would become infinity)."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"{text} does not fit a float")
    return value


class JsonLineProcess:
    """
    A program that reads requests on its standard input and answers on its standard output, one JSON
    object per line, UTF-8.

    The program speaks first, one line when it is ready (:meth:`start` returns it), and then writes
    exactly one line for each request. It must flush every line. Lines that do not start with
    ``prefix`` are dropped, so an engine's banner does no harm; its standard error is read too, and
    the last lines of both are in the error messages.

    Any failure, and Ctrl-C during a wait, ends the process: an answer that comes late can then never
    be taken for the next request's. :meth:`start` afterwards starts a new one. The process is also
    ended when this object is dropped or the interpreter exits. On POSIX the programs it started are
    killed with it, except one that began a session of its own; on Windows only the program itself is.

    An interpreter that is killed (SIGTERM included), or a forked ``multiprocessing`` worker that
    returns without :meth:`close`, ends nothing: the program should therefore quit at the end of its
    input, which comes in every case unless a forked copy still holds it open.

    Three threads serve the program's pipes while it runs, so start it after any fork: a forked copy
    of this object refuses requests and never ends the original's process, but holds its input open
    while it lives. One thread at a time may use an instance.

    Example::

        with JsonLineProcess(["./simulator", "--headless"], prefix="@step ") as simulator:
            reply = simulator.request({"type": "reset", "seed": 7})
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        prefix: str = "",
        cwd: str | os.PathLike[str] | None = None,
        env: Mapping[str, str] | None = None,
        start_timeout: float = 60.0,
        reply_timeout: float = 30.0,
        close_message: Mapping[str, Any] | None = None,
        close_timeout: float = 5.0,
    ) -> None:
        """
        Args:
            command: The program and its arguments, run as given, without a shell.
            prefix: What each of the program's protocol lines starts with; "" takes every line.
            cwd: The program's working directory; this process's when None.
            env: The program's whole environment; this process's when None.
            start_timeout: Seconds :meth:`start` waits for the first line.
            reply_timeout: Seconds :meth:`request` waits for an answer.
            close_message: A request that asks the program to quit, which it does not answer; None
                only ends its input.
            close_timeout: Seconds :meth:`close` waits for it to quit before killing it.

        Raises:
            ValueError: If ``command`` is not a non-empty list of strings, a timeout is not a
                positive, finite number, or ``close_message`` cannot be sent.
            TypeError: If ``close_message`` holds a value JSON has no form for.
        """
        if (
            isinstance(command, str)
            or not command
            or not all(isinstance(part, str) for part in command)
        ):
            raise ValueError(
                f"command must be a list of strings, the program first, got {command!r}"
            )
        self._command = tuple(command)
        self._prefix = prefix.encode()
        self._cwd = cwd
        self._env = env
        self._start_timeout = _positive_seconds("start_timeout", start_timeout)
        self._reply_timeout = _positive_seconds("reply_timeout", reply_timeout)
        self._close_timeout = _positive_seconds("close_timeout", close_timeout)
        self._farewell = None if close_message is None else self._encode(close_message)
        self._child: _Child | None = None
        self._finalizer: weakref.finalize[..., Any] | None = None

    @property
    def running(self) -> bool:
        """Whether a process is started and has not been ended. One that died by itself counts until
        the next request finds out."""
        return self._child is not None

    def start(self) -> dict[str, Any]:
        """
        Start the program and return its first line.

        Raises:
            RuntimeError: If it is already running.
            OSError: If the program cannot be run (``FileNotFoundError``, ``PermissionError``).
            ProcessExitedError: If it exits instead of speaking.
            ProcessTimeoutError: If it says nothing within ``start_timeout``.
            LineFormatError: If its first line is not a JSON object.
        """
        if self._child is not None:
            raise RuntimeError("the process is already running: close it first")
        child = _Child(self._command, self._prefix, self._cwd, self._env)
        self._finalizer = weakref.finalize(self, child.end)
        self._child = child
        return self._answer(child, None, self._start_timeout)

    def request(self, message: Mapping[str, Any]) -> dict[str, Any]:
        """
        Send ``message`` and return the answer.

        Raises:
            RuntimeError: If the process is not running, or belongs to the process this one was
                forked from.
            TypeError, ValueError: If ``message`` is not JSON (NaN, infinity and NumPy numbers are
                not). Nothing was sent, and the process still runs.
            ProcessExitedError: If the program exits instead of answering.
            ProcessTimeoutError: If it does not answer within ``reply_timeout``.
            LineFormatError: If the answer is not a JSON object, or the program had already written
                a line nobody asked for, or answered without reading its requests.
        """
        child = self._child
        if child is None:
            raise RuntimeError("the process is not running: call start first")
        if child.owner != os.getpid():
            raise RuntimeError(
                "the process belongs to the process this one was forked from: start it after forking"
            )
        return self._answer(child, self._encode(message), self._reply_timeout)

    def close(self) -> None:
        """End the process: ask it to quit, wait ``close_timeout``, then kill it. Does nothing if it
        is not running, so it can be called twice."""
        self._end(self._farewell, self._close_timeout)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @staticmethod
    def _encode(message: Mapping[str, Any]) -> bytes:
        return json.dumps(dict(message), allow_nan=False).encode() + b"\n"

    def _end(self, farewell: bytes | None = None, patience: float = 0.0) -> None:
        child, finalizer = self._child, self._finalizer
        if child is None or finalizer is None:
            return
        self._child = self._finalizer = None
        child.end(farewell, patience)
        finalizer.detach()  # not after an exception: it then tries again when this object goes

    def _answer(self, child: _Child, request: bytes | None, timeout: float) -> dict[str, Any]:
        """The answer to ``request`` (None: the first line). Any exception ends the process."""
        try:
            if request is not None:
                self._send(child, request)
            line = child.next_line(timeout)
            if line is None:
                raise ProcessExitedError("the process ended without answering")
            return self._parse(line)
        except LineProcessError as error:
            self._end(patience=_EXIT_S if isinstance(error, ProcessExitedError) else 0.0)
            raise type(error)(f"{error}\n{child.describe()}") from error.__cause__
        except BaseException:
            self._end()
            raise

    @staticmethod
    def _send(child: _Child, request: bytes) -> None:
        if not child.requests.empty():  # reading one frees the writer to take the next
            raise LineFormatError("the process answers without reading its requests")
        with contextlib.suppress(queue.Empty):
            line = child.lines.get_nowait()
            if line is not None:
                raise LineFormatError(f"the process wrote a line nobody asked for: {line[:200]!r}")
            raise ProcessExitedError("the process ended before the request")
        child.requests.put(request)

    @staticmethod
    def _parse(line: bytes) -> dict[str, Any]:
        try:
            message = json.loads(
                line.decode(), parse_float=_finite_float, parse_constant=_refuse_constant
            )
        except (ValueError, RecursionError) as error:  # not JSON, not UTF-8, or nested too deep
            raise LineFormatError(f"not a line of JSON: {line[:200]!r}") from error
        if not isinstance(message, dict):
            raise LineFormatError(f"not a JSON object: {line[:200]!r}")
        return message

"""Locks a test can interrupt as they are taken, where Ctrl-C can land."""

import threading


def interrupted_rlocks(monkeypatch, module, *, taken):
    """Make ``module``'s new ``threading.RLock`` objects raise what the returned list holds, one entry
    per timed acquire: after taking the lock (``taken``), or instead of it."""
    presses: list[BaseException] = []
    real = threading.RLock

    class InterruptedRLock:
        def __init__(self):
            self._lock = real()

        def acquire(self, blocking=True, timeout=-1):
            if not (presses and timeout >= 0):
                return self._lock.acquire(blocking, timeout)
            if taken:
                self._lock.acquire(blocking, timeout)
            raise presses.pop(0)

        def release(self):
            self._lock.release()

        def __enter__(self):
            return self._lock.__enter__()

        def __exit__(self, *exc_info):
            self._lock.release()

    monkeypatch.setattr(module.threading, "RLock", InterruptedRLock)
    return presses

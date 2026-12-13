"""Run every step of a close, whatever fails and whatever interrupts it.

A close that stops motors must finish. A signal's exception (``KeyboardInterrupt`` on Ctrl-C,
``SystemExit`` from :func:`~rl_hardware.linux_gpio.exit_on_signals`) can land anywhere in it, above all
the second Ctrl-C of someone in a hurry, and would skip the steps left. :func:`run_all` runs an
interrupted step again, so each step must be safe to repeat (writing 0, a STOP, a release), then runs
the rest; the caller raises what happened afterwards. A close does nothing outside it: an interrupt that
lands before it is entered leaves everything open, for the next close to do
(:func:`~rl_hardware.linux_gpio.exit_on_signals` drops a signal that soon after another).

:func:`acquire_within` takes a lock for a limited time without leaving it held when a signal's exception
lands just as it is taken. ``with lock`` has no such gap, but no time limit either.

Standard library only.
"""

import contextlib
from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol

#: How many interrupts one step is run again after; then it is given up, so that a close ends.
MAX_INTERRUPTS = 10


class Outcome(NamedTuple):
    """What went wrong in :func:`run_all`: the steps' errors in order, and the first interrupt."""

    errors: list[Exception]
    interrupt: BaseException | None

    def first(self) -> BaseException | None:
        """What to raise: the interrupt, or else the first error, with the other errors noted on it;
        None when nothing went wrong."""
        found = [*filter(None, [self.interrupt]), *self.errors]
        for error in found[1:]:
            found[0].add_note(f"Also failed: {error!r}")
        return found[0] if found else None

    def raise_first(self) -> None:
        """Raise :meth:`first`, if anything went wrong."""
        first = self.first()
        if first is not None:
            raise first


def run_all(steps: Sequence[Callable[[], object]]) -> Outcome:
    """Run ``steps`` in order, each to its end: one that raises an ``Exception`` is done, one that is
    interrupted (any other ``BaseException``) runs again, up to :data:`MAX_INTERRUPTS` times."""
    errors: list[Exception] = []
    interrupt: BaseException | None = None
    count, done, interrupted = len(steps), 0, 0
    while done < count:
        try:
            while done < count:
                try:
                    steps[done]()
                except Exception as error:  # noqa: BLE001 - the caller raises it, after the rest
                    errors.append(error)
                done += 1
                interrupted = 0
        except BaseException as error:  # noqa: BLE001 - as above
            interrupt = interrupt or error
            interrupted += 1
            if interrupted == MAX_INTERRUPTS:
                done += 1
                interrupted = 0
    return Outcome(errors, interrupt)


class OwnedLock(Protocol):
    """A lock only its holder can release, as :class:`threading.RLock` is."""

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool: ...

    def release(self) -> None: ...


def acquire_within(lock: OwnedLock, seconds: float) -> bool:
    """Take ``lock``, waiting at most ``seconds``; whether it was taken.

    Python delivers a signal between a call and the next instruction, so an interrupt can land when
    the lock is taken and the caller does not know it yet: it is given back then. (Not for a lock this
    thread already holds: the outer hold would be given back.) The caller's ``try`` must follow at once,
    with no call in between::

        if not acquire_within(lock, 0.5):
            raise ...
        try:
            ...
        finally:
            lock.release()

    Raises:
        BaseException: The interrupt, with the lock not held.
    """
    try:
        return lock.acquire(timeout=seconds)
    except BaseException:
        with contextlib.suppress(RuntimeError):  # it was not taken
            lock.release()
        raise

"""The lost rule a navigation loop halts by: :class:`LostDetector`, ``after`` bad updates in a row.

Both loops share it: :class:`~rl_navigation.autonomy.slam_navigator.SlamNavigator` judges a scan
match (:meth:`LostDetector.observe`), :class:`~rl_navigation.autonomy.map_navigator.MapNavigator`
the share of a scan its map explains (:meth:`LostDetector.record`). It lives apart from either, so
the localize loop needs no SLAM module for it: an update is read through two small protocols that
:class:`~rl_navigation.slam.scan_matching.ScanMatchUpdate` meets.

Imports NumPy only.
"""

from typing import Protocol

import numpy as np

#: The default count of bad updates in a row that make a robot lost: half a second at 10 Hz.
LOST_AFTER = 5


def check_count(value: object, name: str) -> int:
    """``value`` as an int if it is an integer of at least 1.

    Raises:
        ValueError: Anything else (a bool included), naming it ``name``.
    """
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise ValueError(f"{name} must be an integer of at least 1, got {value!r}.")
    return int(value)


class Match(Protocol):
    """What the rule reads of a scan match."""

    @property
    def accepted(self) -> bool: ...


class Update(Protocol):
    """What the rule reads of a front end's update: its match, if one was tried, and whether the
    scan was mapped."""

    @property
    def match(self) -> Match | None: ...

    @property
    def mapped(self) -> bool: ...


class LostDetector:
    """Whether a front end has lost the robot: ``after`` bad updates in a row.

    For a SLAM front end (:meth:`observe`) an update is bad when its match was rejected (for any
    reason, ``off_bounds`` included) or when there was nothing to match because the scan had no
    usable reading. The first mapped scan (nothing to match yet, ``mapped``) neither counts nor
    resets the count. An accepted match resets it. Lost is latched: once lost, always lost.

    Args:
        after: Bad updates in a row that make the robot lost (>= 1).

    Raises:
        ValueError: An ``after`` that is not an integer of at least 1.
    """

    def __init__(self, after: int = LOST_AFTER) -> None:
        self.after = check_count(after, "LostDetector after")
        self._count = 0
        self._lost = False

    @property
    def count(self) -> int:
        """The bad updates in a row so far."""
        return self._count

    @property
    def lost(self) -> bool:
        return self._lost

    def observe(self, update: Update) -> bool:
        """Count one SLAM front-end update by the rules above; whether the robot is now lost."""
        ok: bool | None = None
        if update.match is not None and update.match.accepted:
            ok = True
        elif update.match is not None or not update.mapped:
            ok = False
        return self.record(ok)

    def record(self, ok: bool | None) -> bool:
        """Count one update by its outcome, whatever made it: True a good one (the count resets),
        False a bad one (it counts), None one that does neither; whether the robot is now lost."""
        if self._lost:
            return True
        if ok:
            self._count = 0
        elif ok is not None:
            self._count += 1
        self._lost = self._count >= self.after
        return self._lost

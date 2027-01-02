"""The virtual robot's keys, and key scripts: keys at set virtual times, as if pressed.

A key script has one event per line, ``<seconds> <key>[*<count>] ... [# caption]``::

    # Blank lines and lines starting with # are skipped.
    0.5  forward*4         # Up x4: forward at 0.2 m/s
    3    blink
    4.5  left*3            # curve to the left

The keys are the names in :data:`SCRIPT_KEYS`: the drive's keys (:data:`KEYS`) and ``explore``
(Insert: explore again, with ``--explore``). ``reset`` (no count) does what the viewer's Reset
does: the robot is put back at its start pose (:meth:`VirtualRobot.reset_to_start
<rl_hardware.virtual.robot.VirtualRobot.reset_to_start>`). Events at the same time apply in the
order written; a time earlier than the line before is refused. :func:`play_keys` puts each event's
keys where the viewer's keyboard puts them (the run's :class:`~rl_hardware.runtime.contract.Inbox`),
so a scripted key takes the path of a pressed one. Standard library only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from importlib import resources
from typing import TYPE_CHECKING, NamedTuple, Protocol

if TYPE_CHECKING:
    from rl_hardware.virtual.robot import VirtualRobot

# GLFW key codes, as the viewer's key callback receives them.
KEYS = {
    "forward": 265,  # Up
    "back": 264,  # Down
    "left": 263,  # Left
    "right": 262,  # Right
    "halt": 257,  # Enter
    "resume": 268,  # Home
    "blink": 269,  # End
}

#: Insert's GLFW code: explore again. The command line posts it as
#: :class:`~rl_hardware.runtime.events.ExploreAgain`; the keys' source does not read it.
EXPLORE_KEY = 260
#: Every key a script can press, by name.
SCRIPT_KEYS = {**KEYS, "explore": EXPLORE_KEY}
#: A script's word for the viewer's Reset.
RESET = "reset"

DEMO_SEED = 3  # the room demo.keys was written for
DEMO_SECONDS = 19.5


@dataclass(frozen=True)
class KeyEvent:
    """Keys pressed at ``time_ns`` after the script starts, in order, with a caption to show."""

    time_ns: int
    keys: tuple[str, ...]
    caption: str


def _keys(token: str, line: int) -> list[str]:
    name, star, count = token.partition("*")
    if name not in SCRIPT_KEYS and name != RESET:
        words = ", ".join([*SCRIPT_KEYS, RESET])
        raise ValueError(f"line {line}: unknown key {name!r} (keys: {words}).")
    if not star:
        return [name]
    if name == RESET:
        raise ValueError(f"line {line}: {RESET!r} takes no count.")
    if not count.isdigit() or int(count) < 1:
        raise ValueError(f"line {line}: bad count in {token!r} (a whole number from 1).")
    return [name] * int(count)


class TimedLine(NamedTuple):
    """A line of a timed script (a key script, a voice script): its number from 1, its time, the
    words after the time and its comment, stripped."""

    number: int
    time_ns: int
    tokens: list[str]
    comment: str


def timed_lines(text: str, what: str) -> Iterator[TimedLine]:
    """The lines of a timed script, ``<seconds> <what> ... [# comment]``, blank lines and comments
    skipped, each time finite, not negative and not earlier than the line before.

    Raises:
        ValueError: A malformed line, named by its number from 1 (``no <what> after the time``).
    """
    last_ns: int | None = None
    for line, raw in enumerate(text.splitlines(), start=1):
        body, _, comment = raw.partition("#")
        tokens = body.split()
        if not tokens:
            continue
        try:
            seconds = float(tokens[0])
        except ValueError:
            seconds = math.nan
        if not math.isfinite(seconds):
            raise ValueError(f"line {line}: not a time: {tokens[0]!r}.")
        if seconds < 0:
            raise ValueError(f"line {line}: negative time, {tokens[0]} s.")
        if len(tokens) == 1:
            raise ValueError(f"line {line}: no {what} after the time.")
        time_ns = round(seconds * 1e9)
        if last_ns is not None and time_ns < last_ns:
            raise ValueError(
                f"line {line}: {tokens[0]} s is earlier than the line before ({last_ns / 1e9:g} s)."
            )
        last_ns = time_ns
        yield TimedLine(line, time_ns, tokens[1:], comment.strip())


def parse_key_script(text: str) -> list[KeyEvent]:
    """The events of a key script; an event's caption is its comment, or its keys as written.

    Raises:
        ValueError: A malformed line, named by its number from 1.
    """
    events: list[KeyEvent] = []
    for line in timed_lines(text, "key"):
        keys = [key for token in line.tokens for key in _keys(token, line.number)]
        caption = line.comment or " ".join(line.tokens)
        events.append(KeyEvent(line.time_ns, tuple(keys), caption))
    return events


class KeyQueue(Protocol):
    """Where :func:`play_keys` puts the keys: the command line hands it one that posts them to the
    run's :class:`~rl_hardware.runtime.contract.Inbox`."""

    def put(self, key: int, /) -> None: ...


def play_keys(
    robot: VirtualRobot,
    events: Sequence[KeyEvent],
    keys: KeyQueue,
    on_caption: Callable[[str], None] | None = None,
) -> int | None:
    """Put each event's keys on ``keys`` at its time from now on the robot's clock (a ``reset``
    resets the robot there and then), and pass its caption to ``on_caption``. The keys are read at
    the run's next tick, as pressed ones are. Returns when the last event is due on that clock, or
    None for no event."""
    start = robot.clock.now_ns()
    for event in events:

        def press(event: KeyEvent = event) -> None:
            for key in event.keys:
                if key == RESET:
                    robot.reset_to_start()
                else:
                    keys.put(SCRIPT_KEYS[key])
            if on_caption is not None:
                on_caption(event.caption)

        robot.clock.schedule(start + event.time_ns, press)
    return max((start + event.time_ns for event in events), default=None)


def demo_script() -> str:
    """The packaged ``demo.keys``: every key once or more, written for seed :data:`DEMO_SEED`."""
    return resources.files("rl_hardware.virtual").joinpath("demo.keys").read_text(encoding="utf-8")

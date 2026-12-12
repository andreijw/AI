"""Spoken commands as typed intents, from text alone.

:func:`parse_intent` turns a recognised transcript into an :data:`Intent`, or None for anything it
does not know. The grammar is a closed table of short phrases after a wake word: a phrase with an
extra word is not the nearest command, it is no command. A stop word (:data:`STOP_WORDS`) anywhere in
an utterance makes it a :class:`Stop`, with or without the wake word and whatever else was said, and
:func:`is_stop` is that check alone, kept apart from the parser so the stop path stays one line.

Where a behaviour layer that takes commands from several sources (a planner, a remote) is built, these
intent types may move there; the voice package is their only user for now.

Standard library only.
"""

import re
from dataclasses import dataclass
from enum import Enum

#: The default wake word: an utterance that moves the robot starts with it.
DEFAULT_WAKE_WORD = "robot"
#: Words that stop the robot wherever they are heard.
STOP_WORDS = frozenset({"stop", "halt", "freeze"})

_NOT_A_WORD = re.compile(r"[^a-z0-9']+")


class Direction(Enum):
    """Which way a :class:`Move` goes: straight forward or back, or a turn on the spot."""

    FORWARD = "forward"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class Stop:
    """Stop the motors now."""


@dataclass(frozen=True)
class Resume:
    """End a stop; the robot stays still until the next move."""


@dataclass(frozen=True)
class Move:
    """Drive or turn one way."""

    direction: Direction


@dataclass(frozen=True)
class Lights:
    """Switch the lights on or off."""

    on: bool


type Intent = Stop | Resume | Move | Lights


def _lights(on: bool) -> dict[str, Intent]:
    state = "on" if on else "off"
    phrases = (
        f"lights {state}",
        f"light {state}",
        f"turn {state} the lights",
        f"turn the lights {state}",
    )
    return dict.fromkeys(phrases, Lights(on))


_PHRASES: dict[str, Intent] = {
    "forward": Move(Direction.FORWARD),
    "go forward": Move(Direction.FORWARD),
    "ahead": Move(Direction.FORWARD),
    "back": Move(Direction.BACK),
    "backward": Move(Direction.BACK),
    "go back": Move(Direction.BACK),
    "reverse": Move(Direction.BACK),
    "turn left": Move(Direction.LEFT),
    "left": Move(Direction.LEFT),
    "turn right": Move(Direction.RIGHT),
    "right": Move(Direction.RIGHT),
    **_lights(True),
    **_lights(False),
    "resume": Resume(),
}

#: Every word the grammar uses, the default wake word and the stop words: a recogniser that takes a
#: word list can be limited to it.
VOCABULARY = frozenset(
    {word for phrase in _PHRASES for word in phrase.split()} | STOP_WORDS | {DEFAULT_WAKE_WORD}
)


def normalise(text: str) -> str:
    """Lower case, every run of characters other than letters, digits and apostrophes made one
    space, and no space at either end."""
    return _NOT_A_WORD.sub(" ", text.lower()).strip()


def is_stop(text: str) -> bool:
    """Whether ``text`` holds a stop word as a whole word."""
    return not STOP_WORDS.isdisjoint(normalise(text).split())


def parse_intent(text: str, wake_word: str | None = DEFAULT_WAKE_WORD) -> Intent | None:
    """The intent ``text`` expresses, or None.

    Args:
        text: A transcript.
        wake_word: The words a command other than a stop starts with, normalised like the text;
            None or empty for none.

    Returns:
        :class:`Stop` when a stop word is anywhere in ``text``; otherwise the intent of the phrase
        after the wake word, when the rest is exactly one phrase of the grammar; otherwise None.
    """
    if is_stop(text):
        return Stop()
    words = normalise(text).split()
    wake = normalise(wake_word or "").split()
    if words[: len(wake)] != wake:
        return None
    return _PHRASES.get(" ".join(words[len(wake) :]))

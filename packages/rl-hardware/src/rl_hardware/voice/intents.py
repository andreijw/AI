"""Spoken commands as typed intents, from text alone.

:func:`parse_intent` turns a recognised transcript into an :data:`Intent`, or None for anything it
does not know. The grammar is a closed table of short phrases after a wake word: a phrase with an
extra word is not the nearest command, it is no command. A stop word (:data:`STOP_WORDS` by default)
anywhere in an utterance makes it a :class:`Stop`, with or without the wake word and whatever else was
said, and :func:`is_stop` is that check alone, kept apart from the parser so the stop path stays one
line. :func:`grammar_words` lists the words a recogniser should listen for, from the same wake word
and stop words, so the recogniser's grammar and the parser cannot disagree.

**Tasks, only when a task list listens.** Given ``places`` (a task list's place names; an empty set
for none named), the grammar also holds "go home" and "go to start" (:class:`GoTo` of :data:`HOME`,
the start pose), "explore" and "explore again" (:class:`Explore`), and "go to <place>" for each
place, matched on its normalised words. Without ``places`` (None: the robot's ``listen`` tool, or a
run with no task list) these are no command, and the grammar is the one it always was. The command
phrases come first, so "go to back" with a place named "back" is that place, and "go back" a move.
:data:`MOVING_INTENTS` are the intents that can set the robot moving, which a failing listener must
not pass on.

Standard library only.
"""

import re
from dataclasses import dataclass
from enum import Enum

#: The default wake word: an utterance that moves the robot starts with it.
DEFAULT_WAKE_WORD = "robot"
#: The default words that stop the robot wherever they are heard.
STOP_WORDS = frozenset({"stop", "halt", "freeze"})
#: What a recogniser with a grammar puts for speech outside it (Vosk does); never a stop word, or
#: noise would halt.
UNKNOWN_WORD = "[unk]"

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


#: The start pose's name in a :class:`GoTo`: "go home" and "go to start" go there.
HOME = "start"


@dataclass(frozen=True)
class GoTo:
    """Go to the named place: one of the task list's places, as it was given, or :data:`HOME`."""

    place: str


@dataclass(frozen=True)
class Explore:
    """Explore again, on the map so far."""


type Intent = Stop | Resume | Move | Lights | GoTo | Explore

#: The intents that can set the robot moving: what a failing listener posts with no intent.
MOVING_INTENTS = (Resume, Move, GoTo, Explore)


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

#: Every word of the command phrases (not the wake word, not the stop words).
COMMAND_WORDS = frozenset(word for phrase in _PHRASES for word in phrase.split())

_GO_TO = "go to"
_TASK_PHRASES: dict[str, Intent] = {
    "go home": GoTo(HOME),
    f"{_GO_TO} {HOME}": GoTo(HOME),
    "explore": Explore(),
    "explore again": Explore(),
}
#: Every word of the task phrases, with "go to" before a place: what the grammar adds when a task
#: list listens.
TASK_WORDS = frozenset(word for phrase in _TASK_PHRASES for word in phrase.split()) | frozenset(
    _GO_TO.split()
)


def normalise(text: str) -> str:
    """Lower case, every run of characters other than letters, digits and apostrophes made one
    space, and no space at either end."""
    return _NOT_A_WORD.sub(" ", text.lower()).strip()


def grammar_words(
    wake_word: str = DEFAULT_WAKE_WORD,
    stop_words: frozenset[str] = STOP_WORDS,
    places: frozenset[str] | None = None,
) -> frozenset[str]:
    """Every word an utterance that means something may hold: the command phrases' words, the stop
    words and the wake word's words (normalised), and with ``places`` the task phrases' words and
    each place's normalised words: what a recogniser that takes a word list should be limited to,
    from the same wake word, stop words and places the parser is given."""
    words = COMMAND_WORDS | stop_words | frozenset(normalise(wake_word).split())
    if places is None:
        return words
    return (
        words
        | TASK_WORDS
        | frozenset(word for place in places for word in normalise(place).split())
    )


#: The words of the grammar with the default wake word and stop words.
VOCABULARY = grammar_words()


def is_stop(text: str, stop_words: frozenset[str] = STOP_WORDS) -> bool:
    """Whether ``text`` holds one of ``stop_words`` as a whole word."""
    return not stop_words.isdisjoint(normalise(text).split())


def parse_intent(
    text: str,
    wake_word: str | None = DEFAULT_WAKE_WORD,
    stop_words: frozenset[str] = STOP_WORDS,
    places: frozenset[str] | None = None,
) -> Intent | None:
    """The intent ``text`` expresses, or None.

    Args:
        text: A transcript.
        wake_word: The words a command other than a stop starts with, normalised like the text;
            None or empty for none.
        stop_words: The words that make any utterance a stop: single normalised words.
        places: The task list's place names, as given; None when no task list listens (no task
            phrase is then a command).

    Returns:
        :class:`Stop` when a stop word is anywhere in ``text``; otherwise the intent of the phrase
        after the wake word, when the rest is exactly one phrase of the grammar (a command phrase
        first, then with ``places`` a task phrase or "go to" and a place's normalised words);
        otherwise None.
    """
    if is_stop(text, stop_words):
        return Stop()
    words = normalise(text).split()
    wake = normalise(wake_word or "").split()
    if words[: len(wake)] != wake:
        return None
    phrase = " ".join(words[len(wake) :])
    intent = _PHRASES.get(phrase)
    if intent is not None or places is None:
        return intent
    intent = _TASK_PHRASES.get(phrase)
    if intent is not None:
        return intent
    prefix = f"{_GO_TO} "
    if not phrase.startswith(prefix):
        return None
    target = phrase.removeprefix(prefix)
    for place in sorted(places):
        if normalise(place) == target:
            return GoTo(place)
    return None

"""How voice commands are heard and how they drive: :class:`VoiceSettings`, one for the recogniser's
grammar, the listener's gate and the source's leases.

The listener (:class:`~rl_hardware.voice.listener.VoiceListener`) takes the gate, the wake word, the
stop words and ``max_lag_ns``; the source (:class:`~rl_hardware.voice.source.VoiceSource`) the speeds
and the leases; a recogniser its grammar (:attr:`VoiceSettings.vocabulary`). Give all three the
same settings, so that what is heard and what is acted on agree. A task list's place names are
settings too (``places``): with them the task phrases are commands (:mod:`~rl_hardware.voice.intents`),
and :func:`place_name_problem` says why a name cannot be one of them.

Standard library and :mod:`rl_hardware`'s portable modules only.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass

from rl_hardware.values import check_positive, check_positive_int, is_number
from rl_hardware.voice.intents import (
    COMMAND_WORDS,
    DEFAULT_WAKE_WORD,
    HOME,
    STOP_WORDS,
    TASK_WORDS,
    UNKNOWN_WORD,
    Intent,
    Stop,
    grammar_words,
    is_stop,
    normalise,
    parse_intent,
)
from rl_hardware.voice.speech import Transcript

#: The longest lease a voice command may have: 3 s, 0.6 m at the default 0.2 m/s.
MAX_LEASE_NS = 3_000_000_000


@dataclass(frozen=True)
class VoiceSettings:
    """How voice commands drive.

    Args:
        forward_speed: A forward or back command's speed, m/s.
        turn_rate: A turn's rate on the spot, rad/s.
        move_lease_ns: How long a forward or back command drives, at most :data:`MAX_LEASE_NS`.
        turn_lease_ns: How long a turn turns (2 s at pi/4 rad/s is about a quarter turn, open loop),
            at most :data:`MAX_LEASE_NS`.
        min_confidence: The least confidence, in [0, 1], for a command other than a stop.
        allow_unscored: Let a transcript with no confidence (None) through the gate.
        wake_word: What a command other than a stop starts with: at least one word, and no stop word
            (every utterance holding it would halt).
        max_lag_ns: How far behind the microphone the listener may fall before it fails.
        stop_words: The words that halt wherever they are heard: at least one, each a single
            normalised word (:func:`~rl_hardware.voice.intents.normalise`), none of them a word of
            the wake word or of a command phrase (``robot back`` would halt), and not ``unk`` (a
            recogniser hears noise as ``[unk]``). Any collection of words; kept as a frozenset. A
            recogniser's grammar takes them from here too (:attr:`vocabulary`). With ``places``,
            none of them a word of a task phrase either (``home`` would make "robot go home" a stop).
        places: The task list's place names, as given; None when no task list listens (the task
            phrases are then no command). Each a name :func:`place_name_problem` passes, no two
            alike once normalised. Any collection of names; kept as a frozenset.

    Raises:
        ValueError: A value out of its range, not a number, or a bool where a number is due.
    """

    forward_speed: float = 0.2
    turn_rate: float = math.pi / 4
    move_lease_ns: int = 3_000_000_000
    turn_lease_ns: int = 2_000_000_000
    min_confidence: float = 0.6
    allow_unscored: bool = False
    wake_word: str = DEFAULT_WAKE_WORD
    max_lag_ns: int = 250_000_000
    stop_words: frozenset[str] = STOP_WORDS
    places: frozenset[str] | None = None

    def __post_init__(self) -> None:
        for name in ("forward_speed", "turn_rate"):
            check_positive("VoiceSettings", name, getattr(self, name))
        for name in ("move_lease_ns", "turn_lease_ns", "max_lag_ns"):
            check_positive_int("VoiceSettings", name, getattr(self, name))
        for name in ("move_lease_ns", "turn_lease_ns"):
            if getattr(self, name) > MAX_LEASE_NS:
                raise ValueError(
                    f"VoiceSettings {name} must be at most {MAX_LEASE_NS} ns, "
                    f"got {getattr(self, name)!r}."
                )
        value = self.min_confidence
        if not (is_number(value) and 0 <= value <= 1):
            raise ValueError(f"VoiceSettings min_confidence must be in [0, 1], got {value!r}.")
        if not isinstance(self.allow_unscored, bool):
            raise ValueError(
                f"VoiceSettings allow_unscored must be a bool, got {self.allow_unscored!r}."
            )
        wake = self.wake_word
        if not isinstance(wake, str) or not normalise(wake):
            raise ValueError(f"VoiceSettings wake_word must name at least one word, got {wake!r}.")
        object.__setattr__(self, "stop_words", _stop_words(self.stop_words))
        if is_stop(wake, self.stop_words):
            raise ValueError(
                f"VoiceSettings wake_word must not hold one of the stop_words "
                f"{sorted(self.stop_words)}, got {wake!r}."
            )
        if self.places is not None:
            object.__setattr__(self, "places", _places(self.places, self.stop_words))

    @property
    def vocabulary(self) -> frozenset[str]:
        """Every word a recogniser should listen for with these settings
        (:func:`~rl_hardware.voice.intents.grammar_words` of the wake word, the stop words and the
        places)."""
        return grammar_words(self.wake_word, self.stop_words, self.places)

    def confident(self, transcript: Transcript) -> bool:
        """Whether ``transcript``'s confidence passes the gate for a command other than a stop."""
        if transcript.confidence is None:
            return self.allow_unscored
        return transcript.confidence >= self.min_confidence

    def intent_of(self, transcript: Transcript) -> Intent | None:
        """What voice acts on ``transcript`` as with these settings, whatever the drive's state (the
        one rule: a stop is believed, a move must convince):
        :class:`~rl_hardware.voice.intents.Stop` for any transcript holding a stop word; otherwise a
        final, confident transcript's command; otherwise None."""
        if is_stop(transcript.text, self.stop_words):
            return Stop()
        if not transcript.final or not self.confident(transcript):
            return None
        return parse_intent(transcript.text, self.wake_word, self.stop_words, self.places)


def place_name_problem(name: object, stop_words: frozenset[str] = STOP_WORDS) -> str | None:
    """Why voice cannot take ``name`` as a place, or None: it must be said in words of the letters
    a to z (Vosk's vocabulary is words: "kitchen 2" cannot be heard), with no stop word in it
    ("stop sign" would halt the robot), not ``[unk]``'s word, and not the start pose's names
    ("home", "start": "go home" goes there). Command words and the wake word may name a place.

    Args:
        name: The place's name, as given.
        stop_words: The stop words voice listens for.
    """
    if not isinstance(name, str):
        return f"place {name!r} is not text"
    words = normalise(name).split()
    if not words:
        return f"place {name!r} has no word to say"
    if any(char.isalnum() and not "a" <= char <= "z" for char in name.lower()):
        return f"place {name!r} must be said in letters, a to z: a recogniser hears only words"
    if normalise(UNKNOWN_WORD) in words:
        return f"place {name!r} holds 'unk': a recogniser hears noise as {UNKNOWN_WORD!r}"
    stops = sorted(stop_words.intersection(words))
    if stops:
        return f"place {name!r} holds the stop word {stops[0]!r}: saying it would halt the robot"
    if " ".join(words) in {HOME, "home"}:
        return f"place {name!r} sounds like 'go home' or 'go to start', the start pose"
    return None


def _places(names: object, stop_words: frozenset[str]) -> frozenset[str]:
    """``names`` as a frozenset of place names, checked as :class:`VoiceSettings` documents, and
    ``stop_words`` checked against the task phrases' words.

    Raises:
        ValueError: Not a collection of names, a name voice cannot take, two names alike once
            normalised, or a stop word that is a word of a task phrase.
    """
    if isinstance(names, str | bytes) or not isinstance(names, Iterable):
        raise ValueError(f"VoiceSettings places must be a collection of names, got {names!r}.")
    shared = stop_words & TASK_WORDS
    if shared:
        raise ValueError(
            f"VoiceSettings stop_words must not be words of a task phrase, got {sorted(shared)}."
        )
    found = frozenset(names)
    for _, problem in place_problems(found, stop_words):
        raise ValueError(f"VoiceSettings places: {problem}.")
    return found


def place_problems(
    names: Iterable[object], stop_words: frozenset[str] = STOP_WORDS
) -> list[tuple[object, str]]:
    """Each of ``names`` voice cannot take as a place, with why, in sorted order: its
    :func:`place_name_problem`, or that it sounds the same as a name before it (equal once
    normalised). An empty list when voice can take them all."""
    problems: list[tuple[object, str]] = []
    said: dict[str, object] = {}
    for name in sorted(names, key=str):
        problem = place_name_problem(name, stop_words)
        if problem is None:
            spoken = normalise(str(name))
            if spoken in said:
                problem = f"places {said[spoken]!r} and {name!r} sound the same"
            else:
                said[spoken] = name
        if problem is not None:
            problems.append((name, problem))
    return problems


def _stop_words(words: object) -> frozenset[str]:
    """``words`` as a frozenset of stop words, checked as :class:`VoiceSettings` documents (the wake
    word is checked against them by the settings).

    Raises:
        ValueError: Not a collection of single normalised words, empty, or sharing a word with a
            command phrase.
    """
    if isinstance(words, str | bytes) or not isinstance(words, Iterable):
        raise ValueError(f"VoiceSettings stop_words must be a collection of words, got {words!r}.")
    found = frozenset(words)
    if not found:
        raise ValueError("VoiceSettings stop_words must name at least one word.")
    for word in found:
        if not isinstance(word, str) or normalise(word) != word or len(word.split()) != 1:
            raise ValueError(
                f"VoiceSettings stop_words must be single lower-case words, got {word!r}."
            )
    shared = found & COMMAND_WORDS
    if shared:
        raise ValueError(
            f"VoiceSettings stop_words must not be words of a command, got {sorted(shared)}."
        )
    unknown = normalise(UNKNOWN_WORD)
    if unknown in found:
        raise ValueError(
            f"VoiceSettings stop_words must not hold {unknown!r}: a recogniser hears noise as "
            f"{UNKNOWN_WORD!r}."
        )
    return found

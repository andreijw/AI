"""rl_hardware.voice.intents: a recognised transcript to a typed intent, on text alone."""

import pytest

from rl_hardware.voice.intents import (
    COMMAND_WORDS,
    DEFAULT_WAKE_WORD,
    HOME,
    MOVING_INTENTS,
    STOP_WORDS,
    TASK_WORDS,
    VOCABULARY,
    Direction,
    Explore,
    GoTo,
    Lights,
    Move,
    Resume,
    Stop,
    grammar_words,
    is_stop,
    normalise,
    parse_intent,
)

PHRASES = [
    ("robot forward", Move(Direction.FORWARD)),
    ("robot go forward", Move(Direction.FORWARD)),
    ("robot ahead", Move(Direction.FORWARD)),
    ("robot back", Move(Direction.BACK)),
    ("robot backward", Move(Direction.BACK)),
    ("robot go back", Move(Direction.BACK)),
    ("robot reverse", Move(Direction.BACK)),
    ("robot turn left", Move(Direction.LEFT)),
    ("robot left", Move(Direction.LEFT)),
    ("robot turn right", Move(Direction.RIGHT)),
    ("robot right", Move(Direction.RIGHT)),
    ("robot lights on", Lights(on=True)),
    ("robot light on", Lights(on=True)),
    ("robot turn on the lights", Lights(on=True)),
    ("robot turn the lights on", Lights(on=True)),
    ("robot lights off", Lights(on=False)),
    ("robot light off", Lights(on=False)),
    ("robot turn off the lights", Lights(on=False)),
    ("robot turn the lights off", Lights(on=False)),
    ("robot resume", Resume()),
]


@pytest.mark.parametrize("text, intent", PHRASES)
def test_each_phrase_maps_to_its_intent(text, intent):
    assert parse_intent(text) == intent, f"{text!r} should parse to {intent}"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello there",
        "robot",
        "robot dance",
        "robot forward two metres",  # extra words are not the nearest command
        "robot turn",
        "robot go",  # "go" is not a resume: too easily heard, and the dangerous direction
        "robot lights",
        "forward",  # no wake word
        "lights on",
        "please robot forward",  # the wake word starts the utterance
    ],
)
def test_unknown_speech_and_a_missing_wake_word_give_no_intent(text):
    assert parse_intent(text) is None, f"{text!r} should give no intent"


@pytest.mark.parametrize(
    "text",
    [
        "stop",
        "halt",
        "freeze",
        "robot stop",
        "go forward no stop",  # stop wins anywhere, over a drive command in the same utterance
        "robot forward stop",
        "STOP!",
        "please   stop now",
    ],
)
def test_a_stop_word_anywhere_is_a_stop_without_the_wake_word(text):
    assert is_stop(text), f"{text!r} holds a stop word"
    assert parse_intent(text) == Stop(), f"{text!r} should parse to Stop"


@pytest.mark.parametrize("text", ["robot forward", "stopwatch", "unstoppable", "halting", ""])
def test_words_that_only_contain_a_stop_word_are_not_a_stop(text):
    assert not is_stop(text), f"{text!r} holds no stop word as a whole word"


def test_normalise_lowers_strips_punctuation_and_collapses_spaces():
    assert normalise("  Robot,  Turn LEFT!! ") == "robot turn left"
    assert normalise("Lights-on.") == "lights on"


def test_punctuation_and_case_do_not_change_the_intent():
    assert parse_intent("Robot, turn LEFT!") == Move(Direction.LEFT)


def test_another_wake_word_replaces_the_default():
    assert parse_intent("computer forward", wake_word="computer") == Move(Direction.FORWARD)
    assert parse_intent("robot forward", wake_word="computer") is None, (
        "the default wake word no longer wakes it"
    )
    assert parse_intent("hey you lights on", wake_word="Hey you") == Lights(on=True), (
        "a wake word of two words, normalised like the text"
    )


@pytest.mark.parametrize("wake_word", [None, ""])
def test_without_a_wake_word_the_bare_phrase_is_enough(wake_word):
    assert parse_intent("forward", wake_word=wake_word) == Move(Direction.FORWARD)
    assert parse_intent("robot forward", wake_word=wake_word) is None, (
        "without a wake word, 'robot' is an extra word"
    )


def test_the_vocabulary_holds_every_word_the_grammar_can_use():
    words = {word for text, _ in PHRASES for word in text.split()}
    assert words | STOP_WORDS <= VOCABULARY, f"missing: {sorted(words | STOP_WORDS - VOCABULARY)}"
    assert "go" in VOCABULARY and "dance" not in VOCABULARY


def test_the_command_words_are_the_phrases_words_without_wake_or_stop_words():
    assert {word for text, _ in PHRASES for word in text.split()[1:]} == COMMAND_WORDS
    assert COMMAND_WORDS.isdisjoint(STOP_WORDS) and DEFAULT_WAKE_WORD not in COMMAND_WORDS


# --- Configurable stop words ----------------------------------------------------------------------


def test_other_stop_words_replace_the_default_ones():
    words = frozenset({"whoa", "enough"})
    assert is_stop("whoa there", words) and is_stop("ENOUGH!", words)
    assert not is_stop("stop", words), "the default stop words no longer stop"
    assert parse_intent("robot forward whoa", stop_words=words) == Stop()
    assert parse_intent("stop", stop_words=words) is None
    assert parse_intent("robot forward", stop_words=words) == Move(Direction.FORWARD)


# --- The grammar a recogniser is limited to ------------------------------------------------------


def test_the_vocabulary_is_the_grammar_of_the_default_wake_and_stop_words():
    assert grammar_words(DEFAULT_WAKE_WORD) == VOCABULARY
    assert grammar_words() == VOCABULARY


def test_the_grammar_follows_the_wake_word():
    words = grammar_words("Hey, Rover")
    assert {"hey", "rover"} <= words, "the wake word's words, normalised as the parser does"
    assert "robot" not in words, "the default wake word is no longer heard"
    assert words >= COMMAND_WORDS | STOP_WORDS


def test_the_grammar_follows_the_stop_words():
    words = grammar_words("robot", frozenset({"whoa"}))
    assert "whoa" in words
    assert STOP_WORDS.isdisjoint(words), "a stop word that no longer stops is not listened for"


# --- Task phrases: only when a task list listens ---------------------------------------------------

PLACES = frozenset({"kitchen", "Living-Room", "back"})


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("robot go to kitchen", GoTo("kitchen")),
        ("Robot, go to the living room", None),
        ("robot go to living room", GoTo("Living-Room")),
        ("robot go home", GoTo(HOME)),
        ("robot go to start", GoTo(HOME)),
        ("robot explore", Explore()),
        ("robot explore again", Explore()),
        ("robot go to kitchen now", None),
        ("robot go to garage", None),
        ("go to kitchen", None),
        ("robot kitchen", None),
        ("robot go kitchen", None),
        ("robot go to back", GoTo("back")),
        ("robot go back", Move(Direction.BACK)),
        ("robot go to kitchen stop", Stop()),
    ],
)
def test_with_places_the_task_phrases_are_commands(text, intent):
    assert parse_intent(text, places=PLACES) == intent, text


@pytest.mark.parametrize(
    "text", ["robot go to kitchen", "robot go home", "robot go to start", "robot explore"]
)
def test_without_places_no_task_phrase_is_a_command(text):
    assert parse_intent(text) is None, "no task list listens: the grammar is as it was"


def test_with_no_places_named_go_home_and_explore_are_still_commands():
    assert parse_intent("robot go home", places=frozenset()) == GoTo(HOME)
    assert parse_intent("robot explore", places=frozenset()) == Explore()
    assert parse_intent("robot go to kitchen", places=frozenset()) is None


def test_home_is_the_start_pose_s_name():
    assert HOME == "start"


def test_the_moving_intents_are_the_ones_that_can_set_the_robot_moving():
    assert (Resume, Move, GoTo, Explore) == MOVING_INTENTS


def test_the_grammar_with_places_holds_the_task_words_and_the_places_words():
    words = grammar_words(places=PLACES)
    assert words == VOCABULARY | TASK_WORDS | {"kitchen", "living", "room", "back"}
    assert {"go", "to", "home", "start", "explore", "again"} == TASK_WORDS
    assert grammar_words(places=None) == VOCABULARY, "unchanged without a task list"

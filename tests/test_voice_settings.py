"""rl_hardware.voice.settings: the settings' checks and defaults, and the one rule they give, a
transcript to what voice acts on."""

import math

import pytest

from rl_hardware.voice.intents import (
    STOP_WORDS,
    VOCABULARY,
    Direction,
    GoTo,
    Lights,
    Move,
    Stop,
    grammar_words,
)
from rl_hardware.voice.settings import MAX_LEASE_NS, VoiceSettings, place_name_problem
from rl_hardware.voice.speech import Transcript

MS = 1_000_000


@pytest.mark.parametrize(
    "field, value",
    [
        ("forward_speed", 0.0),
        ("forward_speed", math.nan),
        ("forward_speed", math.inf),
        ("turn_rate", -1.0),
        ("move_lease_ns", 0),
        ("turn_lease_ns", 1.5e9),
        ("max_lag_ns", True),
        ("min_confidence", 1.5),
        ("min_confidence", -0.1),
        ("min_confidence", math.nan),
        ("move_lease_ns", MAX_LEASE_NS + 1),
        ("turn_lease_ns", MAX_LEASE_NS + 1),
        ("allow_unscored", 1),
        ("allow_unscored", "yes"),
        ("wake_word", None),
        ("wake_word", ""),
        ("wake_word", " ?! "),
        ("wake_word", "robot stop"),
        ("wake_word", "Halt"),
        ("stop_words", frozenset()),
        ("stop_words", "stop"),  # a string is not a set of words
        ("stop_words", frozenset({"Stop"})),  # not normalised
        ("stop_words", frozenset({"stop now"})),  # one word each
        ("stop_words", frozenset({""})),
        ("stop_words", frozenset({3})),
        ("stop_words", frozenset({"robot"})),  # the wake word would halt every command
        ("stop_words", frozenset({"stop", "back"})),  # "robot back" would halt
        ("stop_words", frozenset({"lights"})),
        ("stop_words", frozenset({"unk"})),  # what a recogniser hears in noise ("[unk]")
    ],
)
def test_settings_refuse_values_out_of_range(field, value):
    with pytest.raises(ValueError, match=field):
        VoiceSettings(**{field: value})


def test_a_lease_of_exactly_the_maximum_is_accepted():
    settings = VoiceSettings(move_lease_ns=MAX_LEASE_NS, turn_lease_ns=MAX_LEASE_NS)
    assert MAX_LEASE_NS == 3000 * MS, "the approved bound: 3 s, 0.6 m at the default speed"
    assert settings.move_lease_ns == settings.turn_lease_ns == MAX_LEASE_NS


def test_the_default_settings_are_the_agreed_ones():
    settings = VoiceSettings()
    assert settings.forward_speed == 0.2 and settings.turn_rate == pytest.approx(math.pi / 4)
    assert (settings.move_lease_ns, settings.turn_lease_ns) == (3000 * MS, 2000 * MS)
    assert settings.min_confidence == 0.6 and settings.allow_unscored is False
    assert settings.wake_word == "robot" and settings.max_lag_ns == 250 * MS
    assert settings.stop_words == STOP_WORDS == {"stop", "halt", "freeze"}


def test_settings_take_stop_words_from_any_collection_of_words():
    assert VoiceSettings(stop_words=["whoa", "enough"]).stop_words == frozenset({"whoa", "enough"})


def test_a_wake_word_holding_a_configured_stop_word_is_refused_by_the_settings():
    with pytest.raises(ValueError, match="wake_word"):
        VoiceSettings(wake_word="hey whoa", stop_words=frozenset({"whoa"}))
    assert VoiceSettings(wake_word="halt", stop_words=frozenset({"whoa"})).wake_word == "halt"


# --- What the gate lets through: a stop is believed, a move must convince ------------------------

INTENT_CASES = [
    (Transcript("stop", None, False, 0), Stop()),  # a partial, unscored stop
    (Transcript("robot forward stop", 0.1, True, 0), Stop()),
    (Transcript("robot forward", 0.9, True, 0), Move(Direction.FORWARD)),
    (Transcript("robot forward", 0.9, False, 0), None),  # a partial moves nothing
    (Transcript("robot forward", 0.5, True, 0), None),  # not confident enough
    (Transcript("robot forward", None, True, 0), None),  # unscored
    (Transcript("forward", 0.9, True, 0), None),  # no wake word
    (Transcript("robot lights on", 0.6, True, 0), Lights(on=True)),
]


@pytest.mark.parametrize("transcript, intent", INTENT_CASES)
def test_the_settings_say_which_intent_a_transcript_would_be_acted_on_as(transcript, intent):
    assert VoiceSettings().intent_of(transcript) == intent


def test_the_gate_follows_the_settings():
    settings = VoiceSettings(wake_word="rover", stop_words=frozenset({"whoa"}), allow_unscored=True)
    assert settings.intent_of(Transcript("rover forward", None, True, 0)) == Move(Direction.FORWARD)
    assert settings.intent_of(Transcript("whoa", None, False, 0)) == Stop()
    assert settings.intent_of(Transcript("stop", 1.0, True, 0)) is None


# --- Places: what a task list can be asked to go to -----------------------------------------------


def test_without_places_the_settings_hear_no_task():
    settings = VoiceSettings()
    assert settings.places is None and settings.vocabulary == VOCABULARY
    assert settings.intent_of(Transcript("robot go home", 0.9, True, 0)) is None


def test_with_places_the_settings_hear_a_go_to_and_listen_for_its_words():
    settings = VoiceSettings(places={"kitchen", "dock"})
    assert settings.places == frozenset({"kitchen", "dock"})
    assert settings.vocabulary == grammar_words(places=settings.places)
    assert settings.intent_of(Transcript("robot go to dock", 0.9, True, 0)) == GoTo("dock")


@pytest.mark.parametrize(
    ("name", "why"),
    [
        ("#", "no word"),
        ("stop sign", "stop word"),
        ("[unk]", "unk"),
        ("start", "sounds like 'go home'"),
        ("Home", "sounds like 'go home'"),
        ("kitchen 2", "letters"),
        ("café", "letters"),
    ],
)
def test_a_place_name_voice_could_not_take_is_refused_with_the_rule(name, why):
    problem = place_name_problem(name)
    assert problem is not None and why in problem, problem
    with pytest.raises(ValueError, match="place"):
        VoiceSettings(places={name})


@pytest.mark.parametrize("name", ["back", "resume", "robot", "living-room", "Bob's desk"])
def test_command_words_and_the_wake_word_may_name_a_place(name):
    assert place_name_problem(name) is None
    VoiceSettings(places={name})


def test_a_place_name_is_checked_against_the_configured_stop_words():
    assert place_name_problem("stop sign", frozenset({"whoa"})) is None
    with pytest.raises(ValueError, match="whoa"):
        VoiceSettings(places={"whoa there"}, stop_words={"whoa"})


def test_two_place_names_that_sound_the_same_are_refused():
    with pytest.raises(ValueError, match="same"):
        VoiceSettings(places={"living-room", "Living Room"})


@pytest.mark.parametrize("word", ["home", "explore", "again", "to", "start"])
def test_with_places_a_stop_word_may_not_be_a_word_of_a_task_phrase(word):
    VoiceSettings(stop_words={word})  # no task list: allowed as before
    with pytest.raises(ValueError, match="task"):
        VoiceSettings(stop_words={word}, places=frozenset())


def test_places_must_be_a_collection_of_names():
    with pytest.raises(ValueError, match="collection"):
        VoiceSettings(places="kitchen")

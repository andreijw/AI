"""rl_hardware.voice.vosk_recognizer: Vosk's JSON to transcripts, with a fake Kaldi recogniser and a
fake vosk module in CI, and the real model where RL_VOSK_MODEL names it.

The fakes return the JSON the real library returned on the Jetson (tests/vosk_fixtures.py); the
contract test below checks, where the model is, that the real recogniser still returns exactly the
keys the adapter parses.
"""

import importlib.machinery
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from rl_hardware.audio.microphone import DEFAULT_FORMAT, FRAME_SAMPLES, AudioFormat, AudioFrame
from rl_hardware.audio.pcm import to_pcm, tone, white_noise
from rl_hardware.audio.virtual_microphone import VirtualMicrophone
from rl_hardware.drive import DifferentialDrive, DriveParams
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard
from rl_hardware.voice.intents import grammar_words, is_stop, parse_intent
from rl_hardware.voice.listener import VoiceListener, listen
from rl_hardware.voice.settings import VoiceSettings
from rl_hardware.voice.speech import SpeechRecognizer, Transcript
from rl_hardware.voice.vosk_recognizer import (
    VOICE_EXTRA,
    VoskRecognizer,
    grammar_json,
    open_vosk,
)
from rl_navigation.sim.odometry import WheelOdometry
from tests import vosk_fixtures as vosk_json
from tests.helpers import (
    NEEDS_VOICE_CLIPS_REASON,
    NEEDS_VOSK_MODEL_REASON,
    NEEDS_VOSK_REASON,
    VOICE_CLIPS_ENV,
    VOSK_MODEL_ENV,
    needs_vosk,
    needs_vosk_model,
    vosk_missing,
    vosk_model_dir,
)
from tests.voice_doubles import ClockMicrophone

MS = 1_000_000
S = 1_000_000_000
START_NS = 7 * S  # the first frame is not at 0 on the microphone's clock


class FakeKaldi:
    """A Kaldi recogniser that returns scripted JSON: each AcceptWaveform takes the next step, ``(1,
    a Result)`` or ``(0, a PartialResult)``; past the script, silence. Refuses the wrong getter."""

    def __init__(self, steps=(), final=vosk_json.RESULT_EMPTY):
        self.steps = list(steps)
        self.final = final
        self.accepted = []
        self.resets = 0
        self._last = None

    def AcceptWaveform(self, data):  # noqa: N802 - Vosk's name
        self.accepted.append(len(data))
        self._last = self.steps.pop(0) if self.steps else (0, vosk_json.PARTIAL_EMPTY)
        return self._last[0]

    def Result(self):  # noqa: N802
        assert self._last and self._last[0] == 1, "Result() asked for after a partial"
        return self._last[1]

    def PartialResult(self):  # noqa: N802
        assert self._last and self._last[0] == 0, "PartialResult() asked for after a final"
        return self._last[1]

    def FinalResult(self):  # noqa: N802
        return self.final

    def Reset(self):  # noqa: N802
        self.resets += 1


def quiet(n):
    return [(0, vosk_json.PARTIAL_EMPTY)] * n


class Frames:
    """Contiguous 20 ms frames of silence from START_NS."""

    def __init__(self, start_ns=START_NS, fmt=DEFAULT_FORMAT):
        self.index = 0
        self.start_ns = start_ns
        self.fmt = fmt

    def next(self, samples=FRAME_SAMPLES, pcm=None):
        first, self.index = self.index, self.index + samples
        return AudioFrame(
            bytes(self.fmt.bytes_for(samples)) if pcm is None else pcm,
            samples,
            self.start_ns + self.fmt.ns_at(first),
            self.start_ns + self.fmt.ns_at(self.index),
            "virtual",
        )


def feed(recognizer, frames, n):
    """Feed ``n`` frames; returns every transcript, and the last frame."""
    heard, frame = [], None
    for _ in range(n):
        frame = frames.next()
        heard.extend(recognizer.accept(frame))
    return heard, frame


# --- Partials ------------------------------------------------------------------------------------


def test_it_is_a_speech_recogniser():
    assert isinstance(VoskRecognizer(FakeKaldi()), SpeechRecognizer)


def test_a_partial_is_reported_once_however_often_vosk_repeats_it():
    kaldi = FakeKaldi([(0, vosk_json.PARTIAL_STOP)] * 12 + quiet(3))
    recognizer, frames = VoskRecognizer(kaldi), Frames()
    first = recognizer.accept(frames.next())
    assert first == [Transcript("stop", None, False, START_NS + 20 * MS)], (
        "a partial: no confidence, timed at the end of the frame that completed it"
    )
    heard, _ = feed(recognizer, frames, 14)
    assert heard == [], "the same partial again, and empty ones, report nothing"


def test_a_partial_heard_again_after_an_empty_one_is_reported_again():
    kaldi = FakeKaldi(
        [(0, vosk_json.PARTIAL_STOP), (0, vosk_json.PARTIAL_EMPTY), (0, vosk_json.PARTIAL_STOP)]
    )
    heard, _ = feed(VoskRecognizer(kaldi), Frames(), 3)
    assert [t.text for t in heard] == ["stop", "stop"], "two stops, two transcripts"


def test_every_final_forgets_the_last_partial_even_an_empty_final():
    kaldi = FakeKaldi(
        [(0, vosk_json.PARTIAL_STOP), (1, vosk_json.RESULT_EMPTY), (0, vosk_json.PARTIAL_STOP)]
    )
    heard, _ = feed(VoskRecognizer(kaldi), Frames(), 3)
    assert [(t.text, t.final) for t in heard] == [("stop", False), ("stop", False)], (
        "the empty final reports nothing, and the next utterance's stop is new"
    )


def test_a_partial_after_a_final_with_text_is_new():
    kaldi = FakeKaldi(
        [(0, vosk_json.PARTIAL_STOP), (1, vosk_json.RESULT_STOP), (0, vosk_json.PARTIAL_STOP)]
    )
    heard, _ = feed(VoskRecognizer(kaldi), Frames(), 3)
    assert [(t.text, t.final) for t in heard] == [("stop", False), ("stop", True), ("stop", False)]


def test_reset_forgets_the_utterance_and_the_last_partial():
    kaldi = FakeKaldi([(0, vosk_json.PARTIAL_STOP), (0, vosk_json.PARTIAL_STOP)])
    recognizer, frames = VoskRecognizer(kaldi), Frames()
    recognizer.accept(frames.next())
    recognizer.reset()
    assert kaldi.resets == 1
    assert [t.text for t in recognizer.accept(frames.next())] == ["stop"]


# --- Finals --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result, text, confidence",
    [
        (vosk_json.RESULT_ROBOT_FORWARD, "robot forward", 1.0),
        (vosk_json.RESULT_LIGHTS_ON, "robot lights on", 0.913914),
        (vosk_json.RESULT_HALT_GO_THE, "halt go the", 0.528596),
    ],
)
def test_a_finals_confidence_is_its_least_sure_word(result, text, confidence):
    heard, frame = feed(VoskRecognizer(FakeKaldi(quiet(4) + [(1, result)])), Frames(), 5)
    (final,) = heard
    assert (final.text, final.final, final.timestamp_ns) == (text, True, frame.end_ns)
    assert final.confidence == pytest.approx(confidence, abs=1e-9)


def test_a_final_without_its_words_has_no_confidence_and_no_speech_end():
    heard, _ = feed(VoskRecognizer(FakeKaldi([(1, '{"text": "stop"}')])), Frames(), 1)
    assert heard == [Transcript("stop", None, True, START_NS + 20 * MS, None)]


@pytest.mark.parametrize("empty", [vosk_json.RESULT_EMPTY, vosk_json.FINAL_EMPTY_COMPACT])
def test_an_empty_final_reports_nothing_however_it_is_spaced(empty):
    heard, _ = feed(VoskRecognizer(FakeKaldi([(1, empty)])), Frames(), 1)
    assert heard == []


def test_the_speech_end_is_the_last_words_end_on_the_microphones_clock():
    # The probe's two utterances: "stop" ends at 0.96 s, final at chunk 91; "robot forward" ends at
    # 4.29 s, final at chunk 247 (0-based): Vosk's times count from the recogniser's start.
    steps = quiet(91) + [(1, vosk_json.RESULT_STOP)] + quiet(155)
    steps += [(1, vosk_json.RESULT_ROBOT_FORWARD_LATER)]
    heard, _ = feed(VoskRecognizer(FakeKaldi(steps)), Frames(), 248)
    stop, forward = heard
    assert stop.speech_end_ns == START_NS + 960 * MS
    assert stop.timestamp_ns == START_NS + 92 * 20 * MS
    assert forward.speech_end_ns == START_NS + 4290 * MS
    assert forward.timestamp_ns - forward.speech_end_ns == 670 * MS, "the endpoint's delay"


def test_the_speech_end_counts_back_from_the_frame_that_completed_it():
    """Frame times may step (a backend's correction, lost audio): the speech end is placed relative to
    the latest frame, whose time is the freshest."""
    frames = Frames()
    recognizer = VoskRecognizer(FakeKaldi(quiet(91) + [(1, vosk_json.RESULT_STOP)]))
    feed(recognizer, frames, 50)
    frames.start_ns += 300 * MS  # the timeline jumps 300 ms
    (stop,), frame = feed(recognizer, frames, 42)
    assert stop.speech_end_ns == frame.end_ns - (92 * 20 - 960) * MS


def test_a_speech_end_after_the_audio_accepted_is_placed_at_the_frames_end():
    late = '{"result": [{"conf": 1.0, "end": 9.0, "start": 8.0, "word": "stop"}], "text": "stop"}'
    (stop,), frame = feed(VoskRecognizer(FakeKaldi([(1, late)])), Frames(), 1)
    assert stop.speech_end_ns == frame.end_ns


def test_finish_returns_the_utterance_that_never_endpointed():
    kaldi = FakeKaldi([(0, vosk_json.PARTIAL_ROBOT)], final=vosk_json.FINAL_THE_UNK)
    recognizer, frames = VoskRecognizer(kaldi), Frames()
    (partial,), frame = feed(recognizer, frames, 80)
    (final,) = recognizer.finish()
    assert (final.text, final.final, final.timestamp_ns) == ("the [unk]", True, frame.end_ns)
    assert final.confidence == pytest.approx(0.618587)
    assert final.speech_end_ns == START_NS + 1200 * MS
    kaldi.steps = [(0, vosk_json.PARTIAL_ROBOT)]
    assert [t.text for t in recognizer.accept(frames.next())] == ["robot"], (
        "finishing ends the utterance: the same partial is new again"
    )


def test_finish_with_nothing_heard_returns_nothing():
    assert VoskRecognizer(FakeKaldi(final=vosk_json.FINAL_EMPTY_COMPACT)).finish() == []


def test_unknown_speech_passes_through_and_is_no_command():
    heard, _ = feed(VoskRecognizer(FakeKaldi([(1, vosk_json.FINAL_UNK)])), Frames(), 1)
    assert [t.text for t in heard] == ["[unk]"]
    assert parse_intent("robot [unk]") is None
    assert parse_intent("[unk]") is None
    assert is_stop("stop [unk]")


# --- Errors --------------------------------------------------------------------------------------


def test_a_frame_whose_bytes_do_not_match_its_sample_count_is_refused():
    frame = Frames().next(pcm=bytes(10))
    with pytest.raises(ValueError, match="10 bytes"):
        VoskRecognizer(FakeKaldi()).accept(frame)


class Failing(FakeKaldi):
    def AcceptWaveform(self, data):  # noqa: N802
        raise Exception("Failed to process waveform")  # what vosk raises on -1


def test_vosks_failure_propagates_and_listen_halts_the_drive():
    clock = VirtualClock()
    params = DriveParams(
        max_wheel_speed=0.5,
        max_accel=1000.0,
        watchdog_ns=500 * MS,
        period_ns=20 * MS,
        odometry=WheelOdometry(wheel_base=0.2),
    )
    with DifferentialDrive.on_board(FakeMotorBoard(clock, 2), 0, 1, clock, params) as drive:
        listener = VoiceListener(drive, clock, post=lambda event: None)
        with pytest.raises(Exception, match="Failed to process waveform"):
            listen(ClockMicrophone(clock), VoskRecognizer(Failing()), listener)
        assert drive.halted


def test_json_that_is_not_an_object_is_an_error():
    with pytest.raises(ValueError, match="JSON object"):
        feed(VoskRecognizer(FakeKaldi([(0, '["partial"]')])), Frames(), 1)


# --- The grammar ---------------------------------------------------------------------------------


def test_the_grammar_is_the_sorted_words_and_unk():
    assert json.loads(grammar_json(frozenset({"stop", "robot", "go"}))) == [
        "go",
        "robot",
        "stop",
        "[unk]",
    ]


def test_an_empty_grammar_is_refused():
    with pytest.raises(ValueError, match="word"):
        grammar_json(frozenset())


# --- Opening the model (a fake vosk module) -------------------------------------------------------


class FakeVosk(types.ModuleType):
    """What open_vosk uses of the vosk module, recorded."""

    def __init__(self, missing=(), fail=False):
        super().__init__("vosk")
        self.__spec__ = importlib.machinery.ModuleSpec("vosk", None)  # found, as installed
        self.calls = []
        fake = self

        class Model:
            def __init__(self, *args, **kwargs):
                fake.calls.append(("Model", args, kwargs))
                if fail:
                    raise Exception("Failed to create a model")

            def vosk_model_find_word(self, word):
                return -1 if word in missing else 7

        class KaldiRecognizer(FakeKaldi):
            def __init__(self, model, rate, grammar):
                super().__init__()
                fake.calls.append(("KaldiRecognizer", rate, grammar))

            def SetWords(self, on):  # noqa: N802
                fake.calls.append(("SetWords", on))

        self.Model = Model
        self.KaldiRecognizer = KaldiRecognizer

    def SetLogLevel(self, level):  # noqa: N802
        self.calls.append(("SetLogLevel", level))


@pytest.fixture
def model_dir(tmp_path):
    path = tmp_path / "vosk-model-small-en-us-0.15"
    (path / "conf").mkdir(parents=True)
    (path / "conf" / "model.conf").write_text("--endpoint.rule2.min-trailing-silence=0.5\n")
    return path


def test_opening_loads_the_model_by_its_path_with_the_settings_grammar(monkeypatch, model_dir):
    fake = FakeVosk()
    monkeypatch.setitem(sys.modules, "vosk", fake)
    settings = VoiceSettings(wake_word="hey rover", stop_words=frozenset({"whoa"}))
    recognizer = open_vosk(model_dir, settings)
    assert isinstance(recognizer, VoskRecognizer)
    assert fake.calls[0] == ("SetLogLevel", -1), "Kaldi's log lines would flood stderr"
    assert fake.calls[1] == ("Model", (str(model_dir),), {}), "by its path, never by name or lang"
    name, rate, grammar = fake.calls[2]
    assert (name, rate) == ("KaldiRecognizer", 16_000)
    words = json.loads(grammar)
    assert words == [*sorted(grammar_words("hey rover", frozenset({"whoa"}))), "[unk]"]
    assert {"hey", "rover", "whoa"} <= set(words) and not {"robot", "stop"} & set(words)
    assert fake.calls[3] == ("SetWords", True)
    assert len(fake.calls) == 4, "nothing else: partial words on would delay the partials"


def test_the_default_settings_give_the_vocabulary(monkeypatch, model_dir):
    fake = FakeVosk()
    monkeypatch.setitem(sys.modules, "vosk", fake)
    open_vosk(str(model_dir))
    assert json.loads(fake.calls[2][2])[:-1] == sorted(grammar_words())


def test_with_places_the_grammar_holds_the_task_words_and_the_place_names(monkeypatch, model_dir):
    fake = FakeVosk()
    monkeypatch.setitem(sys.modules, "vosk", fake)
    settings = VoiceSettings(places=frozenset({"living-room"}))
    open_vosk(str(model_dir), settings)
    words = json.loads(fake.calls[2][2])[:-1]
    assert words == sorted(settings.vocabulary)
    assert {"go", "to", "home", "explore", "living", "room"} <= set(words)


def test_a_word_the_model_does_not_know_is_refused_by_name(monkeypatch, model_dir):
    monkeypatch.setitem(sys.modules, "vosk", FakeVosk(missing={"rover", "whoa"}))
    settings = VoiceSettings(wake_word="hey rover", stop_words=frozenset({"whoa"}))
    with pytest.raises(ValueError, match=r"\['rover', 'whoa'\]"):
        open_vosk(model_dir, settings)


def test_a_model_vosk_cannot_load_is_named(monkeypatch, model_dir):
    monkeypatch.setitem(sys.modules, "vosk", FakeVosk(fail=True))
    with pytest.raises(RuntimeError, match=f"{model_dir.name}.*Failed to create a model"):
        open_vosk(model_dir)


@pytest.mark.parametrize("make", ["missing", "file", "no_conf"])
def test_a_directory_that_is_no_model_is_refused_before_vosk_is_imported(
    monkeypatch, tmp_path, make
):
    monkeypatch.setitem(sys.modules, "vosk", None)  # an import would fail loudly
    path = tmp_path / "model"
    if make == "file":
        path.write_text("")
    elif make == "no_conf":
        path.mkdir()
    with pytest.raises(FileNotFoundError, match="vosk-model-small-en-us-0.15.zip") as error:
        open_vosk(path)
    assert str(path) in str(error.value)


def test_without_the_voice_extra_the_error_names_it(monkeypatch, model_dir):
    monkeypatch.setitem(sys.modules, "vosk", None)
    with pytest.raises(ImportError, match=r"rl-hardware\[voice\]"):
        open_vosk(model_dir)
    assert "rl-hardware[voice]" in VOICE_EXTRA


def test_a_rate_other_than_16_khz_is_refused(monkeypatch, model_dir):
    monkeypatch.setitem(sys.modules, "vosk", FakeVosk())
    with pytest.raises(ValueError, match="16000"):
        open_vosk(model_dir, fmt=AudioFormat(8000))


# --- The markers ---------------------------------------------------------------------------------


def test_ci_has_no_vosk_model():
    """CI installs no vosk and has no model or clips: the variables may not be set there."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        pytest.skip("only asserted on CI")
    assert VOSK_MODEL_ENV not in os.environ and VOICE_CLIPS_ENV not in os.environ
    assert vosk_missing()


def test_the_markers_skip_where_vosk_cannot_be_imported(monkeypatch, model_dir):
    monkeypatch.setenv(VOSK_MODEL_ENV, str(model_dir))
    monkeypatch.setitem(sys.modules, "vosk", None)
    assert vosk_missing() and vosk_model_dir() is None


def test_the_model_marker_needs_a_model_directory(monkeypatch, tmp_path, model_dir):
    monkeypatch.setitem(sys.modules, "vosk", FakeVosk())  # installed, as far as the marker sees
    monkeypatch.delenv(VOSK_MODEL_ENV, raising=False)
    assert vosk_model_dir() is None
    monkeypatch.setenv(VOSK_MODEL_ENV, str(tmp_path / "nothing"))
    assert vosk_model_dir() is None
    monkeypatch.setenv(VOSK_MODEL_ENV, str(model_dir))
    assert vosk_model_dir() == str(model_dir)


def test_the_skip_reasons_say_what_to_install_or_set():
    assert "rl-hardware[voice]" in NEEDS_VOSK_REASON
    assert VOSK_MODEL_ENV in NEEDS_VOSK_MODEL_REASON
    assert VOICE_CLIPS_ENV in NEEDS_VOICE_CLIPS_REASON


# --- The real library ----------------------------------------------------------------------------


@needs_vosk
def test_the_real_library_has_what_the_adapter_calls():
    import vosk

    recognizer = vosk.KaldiRecognizer
    assert callable(recognizer.AcceptWaveform) and callable(recognizer.PartialResult)
    assert callable(recognizer.Result) and callable(recognizer.FinalResult)
    assert callable(recognizer.Reset) and callable(recognizer.SetWords)
    assert callable(vosk.Model.vosk_model_find_word)
    assert callable(vosk.SetLogLevel)


@pytest.fixture(scope="module")
def real_recognizer():
    """The real model with the default grammar, opened once for the module."""
    return open_vosk(Path(vosk_model_dir() or ""))


def _pcm(signal):
    return to_pcm(np.asarray(signal, dtype=np.float32))[0]


def _decode_raw(recognizer, signal):
    """Feed ``signal`` to the real Kaldi recogniser behind ``recognizer``; returns every JSON reply."""
    kaldi, pcm, replies = recognizer.kaldi, _pcm(signal), []
    step = DEFAULT_FORMAT.bytes_for(FRAME_SAMPLES)
    for i in range(0, len(pcm), step):
        if kaldi.AcceptWaveform(pcm[i : i + step]):
            replies.append(json.loads(kaldi.Result()))
        else:
            replies.append(json.loads(kaldi.PartialResult()))
    replies.append(json.loads(kaldi.FinalResult()))
    return replies


@needs_vosk_model
def test_contract_the_real_recogniser_returns_exactly_the_keys_the_adapter_parses(
    real_recognizer,
):
    """Steady noise is decoded as words (the probe heard "halt" in it), so it gives partials, a final
    with words, and empty ones: every shape the adapter parses."""
    real_recognizer.reset()
    noise = white_noise(10.0, 16_000, 300 / 32768, np.random.default_rng(0))
    replies = _decode_raw(real_recognizer, noise)
    worded = 0
    for reply in replies:
        if "partial" in reply:
            assert set(reply) == {"partial"} and isinstance(reply["partial"], str)
            continue
        assert isinstance(reply["text"], str)
        if not reply["text"]:
            assert set(reply) == {"text"}, reply
            continue
        worded += 1
        assert set(reply) == {"text", "result"}, reply
        for word in reply["result"]:
            assert set(word) == {"conf", "end", "start", "word"}, word
            assert all(isinstance(word[k], float) for k in ("conf", "end", "start"))
            assert 0.0 <= word["conf"] <= 1.0 and word["start"] <= word["end"]
    assert worded, "no final with words: the noise did not exercise the word list"
    real_recognizer.reset()


@needs_vosk_model
@pytest.mark.parametrize("make", ["silence", "tone"])
def test_silence_and_a_tone_are_no_command(real_recognizer, make):
    real_recognizer.reset()
    clock = VirtualClock()
    mic = VirtualMicrophone(clock)
    if make == "tone":
        mic.play(tone(1000.0, 1.0, 16_000, amplitude=0.3), 500 * MS)
    settings = VoiceSettings()
    heard = [t for _ in range(300) for t in real_recognizer.accept(mic.read(FRAME_SAMPLES))]
    heard += real_recognizer.finish()
    assert [settings.intent_of(t) for t in heard if settings.intent_of(t)] == [], heard


@needs_vosk_model
def test_ten_seconds_of_audio_decode_faster_than_real_time(real_recognizer):
    """The listener's lag guard assumes the recogniser keeps up with the microphone."""
    real_recognizer.reset()
    noise = _pcm(white_noise(10.0, 16_000, 300 / 32768, np.random.default_rng(1)))
    frames = Frames()
    step = DEFAULT_FORMAT.bytes_for(FRAME_SAMPLES)
    started = time.perf_counter()
    for i in range(0, len(noise), step):
        real_recognizer.accept(frames.next(pcm=noise[i : i + step]))
    elapsed = time.perf_counter() - started
    assert elapsed < 10.0, f"10 s of audio took {elapsed:.1f} s to decode"
    real_recognizer.reset()

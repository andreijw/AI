"""Speech recognition with Vosk (Kaldi), offline on the CPU, behind the recogniser seam.

:func:`open_vosk` loads a Vosk model from its directory and returns a :class:`VoskRecognizer`, a
:class:`~rl_hardware.voice.speech.SpeechRecognizer` limited to the grammar's words
(:func:`~rl_hardware.voice.intents.grammar_words` of the settings' wake word and stop words, plus
``[unk]`` for any other speech, :func:`grammar_json`). Every word is checked against the model's
vocabulary when it opens: Vosk silently drops a grammar word it does not know, and a stop word it can
never hear would be a stop that never comes. The model is loaded by its path only, never by
``model_name`` or ``lang``, which download from the network.

**What it reports.** Each frame goes to Kaldi's ``AcceptWaveform``. While an utterance goes on, a
partial hypothesis (``final=False``, no confidence) is reported when it changes: Vosk repeats the
same partial on every frame, and the adapter remembers the last partial it saw, empty ones included,
forgetting it at every final (empty finals too) and on :meth:`~VoskRecognizer.reset`, so "stop",
then nothing, then "stop" is two stops. When Vosk decides the utterance has ended (its endpoint), the
final result is reported with ``confidence`` the least of its words' (one doubtful word is enough to
turn "robot back" into "robot left", which a mean would hide) and ``speech_end_ns``, when its last
word ended, on the microphone's clock; a final with no text (silence, a tone) reports nothing.
``[unk]`` stays in the text, so an utterance holding it parses as no command. Vosk's JSON is parsed,
never compared as a string: its spacing differs between calls.

**How late.** Measured on the Jetson Orin Nano with the small English model and this grammar
(2026-12-11, synthetic speech, not yet a real voice: TESTING.md ``VOICE-3`` and ``VOICE-4``): Vosk
decodes in blocks of 240 ms, and its endpoint, the final, comes 0.7 to 1.0 s after the last word ends.
Partials change only with those blocks; with partial words off, as here, a partial holding "stop"
came with the block that held the word's end. With ``SetPartialWords(True)`` partials came only 0.6
to 1.2 s after a word, and for "stop" not before the final, so the adapter leaves it off. **A spoken
stop is not instant**: it acts when a partial holding it arrives, and at worst with the final, up to
about 1 s after the word. The physical stop and the drive's watchdog are the safety path; the voice
stop adds to them. Speech that is no command (``[unk]``) may not endpoint for 5 s, and steady noise
can be heard as a word with full confidence (white noise as "halt": a false stop, the safe
direction). Decoding took about 1.1 ms per 20 ms frame (real-time factor 0.06) and the process about
180 MB of memory with the model loaded.

**The voice extra.** ``vosk`` is imported when a model is opened, never when this module is imported
(``pip install "rl-hardware[voice]"``, Linux). The model is a separate download (docs/usage.md,
Speech recognition with Vosk).

Standard library, and vosk when opened.
"""

import json
import os
from pathlib import Path
from typing import Any, Protocol

from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat, AudioFrame
from rl_hardware.voice.dispatcher import VoiceSettings
from rl_hardware.voice.intents import UNKNOWN_WORD, grammar_words
from rl_hardware.voice.speech import Transcript

#: How to install what :func:`open_vosk` needs.
VOICE_EXTRA = 'pip install "rl-hardware[voice]"'
#: The model the docs download, and the file that marks a model's directory.
MODEL_NAME = "vosk-model-small-en-us-0.15"
_MODEL_MARKER = Path("conf") / "model.conf"
_DOWNLOAD = (
    f"download and unpack https://alphacephei.com/vosk/models/{MODEL_NAME}.zip "
    "(docs/usage.md, Speech recognition with Vosk)"
)


class KaldiLike(Protocol):
    """What the adapter calls of ``vosk.KaldiRecognizer`` (Vosk's own names)."""

    def AcceptWaveform(self, data: bytes) -> int:  # noqa: N802 - Vosk's name
        """Take 16-bit PCM; 1 when an utterance has ended (its result is ready), else 0."""
        ...

    def Result(self) -> str:  # noqa: N802
        """The ended utterance, as JSON."""
        ...

    def PartialResult(self) -> str:  # noqa: N802
        """The utterance so far, as JSON."""
        ...

    def FinalResult(self) -> str:  # noqa: N802
        """End the utterance now and return it, as JSON."""
        ...

    def Reset(self) -> None:  # noqa: N802
        """Drop the utterance in progress."""
        ...


def grammar_json(words: frozenset[str]) -> str:
    """The grammar Vosk takes: ``words`` sorted, as single-word phrases so any order decodes (the
    phrase table stays the parser's), and ``[unk]`` for anything else.

    Raises:
        ValueError: No words.
    """
    if not words:
        raise ValueError("A grammar needs at least one word.")
    return json.dumps([*sorted(words), UNKNOWN_WORD])


def _parse(reply: str) -> dict[str, Any]:
    parsed = json.loads(reply)
    if not isinstance(parsed, dict):
        raise ValueError(f"Vosk returned {reply!r}, not a JSON object.")
    return parsed


class VoskRecognizer:
    """A :class:`~rl_hardware.voice.speech.SpeechRecognizer` over a Kaldi recogniser; see the
    module's notes. :func:`open_vosk` makes one from a model.

    Args:
        kaldi: The recogniser (``vosk.KaldiRecognizer``, words on); tests pass a fake.
        fmt: The frames' format.
    """

    def __init__(self, kaldi: KaldiLike, fmt: AudioFormat = DEFAULT_FORMAT) -> None:
        self._kaldi = kaldi
        self._format = fmt
        self._partial = ""  # the last partial seen, empty included
        self._accepted = 0  # samples given to Kaldi since it was made: its word times count them
        self._last_end_ns: int | None = None

    @property
    def kaldi(self) -> KaldiLike:
        """The Kaldi recogniser behind it."""
        return self._kaldi

    def accept(self, frame: AudioFrame) -> list[Transcript]:
        """Give ``frame`` to Kaldi; return a changed partial, or the final of an utterance that ended.

        Raises:
            ValueError: The frame's bytes do not hold its sample count, or Vosk's reply is no JSON
                object.
            Exception: Vosk failed to process the audio.
        """
        expected = self._format.bytes_for(frame.sample_count)
        if len(frame.pcm) != expected:
            raise ValueError(
                f"A frame of {frame.sample_count} samples must hold {expected} bytes, "
                f"got {len(frame.pcm)} bytes."
            )
        ended = self._kaldi.AcceptWaveform(frame.pcm)
        self._accepted += frame.sample_count
        self._last_end_ns = frame.end_ns
        if ended:
            return self._final(self._kaldi.Result(), frame.end_ns)
        text = str(_parse(self._kaldi.PartialResult()).get("partial", ""))
        changed = text != self._partial
        self._partial = text
        return [Transcript(text, None, False, frame.end_ns)] if text and changed else []

    def finish(self) -> list[Transcript]:
        """End the utterance in progress now (Kaldi's ``FinalResult``): at the end of a clip, where
        an utterance may not have reached its endpoint. Timed at the last frame's end."""
        return self._final(self._kaldi.FinalResult(), self._last_end_ns or 0)

    def reset(self) -> None:
        """Drop the utterance in progress and forget the last partial."""
        self._kaldi.Reset()
        self._partial = ""

    def _final(self, reply: str, time_ns: int) -> list[Transcript]:
        self._partial = ""
        result = _parse(reply)
        text = str(result.get("text", ""))
        if not text:
            return []
        words = result.get("result") or []
        if not words:
            return [Transcript(text, None, True, time_ns)]
        confidence = min(float(word["conf"]) for word in words)
        return [Transcript(text, confidence, True, time_ns, self._clock_time(words[-1], time_ns))]

    def _clock_time(self, word: dict[str, Any], now_ns: int) -> int:
        """When ``word`` ended, on the microphone's clock: counted back from the latest frame's end,
        since Kaldi's times count the samples it was given (across finals and resets). Samples lost
        after the word are not counted, so the end then comes out later than it was, and the delay
        after the speech shorter."""
        end = round(float(word["end"]) * self._format.sample_rate)
        return now_ns - self._format.ns_at(max(0, self._accepted - end))


def open_vosk(
    model_dir: str | os.PathLike[str],
    settings: VoiceSettings | None = None,
    fmt: AudioFormat = DEFAULT_FORMAT,
) -> VoskRecognizer:
    """A recogniser on the Vosk model in ``model_dir``, limited to the grammar of ``settings``' wake
    word and stop words (default :class:`~rl_hardware.voice.dispatcher.VoiceSettings`). Give the
    dispatcher the same settings, so the grammar and the parser agree.

    Raises:
        FileNotFoundError: ``model_dir`` is no model's directory (it has no ``conf/model.conf``);
            checked before vosk is imported.
        ImportError: vosk is not installed (the voice extra).
        ValueError: ``fmt`` is not 16 kHz, or the model does not know a grammar word.
        RuntimeError: Vosk could not load the model.
    """
    path = Path(model_dir)
    if not (path / _MODEL_MARKER).is_file():
        raise FileNotFoundError(
            f"{path} is no Vosk model's directory (no {_MODEL_MARKER}): {_DOWNLOAD}."
        )
    if fmt != DEFAULT_FORMAT:
        raise ValueError(
            f"The recogniser takes {DEFAULT_FORMAT.sample_rate} Hz audio, got {fmt.sample_rate} Hz."
        )
    try:
        import vosk
    except ImportError as error:
        raise ImportError(f"Speech recognition needs vosk: {VOICE_EXTRA}.") from error
    settings = settings or VoiceSettings()
    words = grammar_words(settings.wake_word, settings.stop_words)
    vosk.SetLogLevel(-1)  # Kaldi's log lines would flood stderr
    try:
        model = vosk.Model(str(path))  # by its path only: model_name and lang download
    except Exception as error:  # vosk raises a bare Exception
        raise RuntimeError(f"Vosk could not load the model in {path}: {error}") from error
    missing = sorted(word for word in words if model.vosk_model_find_word(word) == -1)
    if missing:
        raise ValueError(
            f"The model in {path} does not know {missing}: Vosk would never hear them."
        )
    kaldi = vosk.KaldiRecognizer(model, fmt.sample_rate, grammar_json(words))
    kaldi.SetWords(True)
    return VoskRecognizer(kaldi, fmt)

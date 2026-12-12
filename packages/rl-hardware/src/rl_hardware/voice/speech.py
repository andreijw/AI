"""The seam for a speech recogniser: audio frames in, transcripts out.

A :class:`SpeechRecognizer` takes the microphone's frames as they arrive and returns what it has
recognised so far: partial hypotheses while someone is speaking (``final=False``) and one final
result when an utterance ends. A streaming model fits it as it is; a model that transcribes a whole
utterance fits behind an adapter that finds where utterances end. The scripted stand-in for tests is
:class:`~rl_hardware.voice.fake_speech.ScriptedRecognizer`.

Standard library only.
"""

from typing import NamedTuple, Protocol, runtime_checkable

from rl_hardware.audio.microphone import AudioFrame


class Transcript(NamedTuple):
    """Recognised text.

    Attributes:
        text: What was heard, as the recogniser spells it.
        confidence: The recogniser's score in [0, 1], or None for a model that gives none.
        final: True for an utterance's result, False for a partial hypothesis while it goes on.
        timestamp_ns: When it was recognised, on the microphone's clock.
        speech_end_ns: When the last word heard ended, on the microphone's clock; None when the
            recogniser does not say.
    """

    text: str
    confidence: float | None
    final: bool
    timestamp_ns: int
    speech_end_ns: int | None = None


@runtime_checkable
class SpeechRecognizer(Protocol):
    """A recogniser fed one frame at a time."""

    def accept(self, frame: AudioFrame) -> list[Transcript]:
        """Take the next frame; return the transcripts it completes, in order (often none)."""
        ...

    def reset(self) -> None:
        """Forget the utterance in progress."""
        ...

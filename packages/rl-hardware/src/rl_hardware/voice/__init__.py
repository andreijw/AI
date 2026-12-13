"""Voice commands: a recogniser's transcripts turned into intents that drive a robot and its lights.

- :mod:`~rl_hardware.voice.speech`: the seam a speech recogniser plugs into (frames in, transcripts
  out), and :mod:`~rl_hardware.voice.fake_speech`, a scripted stand-in for tests and the virtual robot.
- :mod:`~rl_hardware.voice.intents`: the grammar, text to a typed intent.
- :mod:`~rl_hardware.voice.dispatcher`: the intents applied to a drive and a light, with a stop that
  does not depend on the model, and the listen loop.
- :mod:`~rl_hardware.voice.vosk_recognizer`: Vosk (Kaldi) behind the seam, offline on the CPU, limited
  to the grammar's words; vosk (the ``voice`` extra) is imported when a model is opened.
- :mod:`~rl_hardware.voice.cli`: ``python -m rl_hardware.voice`` (``devices``, ``transcribe`` and
  ``listen``, a dry run on a fake motor board or, with ``--drive``, the MOTORplate); NumPy, through
  the audio package.

This package imports nothing at load time. ``speech``, ``fake_speech``, ``intents`` and ``dispatcher``
are standard library only.
"""

"""Voice commands: a recogniser's transcripts turned into intents that drive a robot and its lights.

- :mod:`~rl_hardware.voice.speech`: the seam a speech recogniser plugs into (frames in, transcripts
  out), and :mod:`~rl_hardware.voice.fake_speech`, a scripted stand-in for tests and the virtual robot.
- :mod:`~rl_hardware.voice.intents`: the grammar, text to a typed intent.
- :mod:`~rl_hardware.voice.dispatcher`: the intents applied to a drive and a light, with a stop that
  does not depend on the model, and the listen loop.

Standard library only; this package imports nothing at load time.
"""

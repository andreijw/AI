"""Audio capture: :mod:`~rl_hardware.audio.microphone`, the interface a microphone implements
(blocking reads of 16-bit PCM frames at a sample rate, with their capture times on a clock), and
:mod:`~rl_hardware.audio.arecord_microphone`, the real microphone through ALSA's ``arecord``, both
standard library only; :mod:`~rl_hardware.audio.pcm`, PCM to and from float samples,
:mod:`~rl_hardware.audio.virtual_microphone`, a microphone on a virtual clock with the motors' noise,
:mod:`~rl_hardware.audio.wav`, 16-bit WAV files and playing one into a microphone, and
:mod:`~rl_hardware.audio.resample`, a clip from one sample rate to another, all NumPy.
Audio out: :mod:`~rl_hardware.audio.speaker`, the interface a speaker implements, the clips it plays
and the log of when the robot sounded, :mod:`~rl_hardware.audio.fake_speaker`, a speaker that
records what it is given, :mod:`~rl_hardware.audio.aplay_speaker`, the real speaker through ALSA's
``aplay``, and :mod:`~rl_hardware.audio.alsa`, what it shares with the microphone, all standard
library only; :mod:`~rl_hardware.audio.clips`, clips from
samples, WAV files and tones (NumPy).

This package imports nothing at load time.
"""

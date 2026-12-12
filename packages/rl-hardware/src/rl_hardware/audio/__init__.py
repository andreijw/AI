"""Audio capture: :mod:`~rl_hardware.audio.microphone`, the interface a microphone implements
(blocking reads of 16-bit PCM frames at a sample rate, with their capture times on a clock), and
:mod:`~rl_hardware.audio.arecord_microphone`, the real microphone through ALSA's ``arecord``, both
standard library only; :mod:`~rl_hardware.audio.pcm`, PCM to and from float samples,
:mod:`~rl_hardware.audio.virtual_microphone`, a microphone on a virtual clock with the motors' noise,
:mod:`~rl_hardware.audio.wav`, 16-bit WAV files and playing one into a microphone, and
:mod:`~rl_hardware.audio.resample`, a clip from one sample rate to another, all NumPy.

This package imports nothing at load time.
"""

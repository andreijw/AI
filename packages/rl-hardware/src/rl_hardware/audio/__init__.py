"""Audio capture: :mod:`~rl_hardware.audio.microphone`, the interface a microphone implements
(blocking reads of 16-bit PCM frames at a sample rate, with their capture times on a clock), standard
library only; :mod:`~rl_hardware.audio.pcm`, PCM to and from float samples, and
:mod:`~rl_hardware.audio.virtual_microphone`, a microphone on a virtual clock with the motors' noise,
both NumPy.

This package imports nothing at load time.
"""

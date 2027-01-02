"""Code for a robot's devices: a small GPIO interface and a fake backend on a virtual clock, devices
simulated at their pins, their drivers, and the interfaces their users depend on, so that drivers are
written and tested before anything is wired.

- :mod:`~rl_hardware.gpio` and :mod:`~rl_hardware.fake_gpio`: what a driver is
  written against, and the fake chip it is tested on.
- :mod:`~rl_hardware.range_finder` and :mod:`~rl_hardware.fake_range_finder`:
  the :class:`~rl_hardware.range_finder.RangeFinder` interface code that uses ranges
  depends on, and a scripted stand-in.
- :mod:`~rl_hardware.hcsr04_device` and :mod:`~rl_hardware.hcsr04`: an HC-SR04
  simulated at its pins, and its driver.
- :mod:`~rl_hardware.led`: an LED on an output line, and its blink patterns.
- :mod:`~rl_hardware.motors` and :mod:`~rl_hardware.fake_motors`: the motor board interface (channels
  that take a signed duty) and a fake board that records every duty.
- :mod:`~rl_hardware.drive`: a differential-drive base on two motor channels, ``(v, omega)`` in, with
  clamping, ramping, a halt and a watchdog; :mod:`~rl_hardware.drive_config` reads its settings from the
  robot's TOML file.
- :mod:`~rl_hardware.spi` and :mod:`~rl_hardware.fake_spi`: the SPI device interface and a fake on the virtual
  clock; :mod:`~rl_hardware.linux_spi`: the real device, through spidev with the standard library alone.
- :mod:`~rl_hardware.motorplate` and :mod:`~rl_hardware.motorplate_device`: the Pi-Plates MOTORplate as a motor
  board over SPI, and the plate simulated at its pins; :mod:`~rl_hardware.motorplate_cli` finds it, stops its
  motors and spins one wheel, lifted, for the drive's calibration (or, with ``--simulate``, rehearses it on
  :mod:`~rl_hardware.motorplate_sim`, the plate with simulated wheels); :mod:`~rl_hardware.motor_guardian`, a
  second process, stops its motors when the program driving them dies or freezes.
- :mod:`~rl_hardware.audio.microphone`: the microphone interface (16-bit PCM frames, timed on a clock), and
  :mod:`~rl_hardware.audio.virtual_microphone`, one on a virtual clock that hears clips and the motors' noise
  (NumPy, with the PCM helpers of :mod:`~rl_hardware.audio.pcm`); :mod:`~rl_hardware.audio.arecord_microphone`,
  the real one, ALSA's ``arecord`` as a child process (standard library, Linux); 16-bit WAV files
  (:mod:`~rl_hardware.audio.wav`) and resampling without aliasing (:mod:`~rl_hardware.audio.resample`), NumPy;
  :mod:`~rl_hardware.voice`: a recogniser's transcripts to intents (:mod:`~rl_hardware.voice.intents`,
  with :mod:`~rl_hardware.voice.settings`), behind the recogniser seam :mod:`~rl_hardware.voice.speech`,
  through the command arbiter: a listener that posts what it hears and halts at once, with a stop that does
  not depend on the model (:mod:`~rl_hardware.voice.listener`, :mod:`~rl_hardware.voice.events`), and a step
  that leases, resumes and lights (:mod:`~rl_hardware.voice.source`, NumPy, through the runtime); Vosk
  behind it (:mod:`~rl_hardware.voice.vosk_recognizer`, the ``voice`` extra), and
  :mod:`~rl_hardware.voice.cli` (``python -m rl_hardware.voice``) lists microphones, transcribes clips and
  runs voice commands on the runtime's loop, dry on a fake motor board or on the MOTORplate; the lines it
  prints come from :mod:`~rl_hardware.voice.lines`, which the virtual robot's ``--voice`` prints too.
- :mod:`~rl_hardware.audio.speaker`: the speaker interface, the clips it plays and the log of when the robot
  sounded; :mod:`~rl_hardware.audio.fake_speaker`, a speaker that records them; and
  :mod:`~rl_hardware.audio.clips`, clips from samples, WAV files and tones (NumPy).
- :mod:`~rl_hardware.wheel_model`: a wheel's speed for a duty (``MotorModel``, ``WheelTruth``), the truth of
  the simulated wheels and the virtual robot's motors.
- :mod:`~rl_hardware.runtime`: one step function for the virtual robot and the real one: the step
  contract, a robot's :class:`~rl_hardware.runtime.hardware.HardwareBundle`, LED patterns and sounds that
  advance each tick, and the runners, on a virtual clock or the wall clock, that leave the drive halted, the
  actuators that can stop stopped, the speaker silent and the lights dark however the run ends (NumPy).

- :mod:`~rl_hardware.calibration` and :mod:`~rl_hardware.drive_calibration`: desk tools that fit an HC-SR04's
  log of pings and the wheels' spins, on the least-squares line of :mod:`~rl_hardware.line_fit`.
- :mod:`~rl_hardware.cli_args`: the argparse types the tools share; :mod:`~rl_hardware.values`: the checks
  of setting values the modules share (a bool is not a number).
- :mod:`~rl_hardware.pin_map` and :mod:`~rl_hardware.orin_nano_pins`: a header's pins by number and by
  name, and the Jetson Orin Nano's table, with a guard that the board is one.
- :mod:`~rl_hardware.linux_gpio`: the real chip, through libgpiod (the ``gpio`` extra), with edges stamped
  in the kernel; :mod:`~rl_hardware.gpio_cli` lists the header's pins and what holds them, read-only.

The package imports nothing at load time. The interface and fake modules (``gpio``, ``fake_gpio``,
``range_finder``, ``fake_range_finder``, ``pin_map``, ``orin_nano_pins``, ``led``, ``motors``,
``fake_motors``, ``spi``, ``fake_spi``, ``linux_spi``, ``motorplate``, ``motorplate_device``,
``motorplate_sim``, ``wheel_model``, ``cli_args``, ``values``, ``audio.microphone``, ``audio.arecord_microphone``,
``audio.speaker``, ``audio.fake_speaker`` and the ``voice`` subpackage's ``speech``, ``fake_speech``, ``intents``, ``settings``, ``events``,
``listener`` and ``lines``) import
the standard library and each other only (``voice.vosk_recognizer`` imports vosk too, when a model is opened); the simulated devices, drivers,
the drive and the calibration build on
:mod:`rl_navigation.sim` (and, for the calibrations' line fit, :mod:`rl_navigation.stats`), and nothing in
rl-navigation imports this package: rl-hardware depends on rl-navigation, never the reverse.
"""

__version__ = "0.3.0"

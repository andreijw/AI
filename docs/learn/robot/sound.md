# Sound: playing a clip without stopping the loop

A sound tells the people nearby something that wheels cannot. It is also slow: a clip lasts far longer than a tick, the
audio device can fail, and a microphone on the same robot hears all of it. This page is about playing a sound without
holding up the loop, and keeping a record of it so that the robot does not obey itself.

```mermaid
sequenceDiagram
    participant R as Runner
    participant P as SoundPlayer
    participant L as SoundLog
    participant A as AplaySpeaker
    participant X as aplay
    participant V as VoiceListener
    R->>P: start(clip), from Outputs(sound=clip)
    P->>L: started(now_ns)
    P->>A: play(clip)
    A->>X: start a process, write the samples
    V->>L: covers(speech_end_ns)
    L-->>V: True, so anything but a stop gets no intent
    R->>P: tick(now_ns), every period
    P->>A: poll()
    A-->>P: False once aplay has ended
    P->>L: ended(now_ns), the tail begins
```

## A clip is bytes made before the run

A `rl_hardware.audio.speaker.Clip` is raw audio samples with their format, so its length is known before it plays.
`rl_hardware.audio.clips.tone_clip` makes one from notes, `rl_hardware.audio.clips.load_clip` from a WAV file. There is
no speech synthesis: for the robot to say words, record them. Make clips before the run, because reading and resampling
a file is too slow for a tick, and a speaker refuses a clip at another rate than its own.

A `rl_hardware.audio.speaker.Speaker` plays one clip at a time through three calls that never wait for a clip to play:
`play`, `poll` and `stop`. A new clip cuts the old one. Like the microphone it is a *seam*:
`rl_hardware.audio.aplay_speaker.AplaySpeaker` is the real one, and `rl_hardware.audio.fake_speaker.FakeSpeaker` makes
no noise but records each clip, when it started and when it was cut. The virtual robot uses the fake.

## Advanced once a tick

A robot step does not call the speaker. It returns `rl_hardware.runtime.contract.Outputs` with a `sound`: a clip to
play, `rl_hardware.runtime.contract.Silence` to cut one, or `None` to leave things alone. It asks once; a clip returned
every tick starts again every tick. The runner hands the request to a `rl_hardware.runtime.sound.SoundPlayer`, which it
ticks each period, much as it advances a light's pattern: no thread, and no waiting for the sound, though a cut may
take `20 ms` (below; see [the runtime](runtime.md)).

A lost beep must not stop a robot, so the player counts a `rl_hardware.audio.speaker.SpeakerError` and carries on. A
speaker that still says it plays well past the clip's length is cut and counted too. Any other exception is a bug and
is allowed through. The runner cuts the sound when the run ends, but closing the speaker is its owner's job.

## One `aplay` process per clip

`AplaySpeaker` runs ALSA's `aplay` command and feeds it the samples through a pipe, so it needs no audio library
(CHANGELOG.md, 2026-12-25). The pipe is non-blocking: `play` writes what fits, later calls to `poll` write the rest,
and neither waits for the sound card. `poll` says the clip is playing until the process has ended.

A process per clip makes a cut simple: kill the process, and the audio ALSA was holding goes with it. The speaker then
waits `20 ms` at most for the process to be gone, never for the clip. A process that is not gone by then may still be
heard, so it counts as playing until a later `poll` collects it. If processes keep piling up, `play` refuses to start
more.

Opening the speaker plays a very short silence and waits for it. A missing or busy device then fails before the robot
moves, not at the first thing it has to say.

## A device name is a small language

The speaker's `device` argument looks like a name, but ALSA reads it as configuration. Its `file` and `tee` plugins can
write a file or run a command, spelled inside the device string. Avoiding a shell does not help, because ALSA itself
does the interpreting.

So `rl_hardware.audio.alsa.check_device` allows a fixed list of names (`default`, `sysdefault`, `hw`, `plughw`, `dmix`,
`dsnoop`, `front`), alone or with plain arguments such as `plughw:CARD=Device,DEV=0`. The microphone uses the same
check (CHANGELOG.md, 2026-12-25). The price is that a name you defined yourself in `.asoundrc` is refused, and the check
cannot know what the machine's own ALSA configuration makes an allowed name do.

Prefer `plughw`. It converts the clip's rate to one the card supports. A bare `hw` device that cannot do so would play
at a different rate, which the speaker treats as an error
([usage.md, The real speaker](../../usage.md#the-real-speaker-aplay)).

## The sound log: what the echo gate reads

The player keeps a `rl_hardware.audio.speaker.SoundLog` of *when* the robot was sounding. A window opens before the
speaker is given the clip, so no first syllable goes unrecorded, and closes however the playing ends: finished, cut or
failed. The log adds a short tail after each window for the room's echo and the device's delay. The listener asks
`covers` from its own thread; what it does with the answer is in [Voice](voice.md#the-echo-gate-ignoring-its-own-voice).

The log must describe what may be heard, not what was asked for. If a speaker still reports playing after a cut, the
player opens the window again and keeps it open, so voice goes on ignoring all but a stop. A cut process still alive
after `1 s` is counted as one speaker failure (CHANGELOG.md, 2026-12-25).

The same rule sets the limits. Only sounds sent through `Outputs.sound` are logged, not a direct call to the speaker's
`play`. And the listener must be given the log, as `own_sound=bundle.sound_log.covers`
(`rl_hardware.runtime.hardware.HardwareBundle.sound_log`), or nothing is gated.

## Not yet heard on a robot

`AplaySpeaker` is untested on hardware: nothing has played on a real speaker, and the gate has not been tried with a
real speaker and microphone together (TESTING.md `AUD-1`). The tests run it against stand-in processes, which cannot
show how a card, a room or a delay behaves. Nothing in the library assembles a real robot either: you pass the speaker
to a `HardwareBundle` yourself.

## Try it, without a speaker

The log is plain Python. A sound from one second to two still counts shortly after it ends, and not much later:

```python
from rl_hardware.audio.speaker import SoundLog

log = SoundLog()
log.started(1_000_000_000)
log.ended(2_000_000_000)
print(log.covers(2_400_000_000), log.covers(2_600_000_000))  # True False
```

For a chime played by the virtual robot's fake speaker, run the snippet in
[usage.md, Playing a sound](../../usage.md#playing-a-sound). For a spoken command ignored during a tone and obeyed after
it, run the second snippet in [usage.md, The robot's own sounds](../../usage.md#the-robots-own-sounds). Both need the
`virtual` extra and make no noise.

Continue with [Following](following.md): how a camera's sightings of a person become wheel speeds, and how a follow
ends.

# Voice: telling the robot what to do

A person near a small robot should not need a keyboard to stop it or to send it somewhere. Voice is the riskiest way in,
though: a recogniser mishears, answers late and sometimes says nothing at all. This page is about using it anyway, with
the rules that keep those failures from moving the wheels.

```mermaid
flowchart TD
    Mic["Microphone"] --> Rec["SpeechRecognizer"]
    Rec --> Listener["VoiceListener"]
    Log["SoundLog"] -->|"was the robot sounding?"| Listener
    Listener -->|"a stop word: halt at once"| Drive["DifferentialDrive"]
    Listener -->|"events"| Inbox["Inbox"]
    Inbox --> Source["VoiceSource"]
    Source --> Arbiter["ArbiterStep"]
    Inbox --> Executive["Executive (tasks by voice)"]
```

## A microphone, and a recogniser with a small grammar

`rl_hardware.audio.microphone.Microphone` hands out short frames of audio, each with the time it was captured. A
`rl_hardware.voice.speech.SpeechRecognizer` turns frames into transcripts. Both are *seams*: a real part and a scripted
one fit the same place, so everything after them can be tested without hardware.

On the robot the recogniser is `rl_hardware.voice.vosk_recognizer.VoskRecognizer`, which runs Vosk offline, limited to
the words of the command grammar plus one token for "something else" (CHANGELOG.md, 2026-12-11). A robot needs a few
phrases, not dictation, and a small word list is cheaper to search. It does not make the recogniser right: on synthetic
speech it recognised every command in the test clips and still heard one stop that was not said
(CHANGELOG.md, 2026-12-11). Words are therefore not yet commands.

## From a transcript to an intent

`rl_hardware.voice.intents.parse_intent` reads a transcript as an *intent* (stop, resume, move, lights, go to a place,
explore) or as nothing. The rule is lopsided on purpose:

- **A stop is believed.** A stop word anywhere, in an unfinished or unsure transcript, without the wake word, halts.
- **A move must convince.** It needs a finished transcript, enough confidence, the wake word and an exact phrase.

A wrong stop costs a moment; a wrong move can cost a collision. A move is also *leased*: it lasts a few seconds and then
ends by itself, so a model that misses the next "stop" cannot keep the robot going (CHANGELOG.md, 2026-12-11). The
phrases and the settings are in [usage.md, Voice commands](../../usage.md#voice-commands).

A spoken stop is still not instant. It acts when the recogniser reports it, and Vosk finishes an utterance 0.7 to 1.0 s
after the words end (CHANGELOG.md, 2026-12-25). The drive's watchdog and a physical stop remain the safety path
([Stopping](stopping.md)).

## When the listener fails

A listener can fall behind, lose audio, raise an error or simply hang. None of those is a person saying stop, so they
are treated differently. `rl_hardware.voice.listener.VoiceListener` halts the drive once for a run of failures, and that
halt is held as the drive's own, which the keys can lift (CHANGELOG.md, 2026-12-23). The keys can then drive while voice
is still failing, and no resume or move heard in that state is acted on. A spoken stop is different: it is held as
voice's, and the keys, which have the same rank, cannot lift it (CHANGELOG.md, 2026-12-23).

## Voice behind the arbiter

The listener decides and the robot's loop drives. The one thing the listener does to the wheels itself is halt
(`rl_hardware.drive.DifferentialDrive.halt`), so that a stop never waits for the next tick. It posts what it heard to
the runner's `rl_hardware.runtime.Inbox`, and `rl_hardware.voice.source.VoiceSource` asks
`rl_hardware.runtime.arbiter.ArbiterStep` for the drive like any other source (see [the runtime](runtime.md)). An
earlier design drove from voice's own module; it was removed once voice ran through the arbiter (CHANGELOG.md,
2026-12-23).

Order matters when two threads meet. A test probe showed a keys resume on the same tick as a spoken stop lifting the
halt and letting the explorer drive on for a moment; the runner now reads the halt before it collects the posted events,
so the stop arrives together with the halt it explains (CHANGELOG.md, 2026-12-23).

## Tasks by voice

When a [task list](behaviour.md#the-task-executive) is listening, voice can also say where to go or ask to explore
again. `rl_hardware.voice.source.VoiceSource` asks the arbiter for nothing here: the
`rl_hardware.runtime.executive.Executive` reads the same event and *replaces* the running task, because a person who
asks for something else means now (CHANGELOG.md, 2026-12-24). A stop still wins, and a task heard under a stop waits
until the drive is resumed. Only the places the robot was given are in the grammar, so an invented place is no command.
Tasks by voice exist on the virtual robot only (CHANGELOG.md, 2026-12-24).

## The echo gate: ignoring its own voice

A robot with a speaker hears itself, and a phrase it plays could read as a command. There is no echo cancellation.
Instead the listener asks `rl_hardware.audio.speaker.SoundLog` whether the robot was making a sound. While it was, or
within the log's short tail after it, what is heard is posted with no intent (CHANGELOG.md, 2026-12-25). Two details
carry the design:

- **It judges when the words ended**, not when the recogniser returned them, which can be up to a second later
  (CHANGELOG.md, 2026-12-25). A command finished before a sound began still counts.
- **A stop always counts.** Ignoring a real stop is worse than halting on the robot's own, so the robot's sounds should
  hold no stop word.

The cost is that a command spoken over the robot's sound must be said again. The virtual robot records its sounds in
this way, but there is no real speaker backend yet, so the gate has not been tried with a real speaker and microphone
(TESTING.md `VR-17`).

![Explorer, keys, a spoken stop and resume sharing the drive](../../images/virtual_arbiter.gif)

*Voice takes the drive from the explorer and hands it back; a spoken "stop" holds, against the keys' Home too, until
"robot resume"; then the arrow keys take a second spoken turn over.*

## Try it, with and without a microphone

Real speech needs the `voice` extra (Linux only), a Vosk model downloaded by hand and, for live use, a microphone
([usage.md, Speech recognition with Vosk](../../usage.md#speech-recognition-with-vosk)). The results so far are from
synthetic speech, not from a person at a microphone beside running motors (TESTING.md `VOICE-5`).

Everything after the recogniser runs without any of that. With `--voice` the virtual robot reads a script of timed
phrases in place of speech, through the same listener and arbiter. It needs the `virtual` extra, no model, no microphone
and no display (on Windows use `.venv\Scripts\python`):

```bash
printf '1 robot forward\n3 stop\n4 robot resume\n5 robot turn left\n' > try.voice
.venv/bin/python -m rl_hardware.virtual --headless --seconds 8 --seed 3 --voice try.voice
```

The robot drives, halts on "stop", accepts "robot resume" and turns. More scripts, with the keys and the explorer
sharing the robot, are in
[usage.md, `--voice`](../../usage.md#voice-on-the-virtual-robots-command-line---voice).

Continue with [Following](following.md): how a camera's sightings of a person become wheel speeds, and how a follow
ends. A page on the sounds the robot makes is still to come.

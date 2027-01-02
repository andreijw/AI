# Stopping: every way the robot stops, and what has been tried where

A motor board does what it was last told. The board this robot uses, the Pi-Plates MOTORplate, has no failsafe: it
keeps its last speed until a stop or a reset reaches it. So a program that crashes, hangs or is suspended leaves a
robot driving. No single mechanism covers every case, so there are several, each for a failure the one before cannot
see. This page puts them in one place. Keep the motor supply's switch within reach whatever it says.

```mermaid
flowchart TD
    Sources["Arbiter or voice asks for a stop"] --> Halt["DifferentialDrive.halt: latched"]
    Silence["no new command"] --> Watchdog["drive watchdog"]
    Signals["signals in MOTOR_SIGNALS"] --> Exit["exit_on_signals: the program unwinds"]
    Halt --> Zero["motors at 0"]
    Watchdog --> Zero
    Exit --> Zero
    Dead["program killed or frozen"] --> Guardian["motor_guardian, a second process"]
    Guardian --> Zero
    Switch["motor supply's switch"] --> Zero
```

## Inside a healthy program

**The halt latch.** `rl_hardware.drive.DifferentialDrive.halt` writes zero to both motors at once, with no ramp, and
ignores every command until `resume`. It latches because a stop that the next command undoes is no stop: the planner
that was driving a moment ago is still running and still has an opinion.

**The watchdog** covers the opposite case, a command source that goes quiet (a lost link, a hung planner). The drive
writes zero when no command has come for its watchdog time. It does not latch, since silence is not a decision to
stop: the next command drives again. Behind the arbiter the loop sends a command every tick while the drive is
not halted (the holder's, or zero speed when no source holds the drive), so only a silent program trips it; and the
watchdog runs inside the program, so it dies with it.

**The arbiter's stop rank.** With several sources, a stop from any of them wins its tick and holds under that source's
name ([The runtime](runtime.md)). The latch says that the robot is stopped; `rl_hardware.runtime.arbiter.Arbiter`
remembers who stopped it, and so who may lift it. A halt made behind the arbiter's back holds as the drive's own.

**The end of a run.** However a run of the runtime ends (its time is up, an exception, a signal), the drive is halted,
the sound is cut and the lights are darkened, and the latch stays set, so the next run starts halted until its step
asks to resume. The order is in [ARCHITECTURE.md](../../../ARCHITECTURE.md#design-principles).

The wheels are not the only thing that can be left moving. A pan head driven by speed keeps turning at the last speed it
was given, so an extra actuator can say how it stops: one with a `stop()` method
(`rl_hardware.runtime.hardware.Stoppable`) is stopped right after the drive's halt. One without it is left where it is,
which is right for a servo that holds an angle. Two cases stay the robot's own. While only the drive is halted, the step
decides what the actuator does. And a killed program stops nothing itself: the motor guardian (below) covers the drive's
board, not this actuator, so its motor needs a timeout in hardware that outlives the program.

## When the program is told to stop

A signal's default action would end or suspend the program without running the code that stops the motors.
`rl_hardware.linux_gpio.exit_on_signals` turns a signal into an ordinary exit, so the `with` blocks close and send the
stops. It takes a list, and the lists differ on purpose: `rl_hardware.linux_gpio.EXIT_SIGNALS` is for a program that
only needs to release its pins, and `rl_hardware.linux_gpio.MOTOR_SIGNALS`, the longer one, is for a program that
drives motors. `rl_hardware.runtime.runner.run_robot` uses the motor list. Three ways out that once left motors running
were found by a safety review on simulated boards (CHANGELOG.md, 2026-12-12):

- **Ctrl-Z** suspends a process, and a suspended process writes nothing, watchdog included, while the motors keep their
  speed. It now ends the program with the motors stopped instead of suspending it.
- **A second Ctrl-C**, from someone in a hurry, could cut the closing short and skip the stops that were left. A signal
  soon after another is now dropped, and the close runs every step (CHANGELOG.md, 2026-12-12).
- **A hung motor write** made `halt` and `close` wait for ever, so the board's own stop was never reached. They now give
  up waiting and raise `rl_hardware.motors.MotorError`, so that the board can be closed.

Windows has fewer signals, and there the list holds Ctrl-C, Ctrl-Break and the termination signal
(CHANGELOG.md, 2026-12-21). Closing a console window, or killing the process from outside, still ends it at once, with
no close ([details](../../usage.md#the-pi-plates-motorplate)).

## When the program cannot run at all

A killed process, a crash in native code or a frozen one runs no handler. For that there is a second process, the
motor guardian, `rl_hardware.motor_guardian`. The drive tells it of every motor write over a pipe. If the pipe ends
without a clean close, the guardian resets the board and sends the stops; if the beats stop while the motors are
driven, it kills the program first, which frees the board, and then does the same. It has to be a separate process,
because it must survive what the first one cannot. It is always on in voice's `listen --drive`, and
`motorplate_cli spin` has none; without a guardian, `listen --drive` drives nothing (CHANGELOG.md, 2026-12-13).

It does not cover both processes killed at once, a hung kernel, the machine's suspend or a fault of the board. That is
what the supply's switch is for. [Driving the motors](../../usage.md#driving-the-motors) says how to run your own
program with a guardian.

## Voice's stop

Voice's listener, `rl_hardware.voice.listener.VoiceListener`, halts the drive itself on a stop word, without waiting for
the loop's next tick, and tells the arbiter why. A stop that has to be understood correctly is one that fails when you
most want it. Voice therefore treats a stop word differently from everything else: it halts from a partial transcript,
at any confidence, with no wake word, even while the robot is playing a sound of its own, where a command to move must
be final, confident and exact (CHANGELOG.md, 2026-12-11; CHANGELOG.md, 2026-12-25). The rule does not depend on how sure
the speech model is. It does depend on the model reporting the word at all, and on the time the model takes to do so, so
a spoken stop is not instant and is not the safety path: the switch and the watchdog are. A listener that falls behind,
loses audio or hangs halts the drive too. [Voice](voice.md) has the reasons and the trade-offs.

## A task that fails

A go-to leg that fails, lost localization included, halts the drive rather than let the next leg start from the
wrong place, and the halt holds as the task's stop until the keys' Home or "robot resume" lifts it.
[Behaviour, Routes and legs](behaviour.md#routes-and-legs) has the reasons.

## What has been tried, and where

This is the part to read before trusting any of it. The robot's motors have not yet been driven by this code.

| Stop path | Tried so far | Still open on the robot |
| :--- | :--- | :--- |
| Halt, arbiter and voice stops | Virtual robot (TESTING.md `VR-12`, `VOICE-1b`) | Real motors (TESTING.md `VOICE-5`) |
| Signals and the end of a run under `run_robot` | Tests on fakes | Not run (TESTING.md `RT-1`) |
| Ctrl-Z, second Ctrl-C, hung write | Simulated boards (CHANGELOG.md, 2026-12-12) | Ctrl-Z on the real board (TESTING.md `MOT-2`); a second Ctrl-C and a hung write on no robot yet |
| Motor guardian | Real processes, pretend board (CHANGELOG.md, 2026-12-13) | Real board (TESTING.md `VOICE-5`) |
| The board itself answering a stop | Simulated board only | Probe and stop (TESTING.md `MOT-1`) |

The virtual robot can show that a stop is decided and reaches the drive. It cannot show that the real board obeys, how
far a real robot rolls, or what motor noise does to a spoken stop. Nothing in the voice drive senses an obstacle
(TESTING.md `VOICE-5`), and the ROS 2 nodes rely on the base driver stopping by itself when commands stop
(CHANGELOG.md, 2026-12-10).

Continue with [Behaviour](behaviour.md): what the robot does when it is allowed to move.

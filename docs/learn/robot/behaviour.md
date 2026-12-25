# Behaviour: what should the robot do next?

The navigation track leaves a robot that can [explore](../navigation/exploration.md),
[keep a map](../navigation/mapping.md#keeping-a-map) and
[localize on it in a later session](../navigation/estimation.md#on-a-map-the-robot-built). Each of those is one thing
done once. A robot that is useful does several in turn: it looks around, goes where it is asked, stops when told, and
carries on. This page is about the layer that decides which goal comes next. Who may move the wheels at any moment is a
separate question, which the [runtime](runtime.md) answers.

## Named places, and the two-session check

A position such as `2.75,2.75` means nothing to the person asking. A *named place* is a position in the map's frame,
saved inside the `rl_navigation.mapping.SavedMap` with a name, so that a later session can be told to go to `dock`.

The check that this works takes two sessions, because one session cannot show it. The first explores, saves the map and
its places, and ends. The second knows only the file and the pose it is told it starts at. It localizes on the saved map
with `rl_navigation.autonomy.MapNavigator` and drives when its scans agree with the map, never on the simulator's truth.
The simulator's truth is used to score the result: how far from the place the robot stopped.

Two rules make a saved place worth trusting:

- **A place is checked before the file is written**, from the room's start and with the later session's own settings. A
  place off the map, never seen, too close to a wall or with no path to it saves nothing (CHANGELOG.md, 2026-12-23). The
  user learns of a bad place while the robot that made the map is still there, not in a later session.
- **A wrong belief must not move the robot.** The maintainer's rule was that a session started in the wrong room is lost
  before it has moved, and that one told a start 1 m wrong is lost, or settles close to the true pose, before it moves
  (CHANGELOG.md, 2026-12-23). The check reads the scan alone, so a look-alike spot in a symmetric room is not covered
  (CHANGELOG.md, 2026-12-23).

![A second session on a saved map drives to a named place, then home](../../images/virtual_route.gif)

*A second session on the saved map drives to the named place `dock`, then home when told "robot go home" (a map made
as in TESTING.md `VR-10`, `--seed 10000`; "go home" by voice as in `VR-16`).*

## Routes and legs

A *route* is a list of places visited in order on one localization. Each place is a *leg*, one task of the kind
`rl_hardware.runtime.localize.GoToTask`, over a session such as `rl_hardware.runtime.localize.MapSession` that keeps the
estimate from one leg to the next. A leg can end because it arrived, because the map refuses its place, because
localization was lost, because there is no path, or because it took too long.

**A failed leg halts the drive** and skips the rest of the route (CHANGELOG.md, 2026-12-24). The later legs were planned
on the assumption that the earlier ones worked, and a robot that is lost should wait for a person rather than drive on a
guess. The halt is held as the task's own stop, so the keys or voice can lift it when someone has looked. The halt
belongs to each task and not to the list: a failed exploration only asks for zero speed (CHANGELOG.md, 2026-12-24).

## The task executive

`rl_hardware.runtime.executive.Executive` runs a list of tasks over one *body*, the step that does the driving (an
exploring session or a localizing one). A task is not a step of its own: it is a goal over the body, with a test of
whether the goal has been met. The body is stepped exactly once every tick whatever the list is doing, so the sensors
are never read twice in a tick and a change of task cannot count the wheels' travel twice. The diagram shows
`rl_hardware.runtime.executive.ExecutiveState`:

```mermaid
stateDiagram-v2
    [*] --> RUNNING
    RUNNING --> RUNNING: a task succeeds or goes on, or Replace
    RUNNING --> DONE: the last task ends
    RUNNING --> SAFE: a task fails, or its time runs out (unless it goes on)
    DONE --> RUNNING: Append or Replace
    SAFE --> RUNNING: Append or Replace
```

The states are `rl_hardware.runtime.executive.ExecutiveState.RUNNING`,
`rl_hardware.runtime.executive.ExecutiveState.DONE` and `rl_hardware.runtime.executive.ExecutiveState.SAFE`.

- **Append** (`rl_hardware.runtime.executive.Append`) puts a task at the end of the list. A list that has ended runs
  again from it, but nothing the arbiter holds is lifted: a halted drive stays halted.
- **Replace** (`rl_hardware.runtime.executive.Replace`) ends the running task for a new one and keeps the rest after it.
  The old task is told to let go of its goal (`rl_hardware.runtime.executive.Task.abandon`) and reported as replaced.
- **SAFE** means the rest of the list is skipped and the failed task abandoned. A task whose own budget ran out may
  still let the list go on: an exploration that times out leaves a map that is still of use (CHANGELOG.md, 2026-12-24).

Two choices keep the executive small. Its timeouts count *running* time, so a stop pauses a task and its timeout
together and the resume carries on (CHANGELOG.md, 2026-12-24). And it knows nothing of who asked: each kind of event has
a function that answers with Append, Replace or a refusal, so adding a new way to ask adds no code to the executive.
The exact rules of a tick are in [ARCHITECTURE.md](../../../ARCHITECTURE.md#design-principles).

## One SLAM session: explore, then go

The first version of a route needed two runs, with a saved file between them. `rl_hardware.runtime.explore.SlamSession`
keeps one [SLAM](../navigation/slam.md) running for the whole run: it explores, then drives to the asked poses on the
map it has just built (CHANGELOG.md, 2026-12-24). SLAM goes on mapping and tracking while the drive is halted or the
keys are driving, so its estimate still holds when the task list takes over again.

That choice also removed a source of trouble. A place saved as "here" used to mean the spot where the robot came to rest
after exploring, and was refused as stale once the wheels had moved on (CHANGELOG.md, 2026-12-23). With SLAM running to
the end, "here" is simply SLAM's estimate when the map is saved (CHANGELOG.md, 2026-12-24). A map is still not saved
once SLAM has lost the robot, because the scans taken while it was being lost stay in it (CHANGELOG.md, 2026-12-24).

## Reset, and exploring again

The viewer can put the simulated robot back at its start. SLAM cannot see that jump in the wheels. Before it was told,
a run that was reset part way could report a complete exploration on a wrong map (CHANGELOG.md, 2026-12-22). The reset
now arrives as an event, `rl_hardware.runtime.events.AtStart`, and the session re-anchors
(`rl_navigation.autonomy.SlamNavigator.reanchor`): it keeps the map, puts its estimate at the start and plans again. A
separate request, `rl_hardware.runtime.events.ExploreAgain`, adds an exploration without moving the robot
(CHANGELOG.md, 2026-12-24). Neither lifts a halt, since asking for work is not the same as saying it is safe to move.

## Try it

This explores a room in the virtual robot, then drives to a point near its middle and back to where it started, in one
SLAM session. It needs the `virtual` extra and no display (on Windows use `.venv\Scripts\python`):

```bash
.venv/bin/python -m rl_hardware.virtual --explore --headless --seed 10008 --go-to 2.75,2.75 --go-to start
```

Each task's end is printed as it happens. The two-session form, with a saved map and a named place, is in
[usage.md, Saving a map and going to a named place](../../usage.md#saving-a-map-and-going-to-a-named-place).

Continue with [Voice](voice.md).

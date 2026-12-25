# Following: from a camera's sightings to the wheels

"Follow me" sounds like one instruction. For the robot it is a chain: a camera sees a person, something remembers where
they are between sightings, and something turns that place into wheel speeds. Each link has to cope with the one before
it being late, noisy or silent. `rl_hardware.runtime.follow` is that chain, run as a task of the
[behaviour layer](behaviour.md). So far it has run only in simulation: the robot has no real camera yet
(CHANGELOG.md, 2026-12-25).

```mermaid
flowchart LR
    Camera["VirtualPersonSensor"] --> Frames["Sensors.detections"]
    Frames --> Tracker["TargetTracker"]
    Tracker --> Law["follow_command"]
    Law --> Following["FollowingStep"]
    Following --> Arbiter["ArbiterStep"]
    Arbiter --> Drive["DifferentialDrive"]
```

## A sighting is plain data

A detector reports what it saw as a `rl_hardware.perception.detection.Detection`: a label, a bearing, a range, the time
the frame was captured and a confidence. The bearing and range are measured from the robot's base, not from the camera,
so nothing downstream needs to know where the camera is mounted. A detector that cannot tell depth leaves the range
empty, and the robot then turns toward the target without closing in on it.

The detector itself is a `rl_hardware.perception.detection.DetectionReader`, one method that returns at once. The
runtime reads it once a tick and puts a new frame into `rl_hardware.runtime.contract.Sensors.detections`, next to the
wheel travel and the range readings. It knows nothing of the drive or of following, so a simulated camera and a real
detector are interchangeable, and the tracker can be tested with sightings typed by hand. In the virtual robot the
reader is `rl_hardware.virtual.sensors.VirtualPersonSensor`, whose field of view, latency, noise and missed frames are
the fields of `rl_hardware.virtual.sensors.CameraSettings`.

The reader keeps two kinds of silence apart. An empty tuple means "a frame came, and nobody was in it". `None` means
"no new frame". The first is about the person and the second about the camera, and the robot reacts to each
differently.

## Remember the target where it stands, not where it looked

A bearing is only true for the robot's heading at that moment. Turn the robot and a remembered "slightly to the left"
points somewhere else. So `rl_hardware.runtime.follow.TargetTracker` turns each sighting into a point in an odometry
frame: a frame that starts where following began and is updated from the wheels' travel alone. A person who has not
moved stays at the same point however the robot turns, and no map or lidar is needed.

While the person is unseen, the point stays where it was. This is called *coasting*: the robot keeps heading for the
last place it saw them, which carries it through a missed frame. Odometry drifts, but each new sighting replaces the
point, so the drift only builds up between sightings. The states are those of `rl_hardware.runtime.follow.TrackState`.

## A late frame belongs to an earlier pose

A frame reaches the software after it was taken, because exposure, readout and a detector's network all take time. A
robot that is turning has moved on in between. Applying the old bearing to the new heading would place the person beside
where they really are.

This is why a `Detection` carries its capture time rather than its delivery time. The tracker keeps a short history of
the robot's poses and places each sighting with the pose the robot had when the frame was taken. This is *latency
compensation*. It corrects for the robot's own motion only: the person may also have walked on, and nothing here
predicts that.

## Which sighting is the target?

A frame may hold several detections, or a false one. The tracker locks onto the nearest detection with the label it
follows, and afterwards accepts only one that falls inside a *gate* around the target point. With a range, the gate is
a distance from that point. Without one, on either the sighting or the target, it is an angle about the target's
bearing.

Metres and radians cannot be compared, so each candidate is scored as a share of its own gate: a share above one is
rejected, and the smallest share wins. The gate widths are `rl_hardware.runtime.follow.FollowParams.gate` and
`rl_hardware.runtime.follow.FollowParams.bearing_gate`. The tracker compares places only, not appearance, so it cannot
tell two people apart.

## A proportional law, and the lag it brings

`rl_hardware.runtime.follow.follow_command` is deliberately simple. It turns at a rate proportional to the bearing and
drives forward at a speed proportional to the distance beyond the follow distance, both clipped to a top value. It
drives more slowly the further off-axis the target is, so the robot turns toward a person before it charges at them.

A proportional law only moves while there is an error left to act on. To keep pace with a person walking straight away
at speed `v`, the robot must itself drive at `v`, and it does that only when it is `v / k_v` further back than it was
asked to be. The steady distance is therefore `r_ss = follow_distance + v / k_v`: with the default settings, a person
walking at `0.25 m/s` is trailed at about `1.25 m` rather than the `follow_distance` of `1.0 m` ([usage.md, Following a
person](../../usage.md#following-a-person---follow)). The run in Try it below averages nearer, a mean of `1.04 m`
(TESTING.md `VR-18`): its person turns corners, and stands at the route's end while the robot closes up.
Turns add to the lag, and a person faster than `rl_hardware.runtime.follow.FollowParams.v_max` gets away. Feeding the
person's estimated speed into the command would remove the lag. It is listed as a follow-up for when the lag matters on
the robot, in the [roadmap's camera item](../../roadmap.md).

The law never reverses, so a person who walks up to the robot is not backed away from: the robot stops driving forward
and only turns. `rl_hardware.runtime.follow.FollowParams.min_distance` is the lowest value
`rl_hardware.runtime.follow.FollowParams.follow_distance` may be set to. It does not make the robot move away from a
person who comes closer than that.

![The simulated robot following a walking person](../../images/virtual_follow.gif)

*The robot follows the simulated person, shown at 1.5 times real speed. The chase camera keeps mostly the robot in
view; the map inset at the top right shows the person as a blue square, with the robot's track (TESTING.md `VR-18`).*

## Where the command goes

`rl_hardware.runtime.follow.FollowingStep` wraps a *body*, a step that keeps running underneath: a SLAM session that
goes on mapping, a saved-map session, or `rl_hardware.runtime.follow.IdleBody` on a robot with only a camera. While
following, it replaces the body's command with the follow's. That command still goes through the
`rl_hardware.runtime.arbiter.ArbiterStep` to the `rl_hardware.drive.DifferentialDrive`, as
[autonomy](runtime.md#several-sources-one-drive), so the keys outrank it and a halt stops it.

Replacing the command has a cost worth knowing. The follow drives on even when the body underneath asks to stand, as a
SLAM session does when it is lost. It also does no obstacle avoidance: it drives straight at the target point and cuts
corners. The roadmap therefore puts a sonar proximity reflex before any real-robot follow
([Camera perception](../../roadmap.md)).

## How a follow ends

`rl_hardware.runtime.follow.FollowTask` puts the follow into the executive's task list. It can fail in three ways, each
after the same waiting time, `rl_hardware.runtime.follow.FollowParams.lost_timeout_ns`:

- **no target seen**: nobody was found after following started;
- **target lost**: a person was found and then not seen again;
- **camera stopped**: no frame arrived at all. The robot already stands after the shorter
  `rl_hardware.runtime.follow.FollowParams.frame_timeout_ns`, because driving on an old picture is driving blind.

In each case the task fails, the robot stands, and the task list goes on; this was the maintainer's decision
(CHANGELOG.md, 2026-12-25). Compare a failed leg of a route, which [halts the drive](behaviour.md#routes-and-legs). The
follow also has a cap on its running time, so it cannot go on for ever. Its clocks for "unseen" keep running while the
drive is halted, so a person can be lost during a stop.

The robot does not search. It stands while it has found nobody, so a person who stays out of the camera's view is never
found. Turning in place to look for them is an open question on the
[roadmap](../../roadmap.md): it would change what a real robot does, which makes it the maintainer's decision.

## The person waits for the robot

The virtual robot's person is a `rl_hardware.virtual.person.WalkingPerson`, whose position depends only on the clock
once their walk has started. At first the walk started a fixed time into the run. That was fine for a follow alone, but
after an exploration the person had usually walked out of sight before the follow began, and the run ended "no target
seen" (CHANGELOG.md, 2026-12-25).

Now `rl_hardware.virtual.person.StartsTheWalk` wraps the follow task, and the walk starts shortly after the task does.
The person waits at their first waypoint however long the exploration takes, so they are found if that point is in the
camera's view when the follow starts (CHANGELOG.md, 2026-12-25). This changes the simulation only. A real person will
not wait, which is why the question of searching stays open.

## What is simulated, and what comes next

The simulated person is something only the camera sees: the robot drives through them, and neither the lidar nor the
sonars notice them. The camera is a model with noise and dropped frames, not a detector run on images. A run that keeps
its distance here shows that the tracker and the control law work together, not that the robot can follow you.

The roadmap's [Camera perception](../../roadmap.md) item lists the next steps: fiducial markers (AprilTag), a person
detector (YOLOX-Tiny) and then a USB camera on the robot. Each needs the maintainer's decisions when it starts.

## Try it

With the `virtual` extra and no display, this has the robot follow a person along a short route (on Windows use
`.venv\Scripts\python`):

```bash
.venv/bin/python -m rl_hardware.virtual --headless --follow --seed 2 --person 0.75,4.25 --person 3.2,4.3 \
  --person 3.0,2.6 --seconds 25
```

The last line says how far the person stayed from the robot, measured from the simulator's true positions, which the
robot itself never sees. The other cases, a person behind the robot and a follow after exploring, are in
[usage.md, Following a person](../../usage.md#following-a-person---follow).

This is the last page of the robot section for now. To see where it fits, go back to
[the learning path](../README.md#learning-path).

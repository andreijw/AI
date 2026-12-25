"""What a detector reports: a :class:`Detection`, a target seen by a camera, as plain data.

A detection is polar about the **base's origin** (x forward, y left, as the drive's pose): a bearing
in radians, positive to the left, in ``[-pi, pi)``, and a range in metres. A detector that knows the
camera's mount converts to the base's origin before it reports, so a tracker never needs the mount.
A detector with no depth (one camera, no known size) reports ``range=None``: the bearing alone,
which a tracker can turn toward but not close in on.

``time_ns`` is the frame's **capture** time on the run's clock, not the time it was delivered: a
detector whose frames arrive late (the camera's exposure and readout, the network's inference)
stamps each with when it was taken, so a tracker can place it with the pose the robot had then.

A :class:`DetectionReader` is a detector as the runtime reads it each tick (the runner's
``HardwareBundle.detectors``): ``read()`` returns the newest frame's detections, ``()`` for a frame
in which nothing was seen, or None when no frame has come since the last read. It never blocks.

Imports the standard library only: a robot's own detector imports this and nothing of the runtime.
"""

import math
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Detection:
    """A target a detector saw in one frame.

    Attributes:
        label: What it is, as the detector names it (``"person"``); not empty.
        bearing: Radians about the base's origin, positive to the left, in ``[-pi, pi)``.
        range: Metres from the base's origin, positive; None when the detector has no depth.
        time_ns: The frame's capture time, in nanoseconds on the run's clock; a whole number, not
            negative.
        confidence: The detector's confidence, in ``[0, 1]``.

    Raises:
        ValueError: A value a tracker cannot use, naming the field.
    """

    label: str
    bearing: float
    range: float | None
    time_ns: int
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("A detection's label must not be empty.")
        if not (math.isfinite(self.bearing) and -math.pi <= self.bearing < math.pi):
            raise ValueError(f"A detection's bearing must be in [-pi, pi), got {self.bearing}.")
        if self.range is not None and not (math.isfinite(self.range) and self.range > 0.0):
            raise ValueError(f"A detection's range must be positive and finite, got {self.range}.")
        if not (isinstance(self.time_ns, int) and self.time_ns >= 0):
            raise ValueError(
                "A detection's time_ns must be a whole number of nanoseconds, not negative, got "
                f"{self.time_ns}."
            )
        if not 0.0 <= self.confidence <= 1.0:  # NaN fails both comparisons
            raise ValueError(f"A detection's confidence must be in [0, 1], got {self.confidence}.")


class DetectionReader(Protocol):
    """A detector, read once a tick by the runner (see the module docstring)."""

    def read(self) -> tuple[Detection, ...] | None:
        """The newest frame's detections (``()``: nothing seen), or None when no frame has come
        since the last read; never blocks."""
        ...

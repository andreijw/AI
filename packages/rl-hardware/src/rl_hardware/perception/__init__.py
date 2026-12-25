"""Perception beyond range sensors: what a camera's detectors report.

A detector is a sensor like the lidar: the runner reads it once a tick, by name, from the robot's
``HardwareBundle.detectors``, and a step finds its new frame's detections in
``Sensors.detections`` (:mod:`rl_hardware.runtime`). The data type and the reader's interface live
here (:mod:`~rl_hardware.perception.detection`); what follows a detected person is the runtime's
(:mod:`rl_hardware.runtime.follow`), and the simulated camera is the virtual robot's
(:class:`~rl_hardware.virtual.sensors.VirtualPersonSensor`).

Imports the standard library only, and nothing of the runtime
(``tests/test_source_conventions.py``).
"""

from rl_hardware.perception.detection import Detection, DetectionReader

__all__ = ["Detection", "DetectionReader"]

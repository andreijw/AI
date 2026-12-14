"""A robot whose MOTORplate is a folder, for the motor guardian's process tests.

Run as a script, in a process of its own::

    python tests/guardian_robot.py drive DIR FAULT      # drives the wheels, then FAULT happens
    python tests/guardian_robot.py guard DIR ...        # the guardian's child, on the same plate

The plate holds its last duty when the process driving it dies, as the MOTORplate does, and one process
holds it at a time (flock, which the kernel drops with its holder, as it does the FRAME line). Nothing here
reaches a pin, the SPI device or a motor. Linux only.
"""

import argparse
import contextlib
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

from rl_hardware import motor_guardian
from rl_hardware.drive import DifferentialDrive, DriveParams
from rl_hardware.gpio import LineBusyError
from rl_hardware.linux_gpio import MOTOR_SIGNALS, MonotonicClock, exit_on_signals
from rl_hardware.motors import MotorError
from rl_navigation.sim.odometry import WheelOdometry

MS = 1_000_000


class FolderPlate:
    """The plate in ``folder``: ``log`` holds one line per command it took, with the time and who sent it."""

    def __init__(self, folder, who, *, fail_stops=False):
        import fcntl

        self.log = Path(folder) / "log"
        self.who, self.fail_stops = who, fail_stops
        self.hang = threading.Event()
        self.hang_after_write = False
        self._lock = open(Path(folder) / "frame", "w")  # noqa: SIM115 - held until close
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise LineBusyError("FRAME is held by another process") from None
        self.write("reset", {"2": 0.0, "3": 0.0})

    def write(self, what, duties):
        line = json.dumps([time.monotonic(), self.who, what, duties]) + "\n"
        with self.log.open("a") as log:
            log.write(line)

    def request_channel(self, index, consumer):
        return FolderChannel(self, index)

    def close(self):
        if self._lock.closed:
            return
        if self.hang.is_set():  # a stuck bus takes no STOP either: only a kill ends this
            time.sleep(60)
        try:
            if self.fail_stops:
                raise MotorError("the STOPs failed")
            self.write("stop", {"2": 0.0, "3": 0.0})
        finally:
            self._lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


class FolderChannel:
    def __init__(self, plate, index):
        self.plate, self.index = plate, index

    def set_duty(self, duty):
        if self.plate.hang.is_set():
            time.sleep(60)
        if not self.plate.fail_stops or duty:  # failing: no write of 0 arrives either
            self.plate.write("duty", {str(self.index): duty})
        if self.plate.hang_after_write:
            self.plate.hang.set()
            time.sleep(60)

    def release(self):
        pass


def history(folder):
    """Every command the plate in ``folder`` took: (time, who, what, duties after it)."""
    duties, seen = {}, []
    log = Path(folder) / "log"
    for line in log.read_text().splitlines() if log.exists() else []:
        at, who, what, changed = json.loads(line)
        duties = {**duties, **changed}
        seen.append((at, who, what, dict(duties)))
    return seen


def guard(folder, argv):
    def open_plate(address, check_address):
        if (Path(folder) / "busy").exists():
            raise LineBusyError("FRAME is held by someone else")
        return FolderPlate(folder, "guardian")

    def prepare():
        if (Path(folder) / "slow").exists():  # the parent dies before this one is ready
            (Path(folder) / "guardian").symlink_to(str(os.getpid()))  # its number, all at once
            time.sleep(1.0)
        if (Path(folder) / "refuse").exists():
            raise RuntimeError("this is another board")

    return motor_guardian.main(argv, open_plate=open_plate, prepare=prepare)


def drive(folder, fault):
    clock = MonotonicClock()
    params = DriveParams(
        max_wheel_speed=0.4,
        max_accel=10.0,
        watchdog_ns=200 * MS,
        period_ns=20 * MS,
        odometry=WheelOdometry(wheel_base=0.2),
    )
    command = [sys.executable, __file__, "guard", folder]
    with (
        contextlib.suppress(KeyboardInterrupt),
        exit_on_signals(MOTOR_SIGNALS),
        motor_guardian.started(0, command=command) as guardian,
    ):
        print(guardian.pid, flush=True)
        plate = None

        def open_board():
            nonlocal plate
            plate = FolderPlate(folder, "parent", fail_stops=fault == "failed-stop")
            return plate

        with (
            motor_guardian.guarded(open_board, guardian) as board,
            DifferentialDrive.on_board(board, 2, 3, clock, params) as wheels,
        ):
            if fault == "first-write-hangs":
                plate.hang_after_write = True
                wheels.command(0.2, 0.0)
            wheels.start()
            started = time.monotonic()
            while wheels.running:
                wheels.command(0.2, 0.0)
                time.sleep(0.02)
                if time.monotonic() - started > 0.4:
                    if fault == "abort":
                        import resource

                        resource.setrlimit(resource.RLIMIT_CORE, (1, 1))  # no crash report
                        os.abort()
                    if fault == "hang":
                        plate.hang.set()
                    if fault == "finish":
                        break
                    if fault == "linger":  # three times the silence that would kill a driving one
                        wheels.close()
                        time.sleep(1.5)
                        break
                    if fault == "failed-stop":
                        os.kill(os.getpid(), signal.SIGINT)
    return 0


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("drive", "guard"))
    parser.add_argument("folder")
    args, rest = parser.parse_known_args(argv)
    return guard(args.folder, rest) if args.mode == "guard" else drive(args.folder, *rest)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

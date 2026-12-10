"""Running a node until SIGINT or SIGTERM, with a last word before the context goes."""

import signal
import sys
from collections.abc import Callable
from types import FrameType

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions


def _interrupt(signum: int, frame: FrameType | None) -> None:
    # Once: ros2 launch forwards SIGINT to a node that may have had its own, and a second one
    # must not interrupt the zero command or the clean-up.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def run[N: Node](
    make_node: Callable[[], N],
    args: list[str] | None = None,
    *,
    on_stop: Callable[[N], None] | None = None,
) -> None:
    """Spin ``make_node()`` on a ``SingleThreadedExecutor`` until SIGINT or SIGTERM, then call
    ``on_stop`` (a zero command) while the context is still valid, and shut down.

    rclpy's own signal handler would invalidate the context under a running callback (its next
    publish raises) and before ``on_stop``; Python's is not installed in a process started with
    SIGINT ignored (a background job of a script). So both signals are handled here explicitly.
    A ``ValueError`` while the node is built (a missing or wrong parameter) is printed as one line
    and exits with status 2; any other error propagates after ``on_stop``.
    """
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _interrupt)
    signal.signal(signal.SIGTERM, _interrupt)
    node: N | None = None
    try:
        node = make_node()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except ValueError as error:
        if node is not None:  # a callback's: the traceback matters
            raise
        print(error, file=sys.stderr)  # a parameter: one line says it
        raise SystemExit(2) from None
    finally:
        if node is not None:
            if on_stop is not None and rclpy.ok():  # not after an external shutdown
                on_stop(node)
            node.destroy_node()
        rclpy.try_shutdown()

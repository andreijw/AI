"""A settings dataclass's fields as a node's ROS parameters.

Each field is declared with dynamic typing and converted by its default's type, so
``-p v_max:=1`` (an integer) reads as ``1.0`` and ``-p start_pose:=[1, 2, 0]`` as floats. A field
without a default must be given; a missing or unreadable one ends construction with one
``ValueError`` that names it.
"""

import dataclasses
from typing import Any

from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node

_DYNAMIC = ParameterDescriptor(dynamic_typing=True)


def declare(node: Node, name: str, default: Any) -> Any:
    """Declare ``name`` (``default`` None: required, a list of floats) and return its value,
    converted to ``default``'s type."""
    value = node.declare_parameter(name, default, _DYNAMIC).value
    if value is None:
        raise ValueError(
            f"{node.get_name()}: parameter {name} is required (a list of numbers, -p {name}:=[...])"
        )
    try:
        if default is None:
            return tuple(float(v) for v in value)
        if isinstance(default, bool):
            return bool(value)
        return type(default)(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{node.get_name()}: parameter {name} must be like {default!r}, got {value!r}"
        ) from None


def declare_fields(node: Node, settings: type) -> dict[str, Any]:
    """Declare ``settings``' fields (a dataclass) and return their values by name."""
    return {
        field.name: declare(
            node, field.name, None if field.default is dataclasses.MISSING else field.default
        )
        for field in dataclasses.fields(settings)
    }

"""The stand-in for gpiod (tests/gpiod_stub.py) against the real package, where it is installed.

Every backend test in CI runs on the stand-in, so it must not drift from what it stands in for: a
method the backend calls with a name or a keyword the real gpiod does not have would pass CI and fail
on the robot. Skipped where gpiod is not installed (CI); run on the robot with the gpio extra."""

import dataclasses
import importlib
import importlib.util
import inspect
from operator import attrgetter

import pytest

from tests import gpiod_stub

needs_real_gpiod = pytest.mark.skipif(
    importlib.util.find_spec("gpiod") is None,
    reason='gpiod is not installed (pip install -e "./packages/rl-hardware[gpio]")',
)

pytestmark = needs_real_gpiod


@pytest.fixture(scope="module")
def real():
    return importlib.import_module("gpiod")


@pytest.fixture(scope="module")
def stub():
    return gpiod_stub.Kernel().module()


def parameters(function):
    """(name, kind, has a default) of each parameter but self."""
    return [
        (p.name, p.kind, p.default is not inspect.Parameter.empty)
        for p in inspect.signature(function).parameters.values()
        if p.name != "self"
    ]


@pytest.mark.parametrize("method", ["get_info", "get_line_info", "request_lines", "close"])
def test_the_chip_methods_have_the_real_signatures(real, stub, method):
    assert parameters(attrgetter(method)(stub.Chip)) == parameters(attrgetter(method)(real.Chip))


@pytest.mark.parametrize(
    "method",
    [
        "get_value",
        "set_value",
        "reconfigure_lines",
        "wait_edge_events",
        "read_edge_events",
        "release",
    ],
)
def test_the_request_methods_have_the_real_signatures(real, stub, method):
    assert parameters(attrgetter(method)(gpiod_stub.Request)) == parameters(
        attrgetter(method)(real.LineRequest)
    )


@pytest.mark.parametrize("enum", ["Direction", "Edge", "Clock", "Value", "Bias"])
def test_the_enums_have_the_members_the_stand_in_uses(real, enum):
    members = {m.name for m in attrgetter(enum)(gpiod_stub)}
    assert members <= {m.name for m in attrgetter(enum)(real.line)}


def test_the_edge_event_types_exist(real):
    assert {m.name for m in gpiod_stub.EdgeEvent.Type} <= {m.name for m in real.EdgeEvent.Type}


def test_the_value_of_a_level_is_truthy_when_active(real):
    assert bool(real.line.Value.ACTIVE) is True and bool(real.line.Value.INACTIVE) is False


@pytest.mark.parametrize(
    ("name", "stub_class"),
    [
        ("LineSettings", gpiod_stub.LineSettings),
        ("EdgeEvent", gpiod_stub.EdgeEvent),
    ],
)
def test_the_value_classes_have_the_fields_the_stand_in_sets(real, name, stub_class):
    real_fields = {f.name for f in dataclasses.fields(attrgetter(name)(real))}
    stub_fields = (
        {f.name for f in dataclasses.fields(stub_class)}
        if dataclasses.is_dataclass(stub_class)
        else {"event_type", "timestamp_ns", "line_offset", "global_seqno", "line_seqno"}
    )
    assert stub_fields <= real_fields


def test_the_info_classes_have_the_fields_the_stand_in_sets(real):
    from gpiod.chip_info import ChipInfo
    from gpiod.line_info import LineInfo

    assert {f.name for f in dataclasses.fields(gpiod_stub.ChipInfo)} <= {
        f.name for f in dataclasses.fields(ChipInfo)
    }
    assert {f.name for f in dataclasses.fields(gpiod_stub.LineInfo)} <= {
        f.name for f in dataclasses.fields(LineInfo)
    }


def test_the_exceptions_the_backend_catches_exist(real):
    assert issubclass(real.RequestReleasedError, Exception)
    assert issubclass(real.ChipClosedError, Exception)

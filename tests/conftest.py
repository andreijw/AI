"""Fixtures shared across test files."""

import os
import sys
from types import SimpleNamespace

import pytest

# MuJoCo chooses its GL backend when it is imported. On Linux the tests render offscreen through EGL,
# which needs no display; MUJOCO_GL set by the caller (osmesa, glfw) is kept.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
# Plots are saved, never shown: Agg, as on a machine with no display. Windows otherwise gets Tk, whose
# Tcl was intermittently not found ("Can't find a usable tk.tcl"). MPLBACKEND set by the caller is kept.
os.environ.setdefault("MPLBACKEND", "Agg")

import rl_core
from rl_core.challenges import CHALLENGES, registry
from tests.helpers import (
    FAKE_PACKAGE_PREFIX,
    clear_source_caches,
    first_party_entry_points,
    foreign_checkout_message,
    uses_onnx,
)


def pytest_configure(config):
    """Refuse to run against another checkout's code (a worktree using the main environment), then
    let discovery see this repository's challenges only, never a plugin installed beside them (a
    game). Before collection, because some test modules run discovery when they are imported."""
    message = foreign_checkout_message(config.rootpath, rl_core.__file__)
    if message is not None:
        pytest.exit(message, returncode=pytest.ExitCode.USAGE_ERROR)
    registry.challenge_entry_points = first_party_entry_points(registry.challenge_entry_points)


NATIVE_THREADS = {"clear_sdl", "mujoco_gl"}  # fixtures of tests that may start a native thread


def pytest_collection_modifyitems(items):
    """Run the tests that start a thread for the rest of the process after all the others: those
    that render through pygame (they use ``clear_sdl``; SDL starts a native thread) or open a MuJoCo
    GL context (``mujoco_gl``; a GL driver may start one), then those that need onnxruntime
    (importing it starts one). A test that forks afterwards (an async vector environment) could
    deadlock in the child (Python warns "This process ... is multi-threaded, use of fork() may lead
    to deadlocks"). Under pytest-xdist each worker runs its share in this order (``--dist load``,
    the default; ``loadfile`` and ``loadscope`` send a file's tests together and would break it), but
    execnet's receiver thread is already running in every worker, so there the order only keeps out
    the further native threads: a fork in a worker is always a fork of a threaded process."""
    items.sort(key=lambda item: (uses_onnx(item), bool(NATIVE_THREADS & set(item.fixturenames))))


@pytest.fixture(autouse=True)
def onnxruntime_only_in_onnx_tests(request):
    """Fail a test not marked needs_onnx that leaves onnxruntime imported: it would run before the
    tests that fork. A test that hides the onnx extra hides onnxruntime too (sys.modules[...] = None)."""
    yield
    if not uses_onnx(request.node) and sys.modules.get("onnxruntime") is not None:
        pytest.fail(
            "onnxruntime is imported, but this test is not marked needs_onnx (tests/helpers.py), so it "
            "runs before tests that fork: mark it, or hide onnxruntime as well as onnx"
        )


@pytest.fixture(autouse=True, scope="module")
def parsed_sources_per_module():
    """Drop the source trees a test module parsed (``parse_source``, ``source_nodes``) when it ends:
    the trees of the source and test files take about 250 MB, and the next module needs none of
    them."""
    yield
    clear_source_caches()


@pytest.fixture(autouse=True, scope="session")
def no_real_motor_guardian():
    """Fail a test that would start the real motor guardian, or run its recovery on the real plate: the
    Jetson these tests run on is the robot, and a guardian SIGKILLs the process that started it, here
    pytest. A test gives it a command of its own (tests/guardian_robot.py) and a plate."""
    from rl_hardware import motor_guardian

    spawn = motor_guardian.spawn

    def guarded_spawn(command):
        if motor_guardian.MODULE in command:
            pytest.fail("a test would start the real motor guardian: inject open_guardian")
        return spawn(command)

    def refuse(*args, **kwargs):
        pytest.fail(
            "a test would open the real MOTORplate: give the guardian open_plate and prepare"
        )

    real = SimpleNamespace(
        open_header_plate=motor_guardian.open_header_plate,
        prepare_header=motor_guardian.prepare_header,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(motor_guardian, "spawn", guarded_spawn)
        patch.setattr(motor_guardian, "open_header_plate", refuse)
        patch.setattr(motor_guardian, "prepare_header", refuse)
        yield real  # for the tests that run them on a fake header


@pytest.fixture
def isolated_registry(monkeypatch, tmp_path):
    """Put tmp_path on the import path and undo every registration and import afterwards."""
    monkeypatch.syspath_prepend(str(tmp_path))
    challenges, failures = dict(CHALLENGES), dict(registry.IMPORT_FAILURES)
    # Read before the test can replace the entry-point source.
    first_party = {ep.module.partition(".")[0] for ep in registry.challenge_entry_points()}
    modules = set(sys.modules)
    yield tmp_path
    # A real challenge first imported during the test stays in sys.modules, so it would never
    # register again: keep it, and drop what the test registered. Real means a module of this
    # repository's entry points, whatever its package is called.
    real = {
        key: cls
        for key, cls in CHALLENGES.items()
        if cls.__module__.partition(".")[0] in first_party
    }
    CHALLENGES.clear()
    CHALLENGES.update({**real, **challenges})
    registry.IMPORT_FAILURES.clear()
    registry.IMPORT_FAILURES.update(failures)
    for name in set(sys.modules) - modules:
        if name.startswith(FAKE_PACKAGE_PREFIX):
            del sys.modules[name]


@pytest.fixture
def clear_sdl(monkeypatch):
    """Unset the SDL drivers so a test sees what the script's headless rendering sets."""
    monkeypatch.delenv("SDL_VIDEODRIVER", raising=False)
    monkeypatch.delenv("SDL_AUDIODRIVER", raising=False)


@pytest.fixture
def mujoco_gl():
    """Skip unless MuJoCo can open an offscreen GL context here (MuJoCo installed: rl-hardware's
    virtual extra or rl-challenges' mujoco extra; and an EGL, OSMesa or display GL driver that
    works)."""
    try:
        import mujoco

        context = mujoco.GLContext(16, 16)
        context.make_current()
        context.free()
    except Exception as error:  # ImportError, mujoco.FatalError, or the GL binding's own errors
        pytest.skip(f"no offscreen MuJoCo rendering here: {error}")

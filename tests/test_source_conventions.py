"""Tests that scan the source tree for conventions no single unit test can enforce."""

import ast
import re
import sys
from pathlib import Path

import pytest

from tests.helpers import (
    FIRST_PARTY_DISCOVERY,
    package_of,
    parse_source,
    resolved_imports,
    source_nodes,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
# Each distribution's import packages live in packages/<dist>/src/; rl_core's in CORE_SRC.
SRC_ROOTS = sorted((REPO_ROOT / "packages").glob("*/src"))
CORE_SRC = REPO_ROOT / "packages" / "rl-core" / "src"


def _glob_src(pattern: str) -> list[Path]:
    """Every file matching ``pattern`` (relative to a src root) in any distribution, sorted."""
    return sorted(path for root in SRC_ROOTS for path in root.glob(pattern))


SOURCE_FILES = _glob_src("**/*.py") + [
    REPO_ROOT / "benchmark.py",
    REPO_ROOT / "train.py",
    REPO_ROOT / "record.py",
    REPO_ROOT / "export.py",
]

# Constructors for an owned generator. Everything else on numpy.random uses global state.
ALLOWED_NUMPY_RANDOM_NAMES = {"default_rng", "Generator", "SeedSequence", "PCG64"}


def _dotted_name(node: ast.AST) -> str:
    """Return 'np.random.shuffle' for the matching attribute chain, or '' if it is not one."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def global_numpy_random_uses(source: str) -> list[tuple[int, str]]:
    """
    Return (line, description) for each use of a global random generator in source.

    Flags any ``np.random.<name>`` / ``numpy.random.<name>`` reference outside the allow-list
    (calls and bare references alike), imports that bring numpy.random in under another name,
    and the standard library's ``random`` module. It does not follow aliases assigned at
    runtime (``r = np.random``) or NumPy imported under a name other than ``np``.
    """
    found: list[tuple[int, str]] = []
    for node in source_nodes(source):
        if isinstance(node, ast.Attribute):
            name = _dotted_name(node)
            module, _, member = name.rpartition(".")
            if module in {"np.random", "numpy.random"} and member not in ALLOWED_NUMPY_RANDOM_NAMES:
                found.append((node.lineno, name))
        elif isinstance(node, ast.ImportFrom):
            names = sorted(alias.name for alias in node.names)
            if node.module == "numpy.random" and set(names) - ALLOWED_NUMPY_RANDOM_NAMES:
                found.append((node.lineno, f"from numpy.random import {', '.join(names)}"))
            elif node.module == "numpy" and "random" in names:
                found.append((node.lineno, "from numpy import random"))
            elif node.module == "random":
                found.append((node.lineno, f"from random import {', '.join(names)}"))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "numpy.random" and alias.asname is not None:
                    found.append((node.lineno, f"import numpy.random as {alias.asname}"))
                elif alias.name == "random":
                    found.append((node.lineno, "import random"))
    return found


def test_no_bare_global_numpy_random_calls_in_source():
    """Every random draw comes from an owned, seeded generator, never NumPy's global one."""
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} {what}"
        for path in SOURCE_FILES
        for line, what in global_numpy_random_uses(path.read_text(encoding="utf-8"))
    ]

    assert not offenders, (
        "Use the object's own generator (rl_core.seeding.derive_rng) instead of the global one:\n"
        + "\n".join(offenders)
    )


def test_scan_covers_the_source_tree():
    """The scan is looking at real files, so an empty result means something."""
    names = {path.name for path in SOURCE_FILES}

    assert {"continuous_ppo.py", "trainer.py", "train.py", "record.py"} <= names
    assert all(path.exists() for path in SOURCE_FILES)


def test_scan_flags_global_calls_and_imports():
    """The scanner recognises each spelling of a global generator it claims to catch."""
    source = (
        "import numpy as np\n"
        "import numpy.random as npr\n"
        "from numpy.random import shuffle\n"
        "np.random.shuffle(x)\n"
        "numpy.random.seed(0)\n"
        "from numpy import random\n"
        "import random\n"
        "from random import choice\n"
        "sampler = np.random.rand\n"
    )

    assert sorted(global_numpy_random_uses(source)) == [
        (2, "import numpy.random as npr"),
        (3, "from numpy.random import shuffle"),
        (4, "np.random.shuffle"),
        (5, "numpy.random.seed"),
        (6, "from numpy import random"),
        (7, "import random"),
        (8, "from random import choice"),
        (9, "np.random.rand"),
    ]


def test_scan_allows_owned_generators():
    """Creating or annotating an owned generator is not a use of global state."""
    source = (
        "import numpy as np\n"
        "from numpy.random import Generator, default_rng\n"
        "rng: np.random.Generator = np.random.default_rng(0)\n"
        "other = np.random.Generator(np.random.PCG64(1))\n"
        "rng.shuffle(x)\n"
        "self._rng.standard_normal(3)\n"
    )

    assert global_numpy_random_uses(source) == []


# ---------------------------------------------------------------------------
# Package dependencies: rl_core never depends on a challenge, and nothing aliases modules
# ---------------------------------------------------------------------------


def _imported_modules(source: str) -> list[tuple[int, str]]:
    """(line, module) for every static import statement in source."""
    found: list[tuple[int, str]] = []
    for node in source_nodes(source):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.lineno, node.module))
    return found


def _source_files_under(package_glob: str) -> list[Path]:
    return _glob_src(f"{package_glob}/**/*.py")


def test_challenge_packages_do_not_import_the_benchmark_script():
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line}"
        for path in _source_files_under("rl_*")
        for line, module in _imported_modules(path.read_text(encoding="utf-8"))
        if module == "benchmark" or module.startswith("benchmark.")
    ]
    assert offenders == [], f"Import the challenge API from rl_core.challenges: {offenders}"


def test_rl_core_does_not_import_a_challenge_package():
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in _source_files_under("rl_core")
        for line, module in _imported_modules(path.read_text(encoding="utf-8"))
        if module.split(".")[0].startswith("rl_") and module.split(".")[0] != "rl_core"
    ]
    assert offenders == [], f"rl_core must not depend on a challenge: {offenders}"


def test_the_training_package_imports_no_challenge_and_not_the_robustness_benchmark():
    """The challenges import the training package (budgets, curriculum); training importing them back was
    the one package cycle, broken in 0.2.0 by moving the robustness benchmark to rl_core.robustness."""
    files = _source_files_under("rl_core/training")
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in files
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if module.split(".")[:2] in (["rl_core", "challenges"], ["rl_core", "robustness"])
    ]
    assert files, "The scan found no training modules to check."
    assert offenders == [], f"rl_core.training must not import a challenge: {offenders}"


def test_environment_packages_do_not_import_the_agents_package():
    # An environment wrapper is built before any agent and must not depend on one; the config
    # readers both use live in rl_core.utils.config_values.
    files = _source_files_under("rl_*/environments")  # rl_core's and every challenge's
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in files
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if module == "rl_core.agents" or module.startswith("rl_core.agents.")
    ]
    assert files, "The scan found no environment modules to check."
    assert offenders == [], f"Environments must not import the agents package: {offenders}"


NAVIGATION_SRC = REPO_ROOT / "packages" / "rl-navigation" / "src" / "rl_navigation"
HARDWARE_SRC = REPO_ROOT / "packages" / "rl-hardware" / "src" / "rl_hardware"
# The hardware interfaces (GPIO, range finder) and their fakes depend on nothing of rl_navigation, so
# they move to a distribution of their own by a rename (ARCHITECTURE.md, the move trigger).
PORTABLE_HARDWARE_MODULES = (
    "gpio.py",
    "fake_gpio.py",
    "range_finder.py",
    "fake_range_finder.py",
    "pin_map.py",
    "orin_nano_pins.py",
    "led.py",
    "motors.py",
    "fake_motors.py",
    "spi.py",
    "fake_spi.py",
    "motorplate.py",
    "motorplate_device.py",
    "cli_args.py",
    "closing.py",
    "wheel_model.py",
    "motorplate_sim.py",
    "values.py",
    "audio/__init__.py",
    "audio/microphone.py",
    "audio/arecord_microphone.py",
    "audio/speaker.py",
    "audio/fake_speaker.py",
    "audio/alsa.py",
    "audio/aplay_speaker.py",
    "runtime/sound.py",
    "voice/__init__.py",
    "voice/speech.py",
    "voice/fake_speech.py",
    "voice/intents.py",
    "voice/settings.py",
    "voice/events.py",
    "voice/listener.py",
    "voice/lines.py",
    "perception/__init__.py",
    "perception/detection.py",
)
# Full module names: a subpackage's portable module does not make its siblings portable. A package's
# __init__ is scanned but is not a name to import through.
PORTABLE_HARDWARE_IMPORTS = frozenset(
    "rl_hardware." + name.removesuffix(".py").replace("/", ".")
    for name in PORTABLE_HARDWARE_MODULES
    if not name.endswith("__init__.py")
)


def _portable(module: str) -> bool:
    """``module`` is a portable module, or a name imported from one (``from x import y`` gives
    ``x.y``)."""
    return (
        module in PORTABLE_HARDWARE_IMPORTS
        or module.rpartition(".")[0] in PORTABLE_HARDWARE_IMPORTS
    )


def test_the_portable_check_compares_full_module_names():
    assert _portable("rl_hardware.voice.intents.Stop")
    assert _portable("rl_hardware.gpio")
    assert not _portable("rl_hardware.voice.not_portable"), "a sibling is not portable by package"
    assert not _portable("rl_hardware.drive.DifferentialDrive")


def test_the_hardware_interfaces_and_their_fakes_import_only_the_standard_library_and_each_other():
    files = [HARDWARE_SRC / name for name in PORTABLE_HARDWARE_MODULES]
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in files
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if module.split(".")[0] not in sys.stdlib_module_names and not _portable(module)
    ]
    assert offenders == [], (
        f"{', '.join(PORTABLE_HARDWARE_MODULES)} may import the standard library and each other "
        f"only: {offenders}"
    )


def _module_level_imports(path):
    """(line, module) of the imports that run when a file is imported: not those inside a function."""
    found = []
    for node in parse_source(path.read_text(encoding="utf-8")).body:
        for inner in ast.walk(node) if isinstance(node, ast.If | ast.Try) else [node]:
            if isinstance(inner, ast.Import):
                found.extend((inner.lineno, alias.name) for alias in inner.names)
            elif isinstance(inner, ast.ImportFrom) and inner.module:
                found.append((inner.lineno, inner.module))
    return found


def test_the_gpiod_backend_imports_gpiod_only_inside_functions():
    """The backend imports the standard library and the GPIO interface, and gpiod (the gpio extra) only
    when a chip is opened: importing the module, and the CLI that lists pins, needs no gpiod."""
    path = HARDWARE_SRC / "linux_gpio.py"
    source = path.read_text(encoding="utf-8")
    everything = {m.split(".")[0] for _, m in resolved_imports(source, package_of(path))}
    allowed = {"gpiod", "rl_hardware", *sys.stdlib_module_names}
    assert everything <= allowed, f"linux_gpio.py imports {sorted(everything - allowed)}"
    own = {
        ".".join(m.split(".")[:2])
        for _, m in resolved_imports(source, package_of(path))
        if m.startswith("rl_hardware")
    }
    assert own <= {"rl_hardware.gpio"}, f"linux_gpio.py may import rl_hardware.gpio only: {own}"
    top = [m for _, m in _module_level_imports(path) if m.split(".")[0] == "gpiod"]
    assert top == [], f"linux_gpio.py imports gpiod when imported: {top}"
    assert "gpiod" in everything, "the scan found no gpiod import to guard"


def test_the_pin_listing_tool_imports_no_third_party_package():
    path = HARDWARE_SRC / "gpio_cli.py"
    modules = {
        m.split(".")[0]
        for _, m in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
    }
    assert modules <= {"rl_hardware", *sys.stdlib_module_names}, sorted(modules)
    assert not any(m.split(".")[0] == "gpiod" for _, m in _module_level_imports(path)), (
        "gpio_cli.py reaches gpiod through linux_gpio, lazily"
    )


def test_nothing_imports_the_hardware_tools():
    """The tools are run as modules (python -m rl_hardware.gpio_cli), like calibration; the voice
    tool's only importer is its package's __main__."""
    tools = {
        "gpio_cli": {"gpio_cli.py"},
        "motorplate_cli": {"motorplate_cli.py"},
        "calibration": {"calibration.py"},
        "drive_calibration": {"drive_calibration.py"},
        "voice.cli": {"voice/cli.py", "voice/__main__.py"},
    }
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line}"
        for tool, own in tools.items()
        for path in sorted((REPO_ROOT / "packages").glob("*/src/**/*.py"))
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if module.startswith(f"rl_hardware.{tool}")
        and own.isdisjoint({path.name, "/".join(path.parts[-2:])})
    ]
    assert offenders == [], offenders


def test_the_spidev_backend_imports_only_the_standard_library_and_fcntl_only_when_opening():
    """fcntl is Linux's: importing the backend works on Windows, where the dev boxes are set up, and
    the backend needs no compiled package (the spidev ioctl is built by hand)."""
    path = HARDWARE_SRC / "linux_spi.py"
    source = path.read_text(encoding="utf-8")
    imported = resolved_imports(source, package_of(path))
    third_party = {
        ".".join(m.split(".")[:2])
        for _, m in imported
        if m.split(".")[0] not in sys.stdlib_module_names
    }
    assert third_party <= {"rl_hardware.spi"}, f"linux_spi.py imports {sorted(third_party)}"
    top = [m for _, m in _module_level_imports(path) if m == "fcntl"]
    assert top == [], "linux_spi.py imports fcntl when imported"
    assert "fcntl" in {m for _, m in imported}, "the scan found no fcntl import to guard"


# The modules of rl_hardware that start a process, with Linux's modules they need for it: the microphone
# (arecord), the speaker (aplay) and the motor guardian (this interpreter), each from an argument list,
# and what the two ALSA tools share (audio/alsa.py), which waits for their processes.
PROCESS_MODULES = {
    "audio/alsa.py": set(),
    "audio/aplay_speaker.py": set(),
    "audio/arecord_microphone.py": {"select", "fcntl", "termios"},
    "motor_guardian.py": {"select", "fcntl", "termios"},
}


def test_only_the_microphone_the_speaker_and_the_motor_guardian_run_processes_in_rl_hardware():
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line}"
        for path in sorted(HARDWARE_SRC.rglob("*.py"))
        if path.relative_to(HARDWARE_SRC).as_posix() not in PROCESS_MODULES
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if module.split(".")[0] == "subprocess"
    ]
    assert offenders == [], f"only {sorted(PROCESS_MODULES)} may import subprocess: {offenders}"


@pytest.mark.parametrize(("name", "linux_only"), PROCESS_MODULES.items(), ids=PROCESS_MODULES)
def test_a_module_that_runs_processes_imports_linux_modules_only_when_opening(name, linux_only):
    """So that it imports on Windows."""
    path = HARDWARE_SRC / name
    imported = {m for _, m in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))}
    assert {"subprocess", *linux_only} <= imported, "the scan found the imports"
    top = {m for _, m in _module_level_imports(path)}
    assert top.isdisjoint(linux_only), "Linux modules only when opening"


# Only the runner reaches a drive: every source asks through its step's outputs, and the command
# arbiter decides. The scan matches a receiver *named* drive (``drive.halt()``,
# ``self._bundle.drive.command``, ``self._drive.resume``), called or not, so a drive under another
# name slips past it: it is a convention, not a proof. The voice listener halts at once, from its own
# thread, after posting its stop.
DRIVE_METHODS = frozenset({"command", "halt", "resume"})
DRIVE_RECEIVERS = {
    "runtime/runner.py": DRIVE_METHODS,
    "voice/listener.py": frozenset({"halt"}),
}


def drive_receivers(source: str) -> list[tuple[int, str]]:
    """``(line, method)`` of each ``command``, ``halt`` or ``resume`` read off a name ``drive``
    (or ``_drive``) in ``source``."""
    found = []
    for node in source_nodes(source):
        if not isinstance(node, ast.Attribute) or node.attr not in DRIVE_METHODS:
            continue
        receiver = node.value
        name = receiver.attr if isinstance(receiver, ast.Attribute) else getattr(receiver, "id", "")
        if name.lstrip("_") == "drive":
            found.append((node.lineno, node.attr))
    return sorted(found)


def drive_offenders(sources: dict[str, str]) -> list[str]:
    """``name:line method`` of each drive reached by a module, by its name under ``rl_hardware``,
    that :data:`DRIVE_RECEIVERS` does not allow it."""
    return [
        f"{name}:{line} {method}"
        for name, source in sources.items()
        for line, method in drive_receivers(source)
        if method not in DRIVE_RECEIVERS.get(name, ())
    ]


def test_only_the_runner_reaches_a_drive_and_the_voice_listener_only_halts_it():
    sources = {
        path.relative_to(HARDWARE_SRC).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(HARDWARE_SRC.rglob("*.py"))
    }
    offenders = drive_offenders(sources)
    assert offenders == [], f"a source asks the arbiter, it does not drive: {offenders}"


def test_the_drive_receiver_filter_flags_a_module_not_allowed_and_a_method_not_allowed():
    planted = {
        "virtual/new_source.py": "drive.command(0.1, 0.0)\n",
        "voice/listener.py": "self._drive.halt()\nself._drive.command(0.0, 0.0)\n",
        "runtime/runner.py": "drive.halt()\ndrive.resume()\ndrive.command(0.0, 0.0)\n",
    }
    assert drive_offenders(planted) == [
        "virtual/new_source.py:1 command",
        "voice/listener.py:2 command",
    ]


def test_the_drive_receiver_scan_sees_each_spelling():
    source = """
drive.command(0.1, 0.0)
self._drive.halt()
self._bundle.drive.resume()
stop = robot.drive.halt
self.drives.halt()
drive.halted
"""
    assert drive_receivers(source) == [(2, "command"), (3, "halt"), (4, "resume"), (5, "halt")]


@pytest.mark.parametrize("name", sorted(DRIVE_RECEIVERS))
def test_the_drive_receiver_exemptions_are_still_needed(name):
    path = HARDWARE_SRC / name
    used = {method for _, method in drive_receivers(path.read_text(encoding="utf-8"))}
    assert used == DRIVE_RECEIVERS[name], f"{name} uses {sorted(used)}"


# A Bandit waiver names the checks it waives (``# nosec B603``), never all of them (``# nosec``).
NOSEC = re.compile(r"#\s*nosec\b(.*)")


def nosec_without_a_check(source: str) -> list[int]:
    """The lines of ``source`` whose ``# nosec`` names no Bandit check (``B`` and three digits)."""
    return [
        number
        for number, line in enumerate(source.splitlines(), start=1)
        if (found := NOSEC.search(line)) and not re.match(r"\s*B\d{3}\b", found.group(1))
    ]


def test_every_bandit_waiver_names_the_checks_it_waives():
    scripts = sorted((REPO_ROOT / "scripts").glob("*.py"))
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line}"
        for path in SOURCE_FILES + scripts
        for line in nosec_without_a_check(path.read_text(encoding="utf-8"))
    ]
    assert offenders == [], f"a bare # nosec waives every check: name them {offenders}"


def test_the_waiver_scan_sees_a_bare_nosec():
    source = "import subprocess  # nosec\nimport os  # nosec B404 - why\nx = 1  # nosec: B603\n"
    assert nosec_without_a_check(source) == [1, 3]


# What rl_hardware may use of rl_navigation: the simulator, the statistics and the MP4 writer, never
# the estimators, planners or their command-line tools (ARCHITECTURE.md).
NAVIGATION_FOR_HARDWARE = ("rl_navigation.sim", "rl_navigation.stats", "rl_navigation.video")
# The exception: the robot runtime's navigation-task steps. The exploring step drives a robot with
# SLAM and the frontier explorer and saves the map it built; the go-to step localizes on a saved map
# and drives to a place; the settings they share plan with planning (the maintainer's decisions,
# 2026-12-14 and 2026-12-22). Each is imported only for its task; the virtual robot's command line
# runs them and imports none of these.
EXPLORER_MODULES = (
    HARDWARE_SRC / "runtime" / "explore.py",
    HARDWARE_SRC / "runtime" / "localize.py",
    HARDWARE_SRC / "runtime" / "navigation.py",
)
NAVIGATION_FOR_EXPLORER = (
    *NAVIGATION_FOR_HARDWARE,
    "rl_navigation.autonomy",
    "rl_navigation.planning",
    "rl_navigation.mapping.saved_map",
)


def _navigation_allowed(path):
    return NAVIGATION_FOR_EXPLORER if path in EXPLORER_MODULES else NAVIGATION_FOR_HARDWARE


def test_hardware_imports_only_the_simulator_statistics_and_video_writer_of_rl_navigation():
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in sorted(HARDWARE_SRC.rglob("*.py"))
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if module.split(".")[0] == "rl_navigation"
        and not any(
            module == name or module.startswith(f"{name}.") for name in _navigation_allowed(path)
        )
    ]
    gone = [str(path.relative_to(REPO_ROOT)) for path in EXPLORER_MODULES if not path.is_file()]
    assert gone == [], f"the exceptions name modules that are gone: {gone}"
    assert offenders == [], (
        f"rl_hardware may import {', '.join(NAVIGATION_FOR_HARDWARE)} only, and its exploring "
        f"and go-to steps also autonomy, planning and the saved map: {offenders}"
    )


def test_the_library_below_hardware_does_not_import_it():
    """The simulator, estimation, mapping, SLAM and planning run without any device code; rl-hardware
    builds on rl-navigation, never the reverse."""
    files = [
        path
        for package in ("sim", "estimation", "mapping", "slam", "planning")
        for path in sorted((NAVIGATION_SRC / package).glob("**/*.py"))
    ]
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in files
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if module.startswith("rl_hardware")
    ]
    assert files, "The scan found no navigation modules to check."
    assert offenders == [], f"Only code above rl_hardware may import it: {offenders}"


ROS_SRC = REPO_ROOT / "packages" / "rl-ros" / "src" / "rl_ros"
#: What only rl_ros.nodes may import: the ROS client library, the message packages and tf2 (from apt).
ROS_IMPORTS = ("rclpy", "tf2_ros", "builtin_interfaces")
#: What rl_ros may use of rl_navigation: the robot side, never the Gymnasium layer or a desk tool.
NAVIGATION_FOR_ROS = (
    "rl_navigation.sim",
    "rl_navigation.mapping.grid",
    "rl_navigation.planning",
    "rl_navigation.autonomy",
)


def _is_ros_import(module: str) -> bool:
    top = module.split(".")[0]
    return top in ROS_IMPORTS or top.split("_")[-1] == "msgs"


def test_only_the_ros_nodes_import_ros():
    """rclpy and the message packages come from apt, not pip: every other module of rl_ros runs
    and is tested where ROS is not installed (CI)."""
    files = sorted(ROS_SRC.rglob("*.py"))
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in files
        if "nodes" not in path.relative_to(ROS_SRC).parts
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if _is_ros_import(module)
    ]
    assert files, "The scan found no rl_ros modules to check."
    assert offenders == [], f"Only rl_ros.nodes may import ROS: {offenders}"


def test_nothing_in_the_libraries_imports_ros():
    files = [
        path for root in SRC_ROOTS if root.parent.name != "rl-ros" for path in root.rglob("*.py")
    ]
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in files
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if _is_ros_import(module) or module.split(".")[0] == "rl_ros"
    ]
    assert offenders == [], f"rl_ros builds on the libraries, never the reverse: {offenders}"


def test_ros_imports_only_the_robot_side_of_rl_navigation():
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in sorted(ROS_SRC.rglob("*.py"))
        for line, module in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
        if module.split(".")[0] == "rl_navigation"
        and not any(module == name or module.startswith(f"{name}.") for name in NAVIGATION_FOR_ROS)
    ]
    assert offenders == [], f"rl_ros may import {', '.join(NAVIGATION_FOR_ROS)} only: {offenders}"


def test_resolved_imports_see_every_way_of_naming_the_agents_package():
    source = (
        "from ..agents.config_values import flag\n"
        "from .. import agents\n"
        "from rl_core import agents\n"
        "from . import base_env\n"
        "import numpy\n"
    )
    found = resolved_imports(source, ["rl_core", "environments"])
    assert (1, "rl_core.agents.config_values") in found
    assert (2, "rl_core.agents") in found
    assert (3, "rl_core.agents") in found
    assert (4, "rl_core.environments.base_env") in found
    assert (5, "numpy") in found


def test_no_source_file_registers_modules_under_another_name():
    offenders = []
    for path in SOURCE_FILES:
        for node in source_nodes(path.read_text(encoding="utf-8")):
            if isinstance(node, ast.Attribute) and _dotted_name(node) == "sys.modules":
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert offenders == [], f"sys.modules aliasing hides import cycles: {offenders}"


def test_import_scan_sees_both_import_forms():
    source = "import benchmark\nfrom rl_cartpole.benchmark import X\nfrom . import y\n"
    assert _imported_modules(source) == [(1, "benchmark"), (2, "rl_cartpole.benchmark")]


# Building a generator from a seed with any of these equals default_rng(seed).
SEEDED_GENERATOR_CONSTRUCTORS = ("default_rng", "Generator", "PCG64", "SeedSequence")


def seeded_default_rng_calls(source: str) -> list[int]:
    """Lines that build a generator from an argument (a seed) directly, instead of with ``derive_rng``."""
    lines = []
    for node in source_nodes(source):
        is_call = isinstance(node, ast.Call) and _dotted_name(node.func).endswith(
            SEEDED_GENERATOR_CONSTRUCTORS
        )
        if is_call and (node.args or node.keywords):
            lines.append(node.lineno)
    return lines


def test_agents_seed_generators_through_named_streams():
    """An agent's generators come from rl_core.seeding.derive_rng(seed, <stream>): default_rng(seed) would repeat
    the environment's start-state numbers (CHANGELOG.md, 2026-10-19)."""
    agent_files = sorted((CORE_SRC / "rl_core" / "agents").glob("*.py"))
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line}"
        for path in agent_files
        for line in seeded_default_rng_calls(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        "Use derive_rng(seed, <stream>) instead of default_rng(seed):\n" + "\n".join(offenders)
    )


def test_the_seeded_default_rng_scan_flags_what_it_claims():
    source = (
        "import numpy as np\nnp.random.default_rng(3)\nnp.random.default_rng()\ndefault_rng(seed=1)\n"
        "np.random.Generator(np.random.PCG64(5))\n"
    )
    assert seeded_default_rng_calls(source) == [2, 4, 5, 5]


# ---------------------------------------------------------------------------
# Agent tests go through the public interface; private access lives in tests/agent_internals.py
# ---------------------------------------------------------------------------

# Every test file is held to the agents' public interface (CHANGELOG.md,
# 2026-10-20), except these, which test something other than an agent and reach into it on purpose.
PRIVATE_ACCESS_EXEMPT = {
    "test_environment.py": "environment wrapper internals (action noise, domain randomization)",
    "test_pendulum.py": "environment wrapper internals (action noise)",
    "test_replay_buffer.py": "the buffer's write index",
    "test_removed_names.py": "which names a module still has (computed hasattr, vars)",
}
# The shared fixtures and helpers too: what they reach into, every test reaches into.
AGENT_TEST_FILES = sorted(
    path
    for path in [
        *(REPO_ROOT / "tests").glob("test_*.py"),
        REPO_ROOT / "tests" / "conftest.py",
        REPO_ROOT / "tests" / "helpers.py",
    ]
    if path.name not in PRIVATE_ACCESS_EXEMPT
)

_PRIVATE_NAME = re.compile(r"_[A-Za-z]\w*")


def _is_bare_super(node: ast.AST) -> bool:
    """True for a zero-argument ``super()`` call; ``super(T, obj)`` can reach any object."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "super"
        and not node.args
        and not node.keywords
    )


def _describe_owner(node: ast.Attribute) -> str:
    """'agent._W1' for a name chain, 'super(...)._forward' for an argumented super(), else '...'."""
    if isinstance(node.value, ast.Call) and _dotted_name(node.value.func) == "super":
        return f"super(...).{node.attr}"
    return _dotted_name(node) or "..."


def private_accesses(source: str) -> list[tuple[int, str]]:
    """
    Return (line, description) for each way source reaches an object's private member.

    Flags ``obj._name`` on anything but ``self``, ``cls`` or a zero-argument ``super()`` (a test
    double calling its own inherited hook); ``obj.__dict__``; a string literal that is a private
    name (as passed to ``getattr``, ``setattr`` or ``monkeypatch.setattr``, or listed for a loop
    over them); ``getattr``, ``setattr``, ``hasattr`` or ``delattr`` with a computed name;
    ``vars(...)``, ``dir(...)`` and ``inspect.getmembers(...)``, which list private members
    wholesale; and importing a private name. Other dunder names are allowed.
    """
    found: list[tuple[int, str]] = []
    for node in source_nodes(source):
        if isinstance(node, ast.Attribute):
            owner = node.value.id if isinstance(node.value, ast.Name) else ""
            if _is_bare_super(node.value):
                owner = "super()"
            private = node.attr.startswith("_") and not node.attr.startswith("__")
            if (private and owner not in {"self", "cls", "super()"}) or node.attr == "__dict__":
                found.append((node.lineno, _describe_owner(node)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _PRIVATE_NAME.fullmatch(node.value) and not node.value.startswith("__"):
                found.append((node.lineno, repr(node.value)))
        elif isinstance(node, ast.Call):
            name = _dotted_name(node.func)
            if name in {"vars", "dir", "inspect.getmembers"}:
                found.append((node.lineno, f"{name}(...)"))
            elif name in {"getattr", "setattr", "hasattr", "delattr"} and len(node.args) > 1:
                literal = isinstance(node.args[1], ast.Constant)
                if not literal:
                    found.append((node.lineno, f"{name} with a computed name"))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name.startswith("_") and not alias.name.startswith("__"):
                    found.append((node.lineno, f"import {alias.name}"))
    return found


def test_migrated_agent_tests_use_only_the_public_interface():
    """Private agent state is read only through tests/agent_internals.py, so a refactor with no
    behaviour change touches one helper instead of every test."""
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} {what}"
        for path in AGENT_TEST_FILES
        for line, what in private_accesses(path.read_text(encoding="utf-8"))
    ]

    assert not offenders, (
        "Assert through select_action, update's metrics or save/load; for maths, go through "
        "tests/agent_internals.py:\n" + "\n".join(offenders)
    )


def test_private_access_exemptions_name_existing_files():
    """A renamed or deleted test file must leave the exemption list, or the list goes stale."""
    existing = {path.name for path in (REPO_ROOT / "tests").glob("test_*.py")}
    assert set(PRIVATE_ACCESS_EXEMPT) <= existing
    assert {"test_agents_extensive.py", "test_ddpg_agent.py"} <= {p.name for p in AGENT_TEST_FILES}


def test_private_access_exemptions_are_still_needed():
    """An exempt file that no longer reaches into anything private leaves the list, so the
    public-interface check covers it again."""
    stale = [
        name
        for name in PRIVATE_ACCESS_EXEMPT
        if not private_accesses((REPO_ROOT / "tests" / name).read_text(encoding="utf-8"))
    ]
    assert not stale, f"Remove from PRIVATE_ACCESS_EXEMPT, nothing private is reached: {stale}"


def test_private_access_scan_flags_each_spelling():
    """The scanner recognises each way a test can reach a private member that it claims to catch."""
    source = (
        "agent._W1\n"
        "run.agent._forward(x)\n"
        "getattr(agent, '_b1')\n"
        "monkeypatch.setattr(agent, '_loss_and_grads', spy)\n"
        "names = ('_W_pi', '_W_v')\n"
        "vars(agent)\n"
        "agent.__dict__\n"
        "getattr(agent, f'_{name}')\n"
        "setattr(agent, name, value)\n"
        "dir(agent)\n"
        "inspect.getmembers(agent)\n"
        "from rl_core.agents.returns import _helper\n"
        "super(ReinforceAgent, agent)._forward(x)\n"
    )

    assert sorted(private_accesses(source)) == [
        (1, "agent._W1"),
        (2, "run.agent._forward"),
        (3, "'_b1'"),
        (4, "'_loss_and_grads'"),
        (5, "'_W_pi'"),
        (5, "'_W_v'"),
        (6, "vars(...)"),
        (7, "agent.__dict__"),
        (8, "getattr with a computed name"),
        (9, "setattr with a computed name"),
        (10, "dir(...)"),
        (11, "inspect.getmembers(...)"),
        (12, "import _helper"),
        (13, "super(...)._forward"),
    ]


def test_private_access_scan_allows_self_dunders_and_plain_strings():
    """A test double's own members, reached through self, cls or a zero-argument super(), are its
    own: super()._hook() reaches nothing self._hook() does not."""
    source = (
        "self._W1 = 0\n"
        "cls._registry\n"
        "super()._add_observation_noise(obs)\n"
        "agent.__class__.__name__\n"
        "'__init__'\n"
        "match = 'weights_change'\n"
        "agent.select_action(obs)\n"
        "_local_helper(agent)\n"
    )

    assert private_accesses(source) == []


# PyTorch is an optional backend: only these modules import it, and they are loaded only through
# an agent's BACKENDS when a config chooses them (BaseAgent.class_for_config).
TORCH_MODULE_GLOB = "rl_core/agents/torch_*.py"


def torch_imports(source: str) -> list[tuple[int, str]]:
    """(line, what) for every import of torch or of a torch_* module, relative imports included."""
    found: list[tuple[int, str]] = []
    for node in source_nodes(source):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = "." * node.level + (node.module or "")
            names = [base] + [f"{base}.{alias.name}" for alias in node.names]
        else:
            continue
        for name in names:
            parts = [part for part in name.split(".") if part]
            if (parts and parts[0] == "torch" and not name.startswith(".")) or any(
                part.startswith("torch_") for part in parts
            ):
                found.append((node.lineno, name))
                break
    return found


def test_only_the_torch_backend_modules_import_torch():
    torch_modules = set(_glob_src(TORCH_MODULE_GLOB))
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in SOURCE_FILES
        if path not in torch_modules
        for line, module in torch_imports(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        "Only rl_core/agents/torch_*.py may import torch, and nothing may import those modules: "
        "name them in an agent's BACKENDS instead:\n" + "\n".join(offenders)
    )


def test_the_torch_import_scan_sees_every_spelling():
    source = (
        "import torch\n"
        "from torch import nn\n"
        "from .torch_ddpg_agent import TorchDDPGAgent\n"
        "from . import torch_ddpg_agent\n"
        "def f():\n    from rl_core.agents.torch_ddpg_agent import TorchDDPGAgent\n"
        "import torchvision_like_name_is_fine\n"
        "from .ddpg_agent import DDPGAgent\n"
    )
    assert [line for line, _ in torch_imports(source)] == [1, 2, 3, 4, 6]


def test_the_torch_scan_covers_a_backend_module():
    assert _glob_src(TORCH_MODULE_GLOB), "the scan should see the torch modules"


# onnx and onnxruntime are the optional onnx extra: only this module imports them, and only inside
# its functions, so the rest of the export (and the C header) works without them.
ONNX_MODULE = "rl_core/export/onnx_model.py"


def onnx_imports(source: str) -> list[tuple[int, str, bool]]:
    """(line, what, at module level) for every import of onnx or onnxruntime."""
    return imports_of(source, ("onnx", "onnxruntime"))


def imports_of(source: str, roots: tuple[str, ...]) -> list[tuple[int, str, bool]]:
    """(line, what, at module level) for every import of a package in ``roots``."""
    nodes = source_nodes(source)
    tree = nodes[0]  # the Module node, from the same cache entry as the nodes: the ids match
    assert isinstance(tree, ast.Module)
    top_level = {id(node) for node in tree.body}
    found: list[tuple[int, str, bool]] = []
    for node in nodes:
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        else:
            continue
        for name in names:
            if name.split(".")[0] in roots:
                found.append((node.lineno, name, id(node) in top_level))
                break
    return found


def test_only_the_onnx_module_imports_onnx_and_only_inside_functions():
    onnx_module = CORE_SRC / ONNX_MODULE
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in SOURCE_FILES
        for line, module, top_level in onnx_imports(path.read_text(encoding="utf-8"))
        if path != onnx_module or top_level
    ]
    assert not offenders, (
        f"Only {ONNX_MODULE} may import onnx or onnxruntime, inside its functions:\n"
        + "\n".join(offenders)
    )


# MuJoCo is rl-hardware's optional virtual extra: only rl_hardware.virtual imports it, and only inside
# its functions (or for type checking), so importing rl_hardware, or the virtual package, needs no MuJoCo.
VIRTUAL_PACKAGE = "rl_hardware/virtual/"


def test_only_the_virtual_robot_imports_mujoco_and_only_inside_functions():
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in SOURCE_FILES
        for line, module, top_level in imports_of(path.read_text(encoding="utf-8"), ("mujoco",))
        if VIRTUAL_PACKAGE not in path.as_posix() or top_level
    ]
    assert not offenders, (
        f"Only {VIRTUAL_PACKAGE} may import mujoco, inside its functions:\n" + "\n".join(offenders)
    )


def test_the_mujoco_import_scan_covers_the_virtual_robot():
    scanned = [path for path in SOURCE_FILES if VIRTUAL_PACKAGE in path.as_posix()]
    assert len(scanned) >= 4, "the scan should see rl_hardware.virtual's modules"
    assert any(imports_of(path.read_text(encoding="utf-8"), ("mujoco",)) for path in scanned)


def test_the_onnx_import_scan_sees_every_spelling():
    source = (
        "import onnx\n"
        "from onnx import helper\n"
        "import onnxruntime as ort\n"
        "def f():\n    from onnx.reference import ReferenceEvaluator\n"
        "import onnxish_name_is_fine\n"
    )
    assert [(line, top) for line, _, top in onnx_imports(source)] == [
        (1, True),
        (2, True),
        (3, True),
        (5, False),
    ]


def test_the_onnx_scan_covers_the_onnx_module():
    assert (CORE_SRC / ONNX_MODULE) in SOURCE_FILES


def test_importing_the_framework_does_not_load_torch():
    """Training, the challenges and every agent import without PyTorch, installed or not."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "import rl_core, rl_core.agents, rl_core.training, rl_core.challenges; "
        + FIRST_PARTY_DISCOVERY
        + "rl_core.challenges.discover_challenges(); "
        "print('torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", "importing the framework should not load torch"


# A package's __main__.py runs its entry point only under the guard: the release smoke test
# (scripts/release.py smoke-all) imports every module of each wheel, and an unguarded call would
# start the command line there.
MAIN_MODULE_GLOB = "**/__main__.py"


def _is_main_guard(node: ast.stmt) -> bool:
    """``if __name__ == "__main__":``, either way round."""
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    test = node.test
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    sides = [test.left, test.comparators[0]]
    names = [s.id for s in sides if isinstance(s, ast.Name)]
    constants = [s.value for s in sides if isinstance(s, ast.Constant)]
    return names == ["__name__"] and constants == ["__main__"]


def _run_at_import(statement: ast.stmt) -> list[ast.AST]:
    """The parts of a module-level statement that run when the module is imported: all of it,
    but a function's body, a class's methods' bodies and the ``__main__`` guard's own body."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        arguments = statement.args
        return [
            *statement.decorator_list,
            *arguments.defaults,
            *(default for default in arguments.kw_defaults if default is not None),
        ]
    if isinstance(statement, ast.ClassDef):
        parts: list[ast.AST] = [*statement.decorator_list, *statement.bases, *statement.keywords]
        for child in statement.body:
            parts.extend(_run_at_import(child))
        return parts
    if _is_main_guard(statement):
        assert isinstance(statement, ast.If)
        return [part for child in statement.orelse for part in _run_at_import(child)]
    return [statement]


def unguarded_calls(source: str) -> list[int]:
    """Lines of the calls a module makes at import, outside the ``__main__`` guard's body."""
    return sorted(
        node.lineno
        for statement in parse_source(source).body
        for part in _run_at_import(statement)
        for node in ast.walk(part)
        if isinstance(node, ast.Call)
    )


def test_every_main_module_calls_its_entry_point_only_under_the_guard():
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line}"
        for path in _glob_src(MAIN_MODULE_GLOB)
        for line in unguarded_calls(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        'Call the entry point inside `if __name__ == "__main__":` (importing the module must not '
        "run it):\n" + "\n".join(offenders)
    )


def test_the_main_guard_scan_sees_an_unguarded_call():
    source = (
        '"""Doc."""\n'
        "from x import main\n"
        "main()\n"
        "result = main()\n"
        'if "__main__" == __name__:\n    main()\n'
        'if __name__ == "__main__":\n    main()\n'
        'if __name__ != "__main__":\n    main()\n'
        "def f():\n    main()\n"
        'if __name__ == "__main__":\n    pass\nelse:\n    main()\n'
        "class C:\n    x = main()\n    def m(self):\n        main()\n"
        "@main()\ndef g(a=main()):\n    pass\n"
    )
    assert unguarded_calls(source) == [3, 4, 10, 16, 18, 21, 22]


def test_the_main_guard_scan_covers_a_main_module():
    assert _glob_src(MAIN_MODULE_GLOB), "the scan should see the package __main__ modules"


# Vosk is rl-hardware's voice extra: only the recogniser's adapter imports it, inside its functions, so
# importing rl_hardware.voice, or its CLI, needs no vosk.
VOSK_ADAPTER = HARDWARE_SRC / "voice" / "vosk_recognizer.py"


def test_only_the_vosk_adapter_imports_vosk_and_only_inside_functions():
    offenders = [
        f"{path.relative_to(REPO_ROOT)}:{line} imports {module}"
        for path in SOURCE_FILES
        for line, module, top_level in imports_of(path.read_text(encoding="utf-8"), ("vosk",))
        if path != VOSK_ADAPTER or top_level
    ]
    assert not offenders, (
        "Only voice/vosk_recognizer.py may import vosk, inside its functions:\n"
        + ("\n".join(offenders))
    )
    assert imports_of(VOSK_ADAPTER.read_text(encoding="utf-8"), ("vosk",)), "the scan saw it"


def model_calls_without_a_lone_path(source: str) -> tuple[int, list[int]]:
    """How many ``vosk.Model(...)`` calls ``source`` makes, and the lines of those that pass anything
    but one positional argument (a path): ``model_name`` and ``lang`` download a model."""
    calls, offenders = 0, []
    for node in source_nodes(source):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Model"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "vosk"
        ):
            calls += 1
            if len(node.args) != 1 or node.keywords or isinstance(node.args[0], ast.Starred):
                offenders.append(node.lineno)
    return calls, offenders


def test_the_vosk_model_is_only_ever_loaded_from_a_path():
    """Never ``vosk.Model(model_name=...)`` or ``lang=...``: those fetch a model from the network,
    and rl-hardware does no network I/O (the lock's comment on vosk says so)."""
    found = {
        path: model_calls_without_a_lone_path(path.read_text(encoding="utf-8"))
        for path in SOURCE_FILES
    }
    offenders = {str(path): lines for path, (_, lines) in found.items() if lines}
    assert offenders == {}, offenders
    assert found[VOSK_ADAPTER][0] >= 1, "the scan saw the adapter's call"


@pytest.mark.parametrize(
    "call, bad",
    [
        ("vosk.Model(str(path))", False),
        ("vosk.Model(model_name='vosk-model-small-en-us-0.15')", True),
        ("vosk.Model(lang='en-us')", True),
        ("vosk.Model(path, None, 'en-us')", True),
        ("vosk.Model(*paths)", True),
        ("vosk.Model(model_path=path)", True),
    ],
)
def test_the_model_call_scan_flags_what_it_claims(call, bad):
    calls, offenders = model_calls_without_a_lone_path(call)
    assert calls == 1 and bool(offenders) == bad

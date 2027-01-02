"""Importing the trainer and the challenges must not load the plotting stack."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.export_cases import make_checkpoint
from tests.helpers import FIRST_PARTY_DISCOVERY, minimal_config, package_of, resolved_imports

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_the_training_package_loads_no_challenge():
    """The challenges import the training package, so training importing them back would be a cycle (the
    robustness benchmark lives in rl_core.robustness, outside training). A fresh process."""
    code = (
        "import sys; import rl_core.training; "
        "print(sorted(m for m in sys.modules "
        "if m.startswith(('rl_core.challenges', 'rl_core.robustness'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"rl_core.training loaded {result.stdout.strip()}"


def test_trainer_and_challenges_do_not_import_matplotlib():
    """Training and benchmarking without plots need no matplotlib; a fresh process shows it.

    A fresh process, because this pytest session has already imported matplotlib.
    """
    code = (
        "import sys; "
        "import rl_core.training, rl_core.utils, rl_core.utils.video; "
        + FIRST_PARTY_DISCOVERY
        + "from rl_core.challenges import CHALLENGES, discover_challenges, import_failures_text; "
        "discover_challenges(); "
        "assert CHALLENGES and not import_failures_text(), import_failures_text(); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'matplotlib')[:5])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    # A challenge that fails to import is only a warning to discovery, so a failure there would
    # let this test pass without loading that package: the subprocess asserts none failed.
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        "Importing rl_core.training, rl_core.utils and the challenges (with discovery) should not "
        f"load matplotlib; loaded {result.stdout.strip()}, so something on that path imports "
        "matplotlib at module level."
    )


@pytest.mark.parametrize(
    "statement",
    [
        "import rl_core.utils.visualization",
        "from rl_core.utils import plot_benchmark_comparison, plot_training_metrics",
    ],
)
def test_the_plot_functions_load_matplotlib_only_when_called(statement):
    """matplotlib is rl-core's plot extra: importing the plot functions must work without it, and
    pyplot costs about 0.8 s of start-up on the Jetson. A fresh process."""
    code = (
        f"import sys; {statement}; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'matplotlib')[:5])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        f"{statement} loaded {result.stdout.strip()}: import matplotlib inside _pyplot() only."
    )


@pytest.mark.parametrize("module", ["train", "record", "export", "benchmark"])
def test_entry_points_do_not_import_matplotlib(module):
    """train.py, record.py, export.py and benchmark.py load matplotlib only when they plot: pyplot costs
    about 0.8 s of start-up on the Jetson. A fresh process, as users get the modules."""
    code = (
        "import sys; "
        f"import {module}; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'matplotlib')[:5])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        f"Importing {module} loaded {result.stdout.strip()}: import matplotlib only in "
        "rl_core.utils.visualization's _pyplot(), never at module level."
    )


def test_discovering_the_challenges_does_not_import_box2d():
    """LunarLander's challenges register without Box2D, which CI does not install: only building
    the environment needs it. A fresh process, because this session may have built one."""
    code = (
        "import sys; "
        + FIRST_PARTY_DISCOVERY
        + "from rl_core.challenges import CHALLENGES, discover_challenges, import_failures_text; "
        "discover_challenges(); "
        "assert 'lunarlander' in CHALLENGES, sorted(CHALLENGES); "
        "assert not import_failures_text(), import_failures_text(); "
        "print(sorted(m for m in sys.modules "
        "if m.split('.')[0] == 'Box2D' or m.startswith('gymnasium.envs.box2d')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        f"Discovering the challenges loaded {result.stdout.strip()}: something imports Box2D at "
        "module level, so the challenges would not register where it is not installed."
    )


ONNX_PACKAGES = ("onnx", "onnxruntime")


@pytest.mark.parametrize("module", ["train", "record", "export", "benchmark", "rl_core.export"])
def test_entry_points_do_not_import_onnx(module):
    """onnx and onnxruntime are an optional extra, loaded only when an ONNX export asks for them."""
    code = (
        "import sys; "
        f"import {module}; "
        f"print(sorted(m for m in sys.modules if m.split('.')[0] in {ONNX_PACKAGES!r})[:5])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        f"Importing {module} loaded {result.stdout.strip()}: import onnx and onnxruntime inside the "
        "functions of rl_core/export/onnx_model.py, not at module level."
    )


def test_a_c_export_does_not_import_onnx(tmp_path):
    """export.py --format c runs to the end without loading the ONNX packages: a fresh process."""
    checkpoint = make_checkpoint(tmp_path)
    argv = ["export.py", "--config", minimal_config(tmp_path), "--agent-type", "ppo"]
    argv += ["--format", "c", "--checkpoint", checkpoint, "--output", str(tmp_path / "p.h")]
    argv += ["--verify-episodes", "0"]
    code = (
        f"import sys; sys.argv = {argv!r}; "
        "import export; export.main(); "
        f"print(sorted(m for m in sys.modules if m.split('.')[0] in {ONNX_PACKAGES!r})[:5])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "[]", (
        f"export.py --format c loaded {result.stdout.strip()}"
    )


# The robot side: rl_navigation and rl_hardware, with no Gymnasium and no training framework.
ROBOT_SIDE_MODULES = (
    "rl_navigation",
    "rl_navigation.sim",
    "rl_navigation.sim.geometry",
    "rl_navigation.sim.kinematics",
    "rl_navigation.sim.sensors",
    "rl_navigation.sim.layouts",
    "rl_navigation.sim.world",
    "rl_navigation.sim.render",
    "rl_navigation.sim.odometry",
    "rl_navigation.sim.ultrasound",
    "rl_navigation.sim.echoes",
    "rl_hardware",
    "rl_hardware.gpio",
    "rl_hardware.fake_gpio",
    "rl_hardware.hcsr04_device",
    "rl_hardware.hcsr04",
    "rl_hardware.range_finder",
    "rl_hardware.fake_range_finder",
    "rl_hardware.calibration",
    "rl_hardware.pin_map",
    "rl_hardware.orin_nano_pins",
    "rl_hardware.led",
    "rl_hardware.motors",
    "rl_hardware.fake_motors",
    "rl_hardware.drive",
    "rl_hardware.motor_guardian",
    "rl_hardware.linux_gpio",
    "rl_hardware.gpio_cli",
    "rl_hardware.spi",
    "rl_hardware.fake_spi",
    "rl_hardware.linux_spi",
    "rl_hardware.motorplate",
    "rl_hardware.motorplate_device",
    "rl_hardware.motorplate_cli",
    "rl_hardware.orin_nano_motorplate",
    "rl_hardware.cli_args",
    "rl_hardware.line_fit",
    "rl_hardware.drive_config",
    "rl_hardware.drive_calibration",
    "rl_hardware.wheel_model",
    "rl_hardware.motorplate_sim",
    "rl_hardware.virtual",
    "rl_hardware.virtual.world",
    "rl_hardware.virtual.robot",
    "rl_hardware.virtual.cli",
    "rl_hardware.virtual.launch",
    "rl_hardware.virtual.key_script",
    "rl_hardware.virtual.keys",
    "rl_hardware.virtual.recording",
    "rl_hardware.virtual.sensors",
    "rl_hardware.virtual.explore",
    "rl_hardware.virtual.hardware",
    "rl_hardware.virtual.drivers",
    "rl_hardware.values",
    "rl_hardware.audio",
    "rl_hardware.audio.microphone",
    "rl_hardware.audio.pcm",
    "rl_hardware.audio.virtual_microphone",
    "rl_hardware.audio.wav",
    "rl_hardware.audio.resample",
    "rl_hardware.audio.arecord_microphone",
    "rl_hardware.audio.speaker",
    "rl_hardware.audio.fake_speaker",
    "rl_hardware.audio.alsa",
    "rl_hardware.audio.aplay_speaker",
    "rl_hardware.audio.clips",
    "rl_hardware.voice",
    "rl_hardware.voice.speech",
    "rl_hardware.voice.fake_speech",
    "rl_hardware.voice.intents",
    "rl_hardware.voice.settings",
    "rl_hardware.voice.events",
    "rl_hardware.voice.listener",
    "rl_hardware.voice.source",
    "rl_hardware.voice.vosk_recognizer",
    "rl_hardware.voice.lines",
    "rl_hardware.voice.cli",
    "rl_hardware.virtual.voice",
    "rl_hardware.runtime",
    "rl_hardware.runtime.contract",
    "rl_hardware.runtime.hardware",
    "rl_hardware.runtime.sound",
    "rl_hardware.runtime.lights",
    "rl_hardware.runtime.runner",
    "rl_hardware.runtime.arbiter",
    "rl_hardware.runtime.events",
    "rl_hardware.runtime.executive",
    "rl_hardware.runtime.explore",
    "rl_hardware.runtime.localize",
    "rl_hardware.runtime.navigation",
    "rl_hardware.runtime.steering",
    "rl_hardware.runtime.follow",
    "rl_hardware.perception",
    "rl_hardware.perception.detection",
    "rl_hardware.virtual.person",
    "rl_navigation.video",
    "rl_navigation.stats",
    "rl_navigation.estimation",
    "rl_navigation.estimation.maps",
    "rl_navigation.estimation.kalman",
    "rl_navigation.estimation.ekf",
    "rl_navigation.estimation.evaluation",
    "rl_navigation.estimation.mcl",
    "rl_navigation.estimation.comparison",
    "rl_navigation.estimation.comparison.instrumentation",
    "rl_navigation.estimation.comparison.records",
    "rl_navigation.estimation.comparison.metrics",
    "rl_navigation.estimation.comparison.runner",
    "rl_navigation.estimation.comparison.report",
    "rl_navigation.estimation.comparison.cli",
    "rl_navigation.estimation.averages",
    "rl_navigation.estimation.recording",
    "rl_navigation.estimation.runs",
    "rl_navigation.localization_video",
    "rl_navigation.mapping",
    "rl_navigation.mapping.beams",
    "rl_navigation.mapping.grid",
    "rl_navigation.mapping.evaluation",
    "rl_navigation.slam",
    "rl_navigation.slam.features",
    "rl_navigation.slam.feature_evaluation",
    "rl_navigation.slam.ekf_slam",
    "rl_navigation.slam.evaluation",
    "rl_navigation.slam.scan_matching",
    "rl_navigation.slam.scan_evaluation",
    "rl_navigation.slam.frozen_map_evaluation",
    "rl_navigation.slam.frames",
    "rl_navigation.mapping.fields",
    "rl_navigation.mapping.likelihood_field",
    "rl_navigation.mapping.saved_map",
    "rl_navigation.planning",
    "rl_navigation.planning.grid",
    "rl_navigation.planning.astar",
    "rl_navigation.planning.smoothing",
    "rl_navigation.planning.follower",
    "rl_navigation.planning.navigator",
    "rl_navigation.planning.frontiers",
    "rl_navigation.planning.explorer",
    "rl_navigation.autonomy",
    "rl_navigation.autonomy.driving",
    "rl_navigation.autonomy.lost",
    "rl_navigation.autonomy.map_navigator",
    "rl_navigation.autonomy.slam_navigator",
    "rl_navigation.autonomy.slam_explorer",
)
TRAINING_SIDE = ("gymnasium", "rl_core")
# Dropped from sys.modules after each import, so the next module's import starts without them, as in
# a fresh interpreter. Third-party extensions (NumPy, MuJoCo) stay loaded: they cannot be reloaded.
FRESH_EACH_TIME = ("rl_navigation", "rl_hardware", "rl_core", "gymnasium")

# Run by a fresh interpreter: imports the modules of the request (stdin) one after another, after
# putting its paths first on sys.path, dropping its fresh packages after each, and writes, for each,
# what the import newly loaded and the traceback if it failed to the file named by its argument.
IMPORT_RECORDER = """
import importlib, json, sys, traceback
request = json.load(sys.stdin)
sys.path[:0] = request['path']
fresh = set(request['fresh'])
records = {}
for module in request['modules']:
    before = set(sys.modules)
    try:
        importlib.import_module(module)
        error = None
    except BaseException:
        error = traceback.format_exc()
    records[module] = {'loaded': sorted(set(sys.modules) - before), 'error': error}
    for name in [name for name in sys.modules if name.split('.')[0] in fresh]:
        del sys.modules[name]
with open(sys.argv[1], 'w', encoding='utf-8') as out:
    json.dump(records, out)
"""


def import_records(modules, out_dir, path=(), fresh=FRESH_EACH_TIME):
    """Import ``modules`` in turn in one fresh interpreter, with ``path`` first on its sys.path and
    the packages named in ``fresh`` dropped from sys.modules after each import; for each module,
    the modules its import newly loaded (``loaded``) and its traceback if it failed, including by
    exiting (``error``, else None)."""
    out = out_dir / "records.json"
    request = {"modules": list(modules), "path": [str(entry) for entry in path], "fresh": fresh}
    result = subprocess.run(
        [sys.executable, "-c", IMPORT_RECORDER, str(out)],
        cwd=REPO_ROOT,
        input=json.dumps(request),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(out.read_text(encoding="utf-8"))


def training_side_loads(record):
    """The Gymnasium and rl_core modules in a record's ``loaded``."""
    return [name for name in record["loaded"] if name.split(".")[0] in TRAINING_SIDE]


@pytest.fixture(scope="module")
def robot_side_imports(tmp_path_factory):
    """``import_records`` of ROBOT_SIDE_MODULES: one interpreter for all of them, not one each."""
    return import_records(ROBOT_SIDE_MODULES, tmp_path_factory.mktemp("imports"))


@pytest.mark.parametrize("module", ROBOT_SIDE_MODULES)
def test_navigation_sim_imports_neither_gymnasium_nor_rl_core(module, robot_side_imports):
    """The simulator is a plain NumPy library that a robot imports: Gymnasium and the training
    framework stay out of it. One interpreter, not this session (it has imported both), imports the
    modules in turn, each with none of this repository's packages or Gymnasium loaded before it,
    as a fresh process would."""
    record = robot_side_imports[module]
    assert record["error"] is None, f"Importing {module} failed:\n{record['error']}"
    loaded = training_side_loads(record)
    assert loaded == [], (
        f"Importing {module} loaded {loaded[:5]}: rl_navigation.sim may import only "
        "NumPy and the standard library, and rl_navigation/__init__.py nothing."
    )


def test_the_shared_import_run_reports_each_module_that_loads_the_training_side(tmp_path):
    """Each offender is caught in the shared run, a second behind a first included: the module that
    loads Gymnasium or rl_core has them in its own record, the modules around it do not, and a
    module that fails to import, or exits, is reported without stopping the run."""
    for name, source in {
        "loads_gymnasium": "import gymnasium\n",
        "also_loads_gymnasium": "import gymnasium\n",
        "fails_to_import": "raise ImportError('on purpose')\n",
        "exits": "raise SystemExit(3)\n",
        "loads_rl_core": "import rl_core\n",
    }.items():
        (tmp_path / f"{name}.py").write_text(source, encoding="utf-8")
    order = ["rl_navigation.sim", "fails_to_import", "exits", "loads_gymnasium"]
    order += ["also_loads_gymnasium", "rl_navigation.planning", "loads_rl_core"]
    records = import_records(order, tmp_path, path=[tmp_path])
    planning = records["rl_navigation.planning"]

    assert training_side_loads(records["rl_navigation.sim"]) == [], "the simulator loads neither"
    assert "on purpose" in records["fails_to_import"]["error"], "a failed import is reported"
    assert "SystemExit" in records["exits"]["error"], "an import that exits is reported"
    assert records["loads_gymnasium"]["error"] is None, "the run goes on after a failed import"
    assert "gymnasium" in training_side_loads(records["loads_gymnasium"]), "Gymnasium is caught"
    assert "gymnasium" in training_side_loads(records["also_loads_gymnasium"]), (
        "a second module that loads Gymnasium should be caught too, not hidden behind the first"
    )
    assert "rl_navigation.planning" in planning["loaded"], "a later module's own loads are seen"
    assert training_side_loads(planning) == [], "a later module is held to what it loaded itself"
    assert "rl_core" in training_side_loads(records["loads_rl_core"]), "rl_core is caught"


def test_the_shared_import_run_reports_a_cycle_that_fails_only_when_imported_first(tmp_path):
    """``pkg.b`` imports fine, and loads ``pkg.a`` along the way; ``pkg.a`` imported first fails
    on the cycle. Each import starts without the fresh packages, so the later import of ``pkg.a``
    fails as it would in a process of its own."""
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "a.py").write_text("from pkg.b import B\nA = 1\n", encoding="utf-8")
    (package / "b.py").write_text("B = 1\nfrom pkg.a import A\n", encoding="utf-8")
    records = import_records(
        ["pkg.b", "pkg.a"], tmp_path, path=[tmp_path], fresh=(*FRESH_EACH_TIME, "pkg")
    )

    assert records["pkg.b"]["error"] is None, "pkg.b imported first completes the cycle"
    assert "pkg.a" in records["pkg.b"]["loaded"], "and loads pkg.a along the way"
    assert records["pkg.a"]["error"] is not None, "pkg.a imported first should fail on the cycle"
    assert "circular import" in records["pkg.a"]["error"], records["pkg.a"]["error"]


@pytest.mark.parametrize(
    "module",
    [
        "rl_hardware.linux_gpio",
        "rl_hardware.gpio_cli",
        "rl_hardware.orin_nano_pins",
        "rl_hardware.linux_spi",
        "rl_hardware.motorplate_cli",
        "rl_hardware.orin_nano_motorplate",
        "rl_hardware.motor_guardian",
    ],
)
def test_the_gpio_backend_and_its_tools_load_no_gpiod_until_a_chip_is_opened(module):
    """gpiod is the gpio extra: a robot without it imports the backend, the pin table and the listing
    tool, and gets an error naming the extra only when it opens a chip. A fresh process, with gpiod
    made unimportable so that an import of it fails loudly even where it is installed."""
    code = (
        "import sys; sys.modules['gpiod'] = None; "
        f"import {module}; "
        "print(sorted(m for m, mod in sys.modules.items() if mod is not None "
        "and m.split('.')[0] in ('gpiod', 'gymnasium', 'rl_core')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"Importing {module} loaded {result.stdout.strip()}"


@pytest.mark.parametrize(
    "module",
    [
        "rl_hardware.virtual",
        "rl_hardware.virtual.world",
        "rl_hardware.virtual.robot",
        "rl_hardware.virtual.cli",
        "rl_hardware.virtual.launch",
        "rl_hardware.virtual.key_script",
        "rl_hardware.virtual.keys",
        "rl_hardware.virtual.recording",
        "rl_hardware.virtual.sensors",
        "rl_hardware.virtual.explore",
        "rl_hardware.virtual.hardware",
        "rl_hardware.virtual.drivers",
        "rl_hardware.virtual.voice",
        "rl_hardware.virtual.person",
    ],
)
def test_the_virtual_robot_loads_no_mujoco_until_it_is_built(module):
    """MuJoCo is the virtual extra: the virtual package imports without it, and only building a world
    needs it. A fresh process, with mujoco made unimportable so that an import of it fails loudly even
    where it is installed."""
    code = (
        "import sys; sys.modules['mujoco'] = None; "
        f"import {module}; "
        "print(sorted(m for m, mod in sys.modules.items() if mod is not None "
        "and m.split('.')[0] in ('mujoco', 'glfw', 'OpenGL', 'gymnasium', 'rl_core')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"Importing {module} loaded {result.stdout.strip()}"


@pytest.mark.parametrize(
    "module",
    [
        "rl_hardware.voice",
        "rl_hardware.voice.listener",
        "rl_hardware.voice.source",
        "rl_hardware.voice.vosk_recognizer",
        "rl_hardware.voice.lines",
        "rl_hardware.voice.cli",
        "rl_hardware.voice.__main__",
        "rl_hardware.virtual.voice",
    ],
)
def test_the_voice_modules_load_no_vosk_until_a_recogniser_is_opened(module):
    """vosk is the voice extra (and slow to import: it loads libvosk, requests and tqdm): the voice
    package and its tool import without it. A fresh process, with vosk made unimportable so that an
    import of it fails loudly even where it is installed."""
    code = (
        "import sys; sys.modules['vosk'] = None; "
        f"import {module}; "
        "print(sorted(m for m, mod in sys.modules.items() if mod is not None "
        "and m.split('.')[0] in ('vosk', 'requests', 'tqdm', 'gymnasium', 'rl_core')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"Importing {module} loaded {result.stdout.strip()}"


# A dry run of the voice tool with a scripted recogniser and a silent microphone, in a fresh process:
# the real MOTORplate (rl_hardware.motorplate) and the SPI device (rl_hardware.linux_spi) must never
# be loaded, so the dry run cannot reach a motor even by mistake.
VOICE_DRY_RUN = """
import sys
from pathlib import Path
sys.modules['vosk'] = None
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.voice import cli
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.speech import Transcript
from tests.voice_doubles import ClockMicrophone, listen_in_the_wait

config = Path(sys.argv[1])
script = [Transcript("robot forward", 0.9, True, 200_000_000), Transcript("stop", None, False, 600_000_000)]
code = cli.main(
    ["listen", "--drive-config", str(config), "--model", "unused", "--seconds", "1"],
    open_recognizer=lambda model_dir, settings: ScriptedRecognizer(script),
    open_microphone=lambda args, clock: ClockMicrophone(clock),
    start_listening=listen_in_the_wait,
    clock=VirtualClock(),
)
assert code == 0, code
loaded = sorted(m for m in ("rl_hardware.motorplate", "rl_hardware.linux_spi", "rl_hardware.motor_guardian", "vosk") if sys.modules.get(m))
print(loaded)
"""


def test_a_voice_dry_run_loads_neither_the_motorplate_nor_spi(tmp_path):
    config = tmp_path / "robot.toml"
    config.write_text(
        "[drive]\nmax_wheel_speed = 0.4\nmax_accel = 1.0\nwatchdog_ms = 200\nperiod_ms = 20\n"
        "[odometry]\nwheel_base = 0.2\n[motorplate]\nleft_channel = 0\nright_channel = 1\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", VOICE_DRY_RUN, str(config)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert "halt" in result.stdout and "move" in result.stdout, "the dry run ran"
    assert lines[-1] == "[]", f"A voice dry run loaded {lines[-1]}"


def test_navigation_estimation_imports_only_the_simulator():
    """The estimators run on the robot beside the simulator's geometry and nothing else of
    rl_navigation: not the Gymnasium layer, not the challenge's environments. A fresh process."""
    code = (
        "import sys; "
        "import rl_navigation.estimation, rl_navigation.estimation.evaluation, "
        "rl_navigation.estimation.mcl, rl_navigation.estimation.comparison, "
        "rl_navigation.estimation.recording, rl_navigation.estimation.runs; "
        "print(sorted(m for m in sys.modules if m.startswith('rl_navigation.') "
        "and m.split('.')[1] not in ('sim', 'estimation', 'stats')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        f"rl_navigation.estimation loaded {result.stdout.strip()}: it may import NumPy, the "
        "standard library, rl_navigation.sim and rl_navigation.stats only."
    )


def _loaded_navigation_packages(imports: str) -> list[str]:
    """The ``rl_navigation`` subpackages a fresh process has loaded after ``imports``."""
    code = (
        "import sys; "
        f"import {imports}; "
        "print(' '.join(sorted({m.split('.')[1] for m in sys.modules "
        "if m.startswith('rl_navigation.')})))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


def test_the_mapping_core_imports_only_the_simulator():
    """The mapper runs on the robot beside the simulator's geometry: not the estimators, not the
    Gymnasium layer. It is a peer of rl_navigation.estimation, not a layer above it."""
    loaded = _loaded_navigation_packages(
        "rl_navigation.mapping, rl_navigation.mapping.beams, rl_navigation.mapping.grid, "
        "rl_navigation.mapping.fields, rl_navigation.mapping.likelihood_field, "
        "rl_navigation.mapping.saved_map"
    )
    assert loaded == ["mapping", "sim"], f"the mapping core loaded rl_navigation.{loaded}"


def test_the_mapping_evaluation_desk_tool_imports_only_sim_estimation_and_stats():
    loaded = _loaded_navigation_packages("rl_navigation.mapping.evaluation")
    assert set(loaded) <= {"estimation", "mapping", "sim", "stats"}, (
        f"loaded rl_navigation.{loaded}"
    )


def test_the_mapping_package_does_not_import_its_evaluation():
    code = (
        "import sys; import rl_navigation.mapping; "
        "print('rl_navigation.mapping.evaluation' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", "rl_navigation/mapping/__init__.py imported evaluation"


def test_the_slam_core_imports_the_simulator_and_the_estimation_and_mapping_cores():
    """SLAM runs on the robot: a layer above the estimators (whose Kalman update, pose predict and
    chi-square quantile it shares) and the mapper (whose grid the scan matcher builds and
    matches against), with neither the Gymnasium layer nor any desk tool. A fresh process."""
    desk_tools = (
        "rl_navigation.estimation.evaluation",
        "rl_navigation.estimation.comparison",
        "rl_navigation.estimation.recording",
        "rl_navigation.estimation.runs",
        "rl_navigation.mapping.evaluation",
    )
    code = (
        "import sys; "
        "import rl_navigation.slam, rl_navigation.slam.features, rl_navigation.slam.ekf_slam, "
        "rl_navigation.slam.scan_matching; "
        "print(' '.join(sorted({m.split('.')[1] for m in sys.modules "
        "if m.startswith('rl_navigation.')})), "
        f"[m for m in {desk_tools!r} if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "estimation mapping sim slam stats []", (
        f"the slam core loaded {result.stdout.strip()}: it may import NumPy, rl_navigation.sim, "
        "rl_navigation.stats and the estimation and mapping cores only"
    )


@pytest.mark.parametrize(
    "tool",
    [
        "rl_navigation.slam.feature_evaluation",
        "rl_navigation.slam.evaluation",
        "rl_navigation.slam.scan_evaluation",
    ],
)
def test_the_slam_desk_tools_stay_inside_the_navigation_library(tool):
    loaded = _loaded_navigation_packages(tool)
    assert set(loaded) <= {"estimation", "mapping", "sim", "slam", "stats"}, (
        f"loaded rl_navigation.{loaded}"
    )


def test_the_slam_package_does_not_import_its_desk_tools():
    code = (
        "import sys; import rl_navigation.slam; "
        "print(any(m in sys.modules for m in ('rl_navigation.slam.feature_evaluation', "
        "'rl_navigation.slam.evaluation', 'rl_navigation.slam.scan_evaluation', "
        "'rl_navigation.mapping.evaluation')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", "rl_navigation/slam/__init__.py imported a desk tool"


def test_the_slam_package_exports_the_filter():
    import rl_navigation.slam as slam

    assert {"EkfSlam", "SlamSettings", "SlamUpdate"} <= set(slam.__all__)


@pytest.mark.parametrize(
    "module",
    [
        "rl_navigation.estimation",
        "rl_navigation.estimation.evaluation",
        "rl_navigation.mapping",
        "rl_navigation.mapping.evaluation",
        "rl_navigation.gym_env",
        "rl_navigation.environments",
        "rl_navigation.benchmark",
    ],
)
def test_nothing_below_slam_loads_it(module):
    assert "slam" not in _loaded_navigation_packages(module), f"{module} loaded rl_navigation.slam"


@pytest.mark.parametrize(
    "module",
    [
        "rl_navigation.estimation",
        "rl_navigation.estimation.evaluation",
        "rl_navigation.environments",
        "rl_navigation.benchmark",
    ],
)
def test_the_estimators_and_the_challenge_do_not_load_the_mapper(module):
    assert "mapping" not in _loaded_navigation_packages(module), f"{module} loaded the mapper"


@pytest.mark.parametrize("module", ["rl_navigation.environments", "rl_navigation.benchmark"])
def test_the_navigation_challenge_does_not_load_the_estimators(module):
    """The estimators are the robot's library: the challenge (its environments and benchmark)
    trains a policy without them. A fresh process."""
    code = (
        "import sys; "
        f"import {module}; "
        "print(sorted(m for m in sys.modules if m.startswith('rl_navigation.estimation')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"Importing {module} loaded {result.stdout.strip()}."


def test_the_navigation_gymnasium_env_registers_its_ids_without_rl_core():
    """rl_navigation.gym_env is the Gymnasium layer another project can use without the trainer:
    importing it registers both ids and loads no rl_core module. A fresh process."""
    code = (
        "import sys; "
        "import gymnasium as gym; import rl_navigation.gym_env; "
        "env = gym.make('NavigationContinuous-v0'); env.reset(seed=0); env.close(); "
        "assert 'Navigation-v0' in gym.registry, sorted(gym.registry)[-5:]; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'rl_core')[:5])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        f"rl_navigation.gym_env loaded {result.stdout.strip()}: it may import Gymnasium and "
        "rl_navigation.sim only."
    )


def test_importing_rl_navigation_loads_none_of_its_subpackages():
    """rl_navigation/__init__.py imports nothing, so the robot's code pays only for what it uses."""
    code = (
        "import sys; import rl_navigation; "
        "print(sorted(m for m in sys.modules if m.startswith('rl_navigation.')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"import rl_navigation loaded {result.stdout.strip()}."


@pytest.mark.parametrize("tool", ["comparison", "recording", "runs"])
def test_the_estimation_package_does_not_import_its_desk_tools(tool):
    """The comparison report and the recording are tools, not part of the library a robot
    imports. A fresh process."""
    code = (
        "import sys; import rl_navigation.estimation; "
        f"print('rl_navigation.estimation.{tool}' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", (
        f"rl_navigation/estimation/__init__.py imported the {tool} module"
    )


VIDEO_STACK = ("matplotlib", "imageio_ffmpeg")


@pytest.mark.parametrize(
    "module", ["rl_navigation.estimation.recording", "rl_navigation.localization_video"]
)
def test_the_localization_recording_loads_no_plotting_or_video_stack(module):
    """The recording paints with NumPy; the command line loads matplotlib and imageio-ffmpeg only
    when it writes stills or the MP4. A fresh process."""
    code = (
        "import sys; "
        f"import {module}; "
        f"print(sorted(m for m in sys.modules if m.split('.')[0] in {VIDEO_STACK!r})[:5])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"Importing {module} loaded {result.stdout.strip()}."


def test_the_planning_core_imports_only_the_simulator_and_the_mapping_core():
    """The planner runs on the robot: a layer above the mapper (its exact cell traversal), with
    neither the estimators, SLAM, the Gymnasium layer nor the mapping desk tool. A fresh process."""
    loaded = _loaded_navigation_packages(
        "rl_navigation.planning, rl_navigation.planning.grid, rl_navigation.planning.astar, "
        "rl_navigation.planning.smoothing, rl_navigation.planning.follower, "
        "rl_navigation.planning.navigator, rl_navigation.planning.frontiers, "
        "rl_navigation.planning.explorer"
    )
    assert loaded == ["mapping", "planning", "sim"], (
        f"the planning core loaded rl_navigation.{loaded}"
    )
    code = (
        "import sys; import rl_navigation.planning; "
        "print('rl_navigation.mapping.evaluation' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", "the planning core imported the mapping desk tool"


def test_the_autonomy_loop_runs_on_the_robot_cores_only():
    """The robot-side loop plans and drives on SLAM's own estimate: it may load the robot cores
    (the simulator's geometry, estimation, mapping, planning, SLAM and the statistics), never the
    Gymnasium layer, the planning comparison or a desk tool that scores against the truth. A fresh
    process."""
    loaded = _loaded_navigation_packages("rl_navigation.autonomy")
    assert loaded == [
        "autonomy",
        "estimation",
        "mapping",
        "planning",
        "sim",
        "slam",
        "stats",
    ], f"rl_navigation.autonomy loaded rl_navigation.{loaded}"
    code = (
        "import sys; import rl_navigation.autonomy; "
        "print(sorted(m for m in sys.modules if m.startswith('rl_navigation.') and "
        "(m.endswith('evaluation') or m.split('.')[-1] in ('runs', 'recording', 'comparison'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        f"rl_navigation.autonomy loaded the desk tools {result.stdout.strip()}: the loop must not "
        "import what scores against the simulator's truth"
    )


@pytest.mark.parametrize("module", ["driving", "lost", "map_navigator"])
def test_the_localize_loop_and_what_it_shares_import_no_slam_module(module):
    """The localize loop runs MCL on a saved map: neither it nor the drive and the lost rule it
    shares with the SLAM loop import the SLAM front end or the SLAM loop."""
    path = REPO_ROOT / "packages/rl-navigation/src/rl_navigation/autonomy" / f"{module}.py"
    package = ["rl_navigation", "autonomy"]
    imported = [name for _, name in resolved_imports(path.read_text(encoding="utf-8"), package)]
    slam = [
        name
        for name in imported
        if name.startswith(("rl_navigation.slam", "rl_navigation.autonomy.slam"))
    ]
    assert slam == [], f"autonomy.{module} imports {slam}"


def test_the_go_to_step_imports_no_slam_module():
    """Going to a place runs MCL on a saved map: the step names neither the SLAM front end, the
    SLAM loop nor the exploring step (it shares only ``runtime.navigation``'s settings). This is
    by name: importing ``rl_navigation.autonomy`` still loads SLAM, through its ``__init__``."""
    path = REPO_ROOT / "packages/rl-hardware/src/rl_hardware/runtime/localize.py"
    imported = [
        name for _, name in resolved_imports(path.read_text(encoding="utf-8"), package_of(path))
    ]
    slam = [
        name
        for name in imported
        if name.startswith(
            ("rl_navigation.slam", "rl_navigation.autonomy.slam", "rl_hardware.runtime.explore")
        )
    ]
    assert imported and slam == [], f"runtime.localize imports {slam}"


PLANNING_COMPARISON_MODULES = (
    "rl_navigation.planning_comparison",
    "rl_navigation.planning_comparison.controllers",
    "rl_navigation.planning_comparison.episodes",
    "rl_navigation.planning_comparison.metrics",
    "rl_navigation.planning_comparison.records",
    "rl_navigation.planning_comparison.report",
    "rl_navigation.planning_comparison.slam_controller",
)


def test_the_planning_comparison_desk_tool_imports_no_rl_core():
    """The harness plays planners and policies through the Gymnasium layer: it may load the
    planner, the mapper, the simulator, the shared statistics, the Gymnasium environment and
    gymnasium, and for its SLAM rows the robot-side loop (autonomy) with the SLAM front end and
    the estimation core under it, never rl_core
    (compare_planner.py at the root holds every rl_core use). A fresh process."""
    loaded = _loaded_navigation_packages(", ".join(PLANNING_COMPARISON_MODULES))
    assert loaded == [
        "autonomy",
        "estimation",
        "gym_env",
        "mapping",
        "planning",
        "planning_comparison",
        "sim",
        "slam",
        "stats",
    ], f"the planning comparison loaded rl_navigation.{loaded}"
    code = (
        "import sys; "
        f"import {', '.join(PLANNING_COMPARISON_MODULES)}; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'gymnasium', 'rl_core'}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['gymnasium']", (
        f"the planning comparison loaded {result.stdout.strip()}: gymnasium only, never rl_core"
    )


def test_the_planning_package_does_not_import_the_comparison():
    code = (
        "import sys; import rl_navigation.planning; "
        "print(any(m.startswith('rl_navigation.planning_comparison') for m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", "rl_navigation.planning imported its desk harness"


def test_the_exploration_comparison_desk_tool_loads_neither_gymnasium_nor_rl_core():
    """The explorer's harness plays the robot's own loop on the simulator: the robot cores, the
    mapping and SLAM desk tools it scores and draws with, never the Gymnasium layer, rl_core or
    the planning comparison. Nothing on the robot imports it. A fresh process."""
    loaded = _loaded_navigation_packages("rl_navigation.exploration_comparison, compare_explorer")
    assert "gym_env" not in loaded and "planning_comparison" not in loaded, loaded
    code = (
        "import sys; import rl_navigation.exploration_comparison, compare_explorer; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'gymnasium', 'rl_core'}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"the desk tool loaded {result.stdout.strip()}"
    code = (
        "import sys; import rl_navigation.planning, rl_navigation.autonomy; "
        "print(any(m.startswith('rl_navigation.exploration_comparison') for m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.stdout.strip() == "False", "the robot's code imported the desk tool"


def test_the_ros_cores_run_on_the_robot_side_of_rl_navigation_only():
    """rl_ros's ROS-free cores load the robot cores of rl_navigation (what the autonomy loop
    loads), never the Gymnasium layer, a comparison or a desk tool, nor any third-party package but
    NumPy: a robot installs rl-navigation and rl-ros alone. A fresh process."""
    modules = "rl_ros.messages, rl_ros.convert, rl_ros.navigator_core, rl_ros.sim_robot"
    loaded = _loaded_navigation_packages(modules)
    assert loaded == [
        "autonomy",
        "estimation",
        "mapping",
        "planning",
        "sim",
        "slam",
        "stats",
    ], f"rl_ros loaded rl_navigation.{loaded}"
    # cython_runtime is NumPy's (its compiled modules register it); a leading underscore marks the
    # interpreter's and the standard library's private modules.
    code = (
        f"import sys; before = set(sys.modules); import {modules}; "
        "print(sorted({m.split('.')[0] for m in set(sys.modules) - before} "
        "- set(sys.stdlib_module_names) - {'numpy', 'cython_runtime', 'rl_navigation', 'rl_ros'} "
        "- {m for m in sys.modules if m.startswith('_')}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"rl_ros loaded {result.stdout.strip()}"


def test_importing_rl_ros_loads_none_of_its_modules():
    code = "import sys, rl_ros; print(sorted(m for m in sys.modules if m.startswith('rl_ros.')))"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_the_virtual_robot_loads_slam_and_the_planner_only_to_explore():
    """Only ``--explore`` and ``--map`` need them, so their modules are imported only then: driving
    by the keys loads none (a fresh process, as this session has imported them)."""
    code = (
        "import sys; import rl_hardware.virtual, rl_hardware.virtual.cli; "
        "print(sorted(m for m in sys.modules if m.startswith(('rl_navigation.autonomy', "
        "'rl_navigation.slam', 'rl_navigation.planning', 'rl_navigation.mapping.saved_map', "
        "'rl_hardware.virtual.explore', 'rl_hardware.virtual.localize', "
        "'rl_hardware.runtime.explore', 'rl_hardware.runtime.localize')))[:5])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        f"Importing the virtual robot's CLI loaded {result.stdout.strip()}: only --explore and "
        "--map may."
    )


def test_the_virtual_robot_loads_voice_only_for_a_voice_script():
    """Only ``--voice`` needs voice and a microphone, so the command line imports them only then:
    importing it and reading all its arguments loads of them only what the robot's fake speaker
    needs, up to a drive config it refuses after the voice script's check (a fresh process; a run
    without ``--voice`` is checked in tests/test_virtual_voice_cli.py)."""
    argv = "['--headless', '--seconds', '1', '--drive-config', 'no such.toml']"
    code = (
        "import contextlib, sys; from rl_hardware.virtual import cli\n"
        f"with contextlib.suppress(SystemExit): cli.main({argv})\n"
        "print(sorted(m for m in sys.modules if m.startswith(('rl_hardware.voice', "
        "'rl_hardware.audio', 'rl_hardware.virtual.voice'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    speaker_modules = [  # what the robot's fake speaker needs; no voice, no microphone backend
        "rl_hardware.audio",
        "rl_hardware.audio.fake_speaker",
        "rl_hardware.audio.microphone",
        "rl_hardware.audio.speaker",
    ]
    assert result.stdout.strip() == str(speaker_modules), (
        f"The virtual robot's CLI loaded {result.stdout.strip()}"
    )


def test_the_runtime_core_loads_no_slam_planner_or_virtual_robot():
    """A robot's loop imports the runtime with its own drivers: SLAM and the planner come only with
    the step that explores, and the virtual robot (MuJoCo's world) never (a fresh process)."""
    code = (
        "import sys; import rl_hardware.runtime, rl_hardware.runtime.contract, "
        "rl_hardware.runtime.hardware, rl_hardware.runtime.lights, rl_hardware.runtime.runner, "
        "rl_hardware.runtime.arbiter, rl_hardware.runtime.events, rl_hardware.runtime.executive, "
        "rl_hardware.runtime.steering, rl_hardware.runtime.follow; "
        "print(sorted(m for m in sys.modules if m.startswith(('rl_navigation.autonomy', "
        "'rl_navigation.slam', 'rl_navigation.planning', 'rl_navigation.mapping', "
        "'rl_hardware.virtual', 'rl_hardware.runtime.explore', 'rl_hardware.runtime.localize')))"
        "[:5])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", (
        f"Importing the runtime loaded {result.stdout.strip()}: only its explore and go-to steps "
        "may."
    )

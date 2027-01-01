"""Shared helpers for tests: running the train.py / record.py scripts, gradient checks, and a
reference Adam optimiser."""

import ast
import contextlib
import functools
import importlib
import importlib.util
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

# The scan matcher as recorded and tuned in 2026-11 (3a): a 5 cm map, one map cell per matching
# cell, and the point noise, inlier band and gate it was judged with. Tests that pin a recording or
# a seeded lockout name these values, so a change of the defaults does not silently change what
# they pin.
SCAN_MATCH_3A = {
    "resolution": 0.05,
    "match_subdivision": 1,
    "point_std": 0.033,
    "max_distance": 0.15,
    "gate_quantile": 0.999,
}


def slam_grid_at(monkeypatch, resolution: float, match_subdivision: int) -> None:
    """Make ``ScanMatchSettings()`` default to a SLAM grid of ``resolution`` matched at
    ``match_subdivision``, for every caller, for one test: what a change of the defaults would do
    to the code that reads them. Values passed explicitly by keyword (``dataclasses.replace``
    passes every field so) still win; a caller passing ``resolution`` or ``match_subdivision``
    positionally would get a duplicate-argument TypeError."""
    from rl_navigation.slam.scan_matching import ScanMatchSettings

    init = ScanMatchSettings.__init__

    def finer(self, *args, **kwargs):
        kwargs.setdefault("resolution", resolution)
        kwargs.setdefault("match_subdivision", match_subdivision)
        init(self, *args, **kwargs)

    monkeypatch.setattr(ScanMatchSettings, "__init__", finer)


def spy_grid_reads(monkeypatch) -> list[float]:
    """Record the grid resolution of every direct ``OccupancyMap.grid_window_state()`` read (a
    scorer's or a display's), leaving out those the planner's ``window_state`` makes, for one
    test; returns the list it appends to."""
    from rl_navigation.planning import OccupancyMap

    reads: list[float] = []
    planner: list[bool] = []
    window_state, grid_window_state = OccupancyMap.window_state, OccupancyMap.grid_window_state

    def planners_read(self):
        planner.append(True)
        try:
            return window_state(self)
        finally:
            planner.pop()

    def direct_read(self):
        if not planner:
            reads.append(self.occupancy.resolution)
        return grid_window_state(self)

    monkeypatch.setattr(OccupancyMap, "window_state", planners_read)
    monkeypatch.setattr(OccupancyMap, "grid_window_state", direct_read)
    return reads


def run_main(args, monkeypatch, module="train"):
    """Import a script module fresh and run its main() with the given sys.argv."""
    monkeypatch.setattr(sys, "argv", [f"{module}.py"] + args)
    # Force re-import so module-level imports pick up anything the test patched.
    sys.modules.pop(module, None)
    importlib.import_module(module).main()


def files_under(root: str | os.PathLike[str]) -> list[str]:
    """Every file below ``root``, as paths relative to it with ``/`` on every platform, sorted."""
    base = Path(root)
    return sorted(path.relative_to(base).as_posix() for path in base.rglob("*") if path.is_file())


def load_script(name):
    """Import ``scripts/<name>.py`` by path; ``scripts/`` is not a package."""
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def documented_drive_settings():
    """The text of the drive settings example in docs/usage.md, the robot's file as documented."""
    text = (Path(__file__).resolve().parents[1] / "docs/usage.md").read_text(encoding="utf-8")
    blocks = [
        block
        for block in re.findall(r"```toml\n(.*?)```", text, flags=re.DOTALL)
        if "[motorplate]" in block
    ]
    assert len(blocks) == 1, "docs/usage.md shows one drive settings example"
    return blocks[0]


def minimal_config(tmp_path, environment=None, training=None, agent=None):
    """
    Write a minimal YAML config to tmp_path and return its path.

    ``environment``, ``training`` and ``agent`` update those sections' keys; ``agent`` updates
    the agent section shallowly, so a ``config`` given there replaces the whole agent config.
    """
    import yaml

    config = {
        "environment": {
            "name": "CartPole-v1",
            "render_mode": None,
            "max_episode_steps": 20,
            "seed": 42,
        },
        "agent": {
            "type": "random",
            "config": {"learning_rate": 0.0003, "gamma": 0.99},
        },
        "training": {
            "num_episodes": 4,
            "max_steps_per_episode": 20,
            "eval_frequency": 2,
            "save_frequency": 10,
            "checkpoint_dir": str(tmp_path / "checkpoints"),
            "log_dir": str(tmp_path / "logs"),
        },
        "logging": {"level": "INFO", "log_metrics": True},
    }
    config["environment"].update(environment or {})
    config["training"].update(training or {})
    config["agent"].update(agent or {})
    config_path = str(tmp_path / "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)
    return config_path


Ends = bool | np.ndarray | None


def _ends(value: Ends, dones: np.ndarray, n: int) -> np.ndarray | None:
    """``terminated`` as given: ``True`` copies ``dones``, ``False`` is all clear."""
    if isinstance(value, bool):
        return dones.copy() if value else np.zeros(n, dtype=bool)
    return value


def _transition_batch(
    rng: np.random.Generator,
    n: int,
    obs_dim: int,
    draw_actions: Callable[[], np.ndarray],
    reward_range: tuple[float, float] | None,
    rewards: np.ndarray | None,
    dones: np.ndarray | None,
    terminated: Ends,
) -> dict[str, np.ndarray]:
    # Drawn in this order: observations, actions, rewards, next observations.
    observations = rng.standard_normal((n, obs_dim))
    actions = draw_actions()
    if rewards is None:
        rewards = (
            rng.standard_normal(n) if reward_range is None else rng.uniform(*reward_range, size=n)
        )
    batch = {
        "observations": observations,
        "actions": actions,
        "rewards": rewards,
        "next_observations": rng.standard_normal((n, obs_dim)),
        "dones": np.array([False] * (n - 1) + [True]) if dones is None else dones,
    }
    ends = _ends(terminated, batch["dones"], n)
    if ends is not None:
        batch["terminated"] = ends
    return batch


def continuous_batch(
    n: int,
    obs_dim: int,
    action_dim: int,
    *,
    seed: int = 0,
    low: float | np.ndarray = -1.0,
    high: float | np.ndarray = 1.0,
    reward_range: tuple[float, float] | None = None,
    rewards: np.ndarray | None = None,
    dones: np.ndarray | None = None,
    terminated: Ends = None,
) -> dict[str, np.ndarray]:
    """A trainer batch of ``n`` random transitions with float32 actions in ``[low, high]``.

    Rewards are standard normal, uniform over ``reward_range``, or ``rewards`` as given (no draw).
    ``dones`` defaults to the last step only; ``terminated`` is left out when ``None``, copies
    ``dones`` when ``True`` and is all clear when ``False``.
    """
    rng = np.random.default_rng(seed)
    return _transition_batch(
        rng,
        n,
        obs_dim,
        lambda: rng.uniform(low, high, size=(n, action_dim)).astype(np.float32),
        reward_range,
        rewards,
        dones,
        terminated,
    )


def discrete_batch(
    n: int,
    obs_dim: int,
    n_actions: int,
    *,
    seed: int = 0,
    reward_range: tuple[float, float] | None = None,
    rewards: np.ndarray | None = None,
    dones: np.ndarray | None = None,
    terminated: Ends = None,
) -> dict[str, np.ndarray]:
    """``continuous_batch`` with integer actions in ``[0, n_actions)``."""
    rng = np.random.default_rng(seed)
    return _transition_batch(
        rng,
        n,
        obs_dim,
        lambda: rng.integers(0, n_actions, size=n),
        reward_range,
        rewards,
        dones,
        terminated,
    )


def numerical_grad(
    loss_fn: Callable[[], float], param: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    """
    Central-difference gradient of a scalar loss with respect to one parameter array.

    Args:
        loss_fn: Recomputes the loss from the current contents of ``param`` (and anything else
            it closes over). It must be deterministic: fixed batch, no sampling.
        param: The float64 array to differentiate with respect to. It is perturbed in place,
            one element at a time, and restored before returning.
        eps: Perturbation size.

    Returns:
        Array shaped like ``param`` holding d(loss)/d(param).

    Raises:
        ValueError: If ``param`` is not float64; float32 is too coarse for a 1e-5 perturbation.
    """
    if param.dtype != np.float64:
        raise ValueError(f"numerical_grad needs a float64 parameter, got {param.dtype}.")
    grad = np.zeros_like(param)
    for idx in np.ndindex(param.shape):
        original = param[idx]
        param[idx] = original + eps
        loss_plus = loss_fn()
        param[idx] = original - eps
        loss_minus = loss_fn()
        param[idx] = original
        grad[idx] = (loss_plus - loss_minus) / (2 * eps)
    return grad


def assert_gradients_match(
    loss_fn: Callable[[], float],
    params: Mapping[str, np.ndarray],
    analytic_grads: Mapping[str, np.ndarray],
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> None:
    """
    Assert that hand-derived gradients agree with finite differences for every parameter.

    Args:
        loss_fn: Recomputes the scalar loss from the current parameter values.
        params: Name -> the live float64 parameter array the loss reads.
        analytic_grads: Name -> the gradient the code under test computed for that parameter.
        rtol: Relative tolerance.
        atol: Absolute tolerance.

    Raises:
        AssertionError: Naming the first parameter whose gradient is missing or disagrees.
    """
    for name, param in params.items():
        assert name in analytic_grads, f"Parameter {name!r} has no analytic gradient to check."
        np.testing.assert_allclose(
            analytic_grads[name],
            numerical_grad(loss_fn, param),
            rtol=rtol,
            atol=atol,
            err_msg=f"Analytic gradient for parameter {name!r} disagrees with finite differences.",
        )


class ReferenceAdam:
    """Adam with optional global gradient-norm clipping, written out independently of the agents.

    ``step`` returns the amount to subtract from each parameter; the caller applies it.
    """

    def __init__(self, learning_rate: float, max_grad_norm: float | None = None):
        self.learning_rate, self.max_grad_norm = learning_rate, max_grad_norm
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        self.t = 0

    def step(self, grads: Mapping[str, np.ndarray | float]) -> dict[str, np.ndarray]:
        self.t += 1
        clip = 1.0
        if self.max_grad_norm is not None:
            norm = math.sqrt(sum(float(np.sum(np.square(g))) for g in grads.values()))
            clip = min(1.0, self.max_grad_norm / (norm + 1e-6))
        steps = {}
        for name, raw in grads.items():
            gradient = np.asarray(raw, dtype=np.float64) * clip
            self.m[name] = 0.9 * self.m.get(name, 0.0) + 0.1 * gradient
            self.v[name] = 0.999 * self.v.get(name, 0.0) + 0.001 * gradient**2
            m_hat = self.m[name] / (1.0 - 0.9**self.t)
            v_hat = self.v[name] / (1.0 - 0.999**self.t)
            steps[name] = self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)
        return steps


def assert_same_checkpoint(expected, actual, tmp_path) -> None:
    """Assert two agents hold the same state by saving both and comparing every stored array.

    Goes through ``save`` only, so it holds for any agent and survives renamed attributes.
    """
    expected_path, actual_path = tmp_path / "expected.npz", tmp_path / "actual.npz"
    expected.save(str(expected_path))
    actual.save(str(actual_path))
    with np.load(expected_path) as want, np.load(actual_path) as got:
        assert sorted(got.files) == sorted(want.files), "The checkpoints hold different keys."
        for key in want.files:
            np.testing.assert_array_equal(got[key], want[key], err_msg=f"{key} differs.")


def write_package(root, name, benchmark, init=True):
    """Create package ``name`` under ``root``, with ``benchmark.py`` holding ``benchmark`` if given."""
    package = root / name
    package.mkdir()
    if init:
        (package / "__init__.py").write_text("", encoding="utf-8")
    if benchmark is not None:
        (package / "benchmark.py").write_text(benchmark, encoding="utf-8")


# Prefix of every fake challenge package a test writes; conftest.py drops them after each test.
FAKE_PACKAGE_PREFIX = "rl_fake"


def unique_name(prefix=FAKE_PACKAGE_PREFIX):
    """A package or key name no other test uses, so imports never collide."""
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def write_dist(root, dist, entry_points):
    """Write the installed metadata of distribution ``dist`` under ``root``: a ``.dist-info``
    directory declaring ``entry_points`` (name to module) in the challenge entry-point group."""
    from rl_core.challenges import registry

    info = root / f"{dist.replace('-', '_')}-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {dist}\nVersion: 0.1.0\n", encoding="utf-8"
    )
    lines = "".join(f"{name} = {module}\n" for name, module in entry_points.items())
    (info / "entry_points.txt").write_text(
        f"[{registry.ENTRY_POINT_GROUP}]\n{lines}", encoding="utf-8"
    )


def entry_points_under(*roots):
    """The challenge entry points of the distributions written under ``roots``, in that order."""
    from importlib.metadata import distributions

    from rl_core.challenges import registry

    return [
        ep
        for root in roots
        for dist in distributions(path=[str(root)])
        for ep in dist.entry_points.select(group=registry.ENTRY_POINT_GROUP)
    ]


def first_party_entry_points(source):
    """``source``'s challenge entry points restricted to this repository's distributions, so a
    plugin installed in the same environment (the maintainer's game) never enters the tests."""
    from rl_core.challenges import registry

    def first_party():
        return [ep for ep in source() if registry.dist_name(ep) in registry.FIRST_PARTY_DISTS]

    return first_party


# Prefix for the code of a child Python process that runs discovery: the same first-party restriction
# conftest.py applies to this process, without importing this module (which a footprint test must not).
FIRST_PARTY_DISCOVERY = (
    "from rl_core.challenges import registry as _registry; "
    "_all_entry_points = _registry.challenge_entry_points; "
    "_registry.challenge_entry_points = lambda: [ep for ep in _all_entry_points() "
    "if _registry.dist_name(ep) in _registry.FIRST_PARTY_DISTS]; "
)


def foreign_checkout_message(rootpath, module_file):
    """Why tests under ``rootpath`` must not run when rl_core comes from ``module_file``, or None.

    A git worktree whose tools run from the main checkout's environment imports the main
    checkout's code: its tests would pass or fail on code they were not written against. An
    installed (not editable) copy is refused as well: CI's Packages job tests the built
    rl-navigation wheel with ``--noconftest``, without this guard and without rl_core."""
    root, module = Path(rootpath).resolve(), Path(module_file).resolve()
    if root in module.parents:
        return None
    return (
        f"tests under {root} are importing another checkout's code (rl_core from {module}): "
        "use this worktree's own environment, made by scripts/worktree_venv.sh"
    )


# A committed config that sets ``backend: torch`` builds only where PyTorch is installed (.venv-gpu),
# never in .venv or CI.
needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="the config sets backend: torch"
)

# A Box2D environment (LunarLander, BipedalWalker) builds only where box2d-py is installed
# (./setup.sh), never in CI.
needs_box2d = pytest.mark.skipif(
    importlib.util.find_spec("Box2D") is None, reason="Box2D is not installed (./setup.sh)"
)

# The C export's compiled tests need a C compiler: $CC, cc, gcc or clang (CI's Linux runner has gcc;
# test_export.test_ci_has_a_c_compiler holds it to that). MSVC's cl is not supported.
needs_cc = pytest.mark.skipif(
    sys.platform == "win32"
    or not (os.environ.get("CC") or any(shutil.which(cc) for cc in ("cc", "gcc", "clang"))),
    reason="no C compiler (set CC, or install gcc or clang)",
)

# The ONNX export needs the onnx extra (pip install -e "./packages/rl-core[onnx]"): onnx builds the model, onnxruntime
# checks it. CI installs it. Importing onnxruntime starts a thread that never ends, and a fork after it
# (an async vector environment) may deadlock, so tests/conftest.py runs these tests last.
NEEDS_ONNX_REASON = 'the onnx extra is not installed (pip install -e "./packages/rl-core[onnx]")'
needs_onnx = pytest.mark.skipif(
    importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None,
    reason=NEEDS_ONNX_REASON,
)

# The virtual robot needs rl-hardware's virtual extra (pip install -e "./packages/rl-hardware[virtual]"): MuJoCo.
# ./setup.sh installs it; CI's Unit Tests job does not, its Virtual Robot job does.
needs_mujoco = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is None,
    reason='the virtual extra is not installed (pip install -e "./packages/rl-hardware[virtual]")',
)

# Drawing a plot needs the plot extra (pip install -e "./packages/rl-core[plot]"): matplotlib. CI installs it
# (requirements-dev.txt); test_visualization.test_ci_has_matplotlib holds it to that.
needs_matplotlib = pytest.mark.skipif(
    importlib.util.find_spec("matplotlib") is None,
    reason='the plot extra is not installed (pip install -e "./packages/rl-core[plot]")',
)

# Child-process code that makes ``import matplotlib`` fail, as an install without the plot extra does.
WITHOUT_MATPLOTLIB = "import sys; sys.modules['matplotlib'] = None; "

# Writing an MP4 needs imageio-ffmpeg, from the video extra (pip install -e "./packages/rl-core[video]"); CI does not
# install it.
VIDEO_INSTALLED = importlib.util.find_spec("imageio_ffmpeg") is not None
needs_video = pytest.mark.skipif(
    not VIDEO_INSTALLED,
    reason='the video extra is not installed (pip install -e "./packages/rl-core[video]")',
)


# Gymnasium's classic-control, Box2D and toy-text (Taxi) renderers need pygame-ce (rl-challenges' box2d or toy-text
# extra, or the video extra); CI installs none of them, so a test that renders one of them skips there.
needs_pygame = pytest.mark.skipif(
    importlib.util.find_spec("pygame") is None,
    reason="pygame-ce is not installed (the box2d, toy-text or video extra)",
)


# The robot's GPIO chip. This machine is also the robot, so the tests that touch it run only when asked:
# RL_GPIO_HARDWARE=1 (read-only: chip and line information, nothing requested), and for the tests that
# drive a line RL_GPIO_LED_PIN and RL_GPIO_LOOPBACK_PIN too, the header pins of a wired LED and of a
# jumper from it (TESTING.md GPIO-3). CI sets none of them (test_gpio_contract.test_ci_has_no_gpio_hardware).
GPIO_HARDWARE_ENV = "RL_GPIO_HARDWARE"
GPIO_LED_PIN_ENV = "RL_GPIO_LED_PIN"
GPIO_LOOPBACK_PIN_ENV = "RL_GPIO_LOOPBACK_PIN"
NEEDS_GPIO_HARDWARE_REASON = (
    f"the robot's GPIO chip is read only when {GPIO_HARDWARE_ENV}=1 is set, gpiod is installed "
    "(the gpio extra of rl-hardware) and /dev/gpiochip0 is readable"
)
needs_gpio_hardware = pytest.mark.skipif(
    os.environ.get(GPIO_HARDWARE_ENV) != "1"
    or importlib.util.find_spec("gpiod") is None
    or not os.access("/dev/gpiochip0", os.R_OK | os.W_OK),
    reason=NEEDS_GPIO_HARDWARE_REASON,
)
NEEDS_GPIO_WIRING_REASON = f"a wired LED and loopback are named by {GPIO_LED_PIN_ENV} and {GPIO_LOOPBACK_PIN_ENV} (header pins)"
needs_gpio_wiring = pytest.mark.skipif(
    not (os.environ.get(GPIO_LED_PIN_ENV) and os.environ.get(GPIO_LOOPBACK_PIN_ENV)),
    reason=NEEDS_GPIO_WIRING_REASON,
)

# The robot's microphone, read through arecord only when RL_AUDIO_DEVICE names its ALSA device
# (plughw:C,D, from arecord -l). CI sets none (test_arecord_microphone.test_ci_has_no_audio_device).
AUDIO_DEVICE_ENV = "RL_AUDIO_DEVICE"
NEEDS_AUDIO_DEVICE_REASON = (
    f"the robot's microphone is read only when {AUDIO_DEVICE_ENV} names its ALSA device "
    "(plughw:C,D) and arecord (alsa-utils) is on PATH"
)
needs_audio_device = pytest.mark.skipif(
    not os.environ.get(AUDIO_DEVICE_ENV) or shutil.which("arecord") is None,
    reason=NEEDS_AUDIO_DEVICE_REASON,
)

# The robot's speaker, played through aplay only when RL_SPEAKER_DEVICE names its ALSA device. CI sets
# none (test_aplay_speaker.test_ci_has_no_speaker_device).
SPEAKER_DEVICE_ENV = "RL_SPEAKER_DEVICE"
NEEDS_SPEAKER_DEVICE_REASON = (
    f"the robot's speaker is played only when {SPEAKER_DEVICE_ENV} names its ALSA device "
    "(plughw:C,D) and aplay (alsa-utils) is on PATH"
)
needs_speaker_device = pytest.mark.skipif(
    not os.environ.get(SPEAKER_DEVICE_ENV) or shutil.which("aplay") is None,
    reason=NEEDS_SPEAKER_DEVICE_REASON,
)

# Sending SIGHUP, or any signal with os.kill, to this process: Windows has no SIGHUP or job control, and
# there os.kill ends the process (TerminateProcess) instead of raising a signal in it, SIGINT included.
# Such a test names its signals as strings, read with signal.Signals[name] in its body, so that the
# module still collects on Windows. signal.raise_signal delivers on every platform.
needs_posix_signals = pytest.mark.skipif(
    sys.platform == "win32", reason="SIGHUP and a catchable os.kill are POSIX only"
)


def can_symlink() -> bool:
    """Whether this process may create a symlink: on Windows only with Developer Mode or as an
    administrator (else ``WinError 1314``)."""
    with tempfile.TemporaryDirectory() as folder:
        try:
            os.symlink(folder, os.path.join(folder, "link"), target_is_directory=True)
        except OSError:
            return False
    return True


needs_symlinks = pytest.mark.skipif(
    not can_symlink(), reason="creating a symlink needs Developer Mode or admin rights on Windows"
)

# The motor guardian (rl_hardware.motor_guardian) runs on Linux only: pidfd, fcntl and the SPI device.
needs_linux_guardian = pytest.mark.skipif(
    sys.platform != "linux", reason="the motor guardian is Linux only"
)


@contextlib.contextmanager
def heeded(numbers: Iterable[int]) -> Iterator[None]:
    """Give the signals of ``numbers`` that this process ignores their default handler for the block,
    and ignore them again after: a test run started by ``nohup`` ignores SIGHUP, and one in a shell's
    ``$(...)`` SIGTSTP, and ``exit_on_signals`` leaves an ignored signal ignored."""
    ignored = [number for number in numbers if signal.getsignal(number) is signal.SIG_IGN]
    for number in ignored:
        signal.signal(number, signal.SIG_DFL)
    try:
        yield
    finally:
        for number in ignored:
            signal.signal(number, signal.SIG_IGN)


# Speech recognition: Vosk is rl-hardware's voice extra (./setup.sh installs it on Linux; CI does not), and
# its model (40 MB) is a manual download named by RL_VOSK_MODEL, the directory holding am/ conf/ graph/.
# The recorded clips (TESTING.md VOICE-2) are named by RL_VOICE_CLIPS and kept outside the repository. CI
# sets neither (test_vosk_recognizer.test_ci_has_no_vosk_model).
VOSK_MODEL_ENV = "RL_VOSK_MODEL"
VOICE_CLIPS_ENV = "RL_VOICE_CLIPS"


def vosk_missing() -> bool:
    """Whether ``import vosk`` would fail (also where a test hid it with ``sys.modules['vosk'] = None``)."""
    return importlib.util.find_spec("vosk") is None


def vosk_model_dir() -> str | None:
    """The speech model's directory, from RL_VOSK_MODEL, when vosk is installed and the directory holds
    a model (``conf/model.conf``); otherwise None."""
    path = os.environ.get(VOSK_MODEL_ENV)
    if vosk_missing() or not path or not os.path.isfile(os.path.join(path, "conf", "model.conf")):
        return None
    return path


def voice_clips_dir() -> str | None:
    """The recorded clips' directory, from RL_VOICE_CLIPS, when it holds a WAV file; otherwise None."""
    path = os.environ.get(VOICE_CLIPS_ENV)
    if not path or not os.path.isdir(path):
        return None
    return path if any(name.endswith(".wav") for name in os.listdir(path)) else None


NEEDS_VOSK_REASON = (
    'the voice extra is not installed (pip install -e "./packages/rl-hardware[voice]")'
)
NEEDS_VOSK_MODEL_REASON = (
    f"the speech model is used only when vosk is installed and {VOSK_MODEL_ENV} names its directory "
    "(docs/usage.md, Speech recognition with Vosk)"
)
NEEDS_VOICE_CLIPS_REASON = (
    f"the recorded clips are used only when {VOICE_CLIPS_ENV} names a directory of WAV files "
    "(TESTING.md VOICE-2)"
)
needs_vosk = pytest.mark.skipif(vosk_missing(), reason=NEEDS_VOSK_REASON)
needs_vosk_model = pytest.mark.skipif(vosk_model_dir() is None, reason=NEEDS_VOSK_MODEL_REASON)
needs_voice_clips = pytest.mark.skipif(voice_clips_dir() is None, reason=NEEDS_VOICE_CLIPS_REASON)


def uses_onnx(item: pytest.Item) -> bool:
    """Whether a collected test is marked ``needs_onnx``."""
    return any(m.kwargs.get("reason") == NEEDS_ONNX_REASON for m in item.iter_markers("skipif"))


def needs_simulator(environment_id: str) -> pytest.MarkDecorator:
    """Skip unless the simulator ``environment_id`` runs in is installed (Box2D, MuJoCo), with this
    project's install hint as the reason: the rule the wrappers check before ``gym.make``."""
    from rl_core.environments import missing_simulator

    hint = missing_simulator(environment_id)
    return pytest.mark.skipif(hint is not None, reason=hint or "")


def env_marks(environment_id: str) -> list[pytest.MarkDecorator]:
    """The marks a test that builds ``environment_id`` needs: a skip whose reason is the install
    hint where its simulator is missing here (as :func:`needs_simulator`), else none."""
    from rl_core.environments import missing_simulator

    hint = missing_simulator(environment_id)
    return [] if hint is None else [pytest.mark.skipif(True, reason=hint)]


def _build_challenge_env(challenge_cls: type, **settings: object) -> object:
    """``challenge_cls``'s wrapper from environment-config ``settings``, without rendering."""
    return challenge_cls().make_env(settings, render_mode=None)


def challenge_env_factories() -> list[object]:
    """One ``pytest.param`` per registered challenge, with the id of its key and the marks its
    environment needs (:func:`env_marks`): a factory taking environment-config settings as keywords
    (``seed``, ``obs_noise_std``, ``frame_stack`` ...) and returning the challenge's wrapper.

    A test parametrized over it covers a new challenge package without being edited."""
    from functools import partial

    from rl_core.challenges import discover_challenges

    return [
        pytest.param(partial(_build_challenge_env, cls), marks=env_marks(cls().name), id=key)
        for key, cls in sorted(discover_challenges().items())
    ]


def torch_td3_agent() -> type:
    """The PyTorch TD3 class, imported only when called: torch is optional."""
    from rl_core.agents.torch_td3_agent import TorchTD3Agent

    return TorchTD3Agent


def torch_sac_agent() -> type:
    """The PyTorch SAC class, imported only when called: torch is optional."""
    from rl_core.agents.torch_sac_agent import TorchSACAgent

    return TorchSACAgent


def torch_backend_cases(ddpg_config: Mapping[str, object]) -> list[tuple[type, dict[str, object]]]:
    """The PyTorch DDPG, TD3 and SAC backends as agent-contract cases, float64 on the CPU, where
    PyTorch is installed; none elsewhere (.venv and CI). Append them to a list of DDPG cases."""
    if importlib.util.find_spec("torch") is None:
        return []
    from rl_core.agents.torch_ddpg_agent import TorchDDPGAgent
    from rl_core.agents.torch_sac_agent import TorchSACAgent
    from rl_core.agents.torch_td3_agent import TorchTD3Agent

    config = {**ddpg_config, "backend": "torch", "device": "cpu", "dtype": "float64"}
    return [(TorchDDPGAgent, config), (TorchTD3Agent, dict(config)), (TorchSACAgent, dict(config))]


def vector_env(factory, config, num_envs, async_envs=False):
    """``num_envs`` environments from ``factory(section)`` (a challenge package's
    ``make_env_from_config``) in one Gymnasium vector environment, environment i seeded with seed + i
    (the convention the removed 0.2.0 vector factories had)."""
    seed = config.get("seed")
    sections = [{**config, "seed": None if seed is None else seed + i} for i in range(num_envs)]
    vector = gym.vector.AsyncVectorEnv if async_envs else gym.vector.SyncVectorEnv
    return vector([functools.partial(factory, section) for section in sections])


def package_of(path: Path) -> list[str]:
    """The dotted parts of the package a file under a ``src/`` root belongs to (``rl_core/utils/x.py`` gives
    ``["rl_core", "utils"]``); none for a file outside one, such as a root script."""
    src = next((parent for parent in path.parents if parent.name == "src"), None)
    return list(path.relative_to(src).parent.parts) if src else []


@functools.cache
def parse_source(source: str) -> ast.Module:
    """``ast.parse(source)``, once per text: the source scans read the same files test after test.
    Keyed on the text, not the path, so a file that changes, or a text a test crafts, gets its own
    tree. The tree is shared with every later caller of the same text, so read it and never change
    it. conftest empties the cache after each test module."""
    return ast.parse(source)


@functools.cache
def source_nodes(source: str) -> tuple[ast.AST, ...]:
    """Every node of ``parse_source(source)``, in ``ast.walk``'s order, once per text: walking the
    tree again in every scan costs more than parsing it. The same rules as ``parse_source``."""
    return tuple(ast.walk(parse_source(source)))


def clear_source_caches() -> None:
    """Empty ``parse_source``'s and ``source_nodes``' caches."""
    source_nodes.cache_clear()
    parse_source.cache_clear()


def resolved_imports(source: str, package: list[str]) -> list[tuple[int, str]]:
    """(line, module) for every static import in ``source``, a module of ``package`` (its dotted
    parts). Relative imports are resolved, and ``from x import y`` gives ``x.y`` as well as ``x``, so
    ``from rl_core import agents`` is seen as importing ``rl_core.agents``."""
    found: list[tuple[int, str]] = []
    for node in source_nodes(source):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            found.append((node.lineno, module))
            found.extend(
                (node.lineno, f"{module}.{alias.name}") for alias in node.names if alias.name != "*"
            )
    return found


class RecordingController:
    """A planning-comparison controller that hands each observation to ``inner`` and keeps the
    environment it was reset with, each observation (a copy) and each action."""

    def __init__(self, inner):
        self.inner = inner
        self.env = None
        self.observations, self.actions = [], []

    def reset(self, env, *, seed=None):
        self.env = env
        self.inner.reset(env, seed=seed)

    def act(self, observation):
        self.observations.append(np.array(observation, copy=True))
        action = self.inner.act(observation)
        self.actions.append(action)
        return action

    @property
    def ladder_level(self):
        return self.inner.ladder_level

    @property
    def estimated_pose(self):
        return self.inner.estimated_pose

    @property
    def halted(self):
        return self.inner.halted


def wired_header_pins() -> tuple[int, int]:
    """The header pin numbers of the wired LED and of the loopback pin, from the environment.

    Raises:
        ValueError: A value is not a header pin number, or both name the same pin.
    """
    numbers = []
    for name in (GPIO_LED_PIN_ENV, GPIO_LOOPBACK_PIN_ENV):
        value = os.environ.get(name, "")
        try:
            numbers.append(int(value))
        except ValueError:
            raise ValueError(f"{name} must be a header pin number, got {value!r}.") from None
    if numbers[0] == numbers[1]:
        raise ValueError(
            f"{GPIO_LED_PIN_ENV} and {GPIO_LOOPBACK_PIN_ENV} must be two different pins, "
            f"both are {numbers[0]}."
        )
    return numbers[0], numbers[1]

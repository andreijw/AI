"""``training.env_pool``: stepping several training environments one after another or in threads.

The threaded pool must give exactly the numbers of the inline one, so whole training runs are
compared, with environments made to finish each vector step in the reverse of their order. The rest
is what threads add: calls that overlap, an exception raised only once no environment is still being
stepped, Ctrl-C, and no thread left when training ends.
"""

import json
import signal
import threading
import time

import numpy as np
import pytest

from rl_cartpole.environments.cartpole_env import CartPoleEnv
from rl_core.agents import ContinuousActorCriticAgent
from rl_core.training import Trainer
from rl_core.training.curriculum import curriculum_from_config
from rl_core.training.parallel import InlinePool, ThreadedPool
from rl_pendulum.environments.pendulum_env import PendulumEnv
from tests.helpers import minimal_config, run_main
from tests.test_parallel_envs import (
    EVAL_SEED,
    MessageLogger,
    Recorder,
    ScriptedEnv,
    benchmark_report,
    cartpole_run,
    checkpoint_arrays,
    scripted,
)

THREAD_WAIT = 5.0  # seconds before a test gives up on another thread


def _pool_threads():
    return [t for t in threading.enumerate() if t.name.startswith("env-pool")]


@pytest.fixture(autouse=True)
def no_pool_thread_outlives_a_test():
    """A live thread makes a later fork (an async vector environment) risk a deadlock."""
    yield
    assert _pool_threads() == [], "a pool's threads should be gone once it is closed"


# ----------------------------------------------------------------------------------------------
# The key
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["", "Threaded", "processes", True, 2, None, ["inline"]])
def test_env_pool_is_read_strictly_even_with_one_environment(value):
    with pytest.raises(ValueError, match=r"env_pool must be one of inline, threaded, got"):
        Trainer(env=ScriptedEnv(0, [3]), agent=Recorder(), config={"env_pool": value})


def _record_threads(env_class):
    """``env_class`` noting the thread of each reset and step, the ones built first the slowest."""

    class Recorded(env_class):
        built: list["Recorded"] = []

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.threads: list[threading.Thread] = []
            self.delay = 0.002 / 2 ** len(self.built)
            self.built.append(self)

        def reset(self, *args, **kwargs):
            self.threads.append(threading.current_thread())
            return super().reset(*args, **kwargs)

        def step(self, action):
            self.threads.append(threading.current_thread())
            time.sleep(self.delay)
            return super().step(action)

    return Recorded


@pytest.mark.parametrize("training", [{}, {"env_pool": "inline"}])
def test_without_the_threaded_pool_every_environment_runs_in_the_calling_thread(tmp_path, training):
    env_class = _record_threads(CartPoleEnv)
    cartpole_run(tmp_path, 2, env_class=env_class, **training)
    assert {t for env in env_class.built for t in env.threads} == {threading.current_thread()}


def test_one_environment_trains_as_usual_without_a_thread(tmp_path):
    env_class = _record_threads(CartPoleEnv)
    threaded = cartpole_run(tmp_path / "t", 1, env_class=env_class, env_pool="threaded")
    inline = cartpole_run(tmp_path / "i", 1)
    assert set(env_class.built[0].threads) == {threading.current_thread()}
    _assert_same_run(threaded, inline, tmp_path / "t", tmp_path / "i")


def test_a_trainer_that_only_evaluates_is_not_given_the_pool():
    from rl_core.training.parallel import single_env_training

    training = {"num_envs": 8, "env_pool": "threaded", "num_episodes": 3}
    assert single_env_training(training) == {"num_episodes": 3}


# ----------------------------------------------------------------------------------------------
# The same numbers
# ----------------------------------------------------------------------------------------------


def _assert_same_run(first, second, first_dir, second_dir):
    """The same episodes and, in every checkpoint, the same weights, normaliser, agent generators,
    environment generators and metrics, bit for bit."""
    assert first.episode_rewards == second.episode_rewards
    assert first.episode_lengths == second.episode_lengths
    names = sorted(p.name for p in first_dir.iterdir())
    assert names and names == sorted(p.name for p in second_dir.iterdir())
    for name in names:
        a, b = checkpoint_arrays(first_dir / name), checkpoint_arrays(second_dir / name)
        assert a.keys() == b.keys()
        for key in a.keys() - {"agent_sha256"}:  # of a file that holds its own time of writing
            np.testing.assert_array_equal(a[key], b[key], err_msg=f"{name}: {key}")


def _pendulum_a2c_run(tmp_path, env_pool, env_class):
    """A2C windows over three environments whose noise a curriculum schedules."""
    envs = [env_class(seed=s, obs_noise_std=0.1, max_episode_steps=30) for s in (1, 102, 103)]
    eval_env = PendulumEnv(seed=9, obs_noise_std=0.1, max_episode_steps=30)
    section = {"mode": "linear", "start": {"obs_noise_std": 0.0}, "episodes": 6}
    trainer = Trainer(
        env=envs[0],
        agent=ContinuousActorCriticAgent(
            3, 1, {"seed": 5, "hidden_dim": 8, "n_steps": 4, "normalize_observations": True}
        ),
        config={
            "num_envs": 3,
            "env_pool": env_pool,
            "update_every": 4,
            "num_episodes": 9,
            "eval_frequency": 3,
            "save_frequency": 3,
            "checkpoint_dir": str(tmp_path),
        },
        logger=MessageLogger(),
        eval_env=eval_env,
        eval_seed=EVAL_SEED,
        curriculum=curriculum_from_config({"curriculum": section}, envs[0]),
        extra_envs=envs[1:],
    )
    try:
        trainer.train()
    finally:
        for env in (*envs, eval_env):
            env.close()
    return trainer


def _cartpole_episodes_run(tmp_path, env_pool, env_class):
    return cartpole_run(tmp_path, 3, env_class=env_class, env_pool=env_pool)


@pytest.mark.parametrize(
    ("run", "env_class"),
    [(_cartpole_episodes_run, CartPoleEnv), (_pendulum_a2c_run, PendulumEnv)],
    ids=["whole-episodes", "update-every-with-a-curriculum"],
)
def test_a_threaded_run_is_the_inline_run_bit_for_bit(tmp_path, run, env_class):
    recorded = _record_threads(env_class)
    threaded = run(tmp_path / "threaded", "threaded", recorded)
    inline = run(tmp_path / "inline", "inline", env_class)
    _assert_same_run(threaded, inline, tmp_path / "threaded", tmp_path / "inline")
    used = [set(env.threads) for env in recorded.built]
    assert all(len(threads) == 1 for threads in used), "one thread per environment, always its own"
    assert len(set.union(*used) - {threading.current_thread()}) == 3


def test_a_run_may_resume_with_the_other_pool(tmp_path):
    cartpole_run(tmp_path / "run", 2)
    checkpoint = tmp_path / "run" / "agent_episode_4.pt"
    inline = cartpole_run(tmp_path / "i", 2, resume=checkpoint)
    threaded = cartpole_run(tmp_path / "t", 2, resume=checkpoint, env_pool="threaded")
    _assert_same_run(threaded, inline, tmp_path / "t", tmp_path / "i")


@pytest.mark.parametrize("pool_class", [InlinePool, ThreadedPool])
def test_results_are_in_environment_order_and_only_the_named_environments_play(pool_class):
    recorded = _record_threads(ScriptedEnv)
    envs = [recorded(i, [5]) for i in range(3)]
    pool = pool_class(envs)
    try:
        assert pool.num_envs == 3
        assert [r.env_index for r in pool.reset([2, 0], None)] == [0, 2]
        results = pool.step({2: 0, 0: 0})
    finally:
        pool.close()
    assert [r.env_index for r in results] == [0, 2]
    assert [tuple(r.observation) for r in results] == [(0, 0, 1), (2, 0, 1)]
    assert (envs[1].resets, envs[1].steps) == (0, 0)


# ----------------------------------------------------------------------------------------------
# At the same time
# ----------------------------------------------------------------------------------------------


class _MeetingEnv(ScriptedEnv):
    """Returns from a reset or step only once every environment is inside one."""

    def __init__(self, env_id, lengths, barrier):
        super().__init__(env_id, lengths)
        self.barrier = barrier

    def reset(self, seed=None, options=None):
        self.barrier.wait()
        return super().reset()

    def step(self, action):
        self.barrier.wait()
        return super().step(action)


def test_resets_and_steps_of_one_vector_step_overlap():
    barrier = threading.Barrier(3, timeout=THREAD_WAIT)
    pool = ThreadedPool([_MeetingEnv(i, [4], barrier) for i in range(3)])
    try:
        pool.reset([0, 1, 2], None)
        assert len(pool.step({0: 0, 1: 0, 2: 0})) == 3
    finally:
        pool.close()


# ----------------------------------------------------------------------------------------------
# Errors, Ctrl-C and the threads' end
# ----------------------------------------------------------------------------------------------


class _FailingEnv(ScriptedEnv):
    """Runs ``on_step(step number)`` inside each step, and notes whether it is inside one."""

    def __init__(self, env_id, on_step):
        super().__init__(env_id, [1000])
        self.on_step = on_step
        self.inside = False

    def step(self, action):
        self.inside = True
        try:
            self.on_step(self.steps + 1)
            return super().step(action)
        finally:
            self.inside = False


def _trainer(envs):
    return Trainer(
        env=envs[0],
        agent=Recorder(),
        config={"num_envs": len(envs), "env_pool": "threaded", "num_episodes": 4},
        logger=MessageLogger(),
        eval_env=ScriptedEnv(99, [2]),
        eval_seed=EVAL_SEED,
        extra_envs=envs[1:],
    )


def test_the_first_environments_error_is_raised_once_no_environment_is_still_stepping():
    errors = {1: RuntimeError("environment 1"), 2: OSError("environment 2")}

    def fail(index, delay):
        def on_step(step):
            time.sleep(delay)
            if index in errors:
                raise errors[index]

        return on_step

    # Environment 2 fails first, then 1, and 3 finishes its step last.
    envs = [_FailingEnv(i, fail(i, delay)) for i, delay in enumerate([0.0, 0.1, 0.0, 0.3])]
    pool = ThreadedPool(envs)
    try:
        pool.reset([0, 1, 2, 3], None)
        with pytest.raises(RuntimeError) as raised:
            pool.step({0: 0, 1: 0, 2: 0, 3: 0})
        assert [env.inside for env in envs] == [False] * 4, "raised before every step had returned"
    finally:
        pool.close()
    assert raised.value is errors[1], "the environment's own exception, not a wrapper"
    assert (envs[0].steps, envs[3].steps) == (1, 1), "the others finished their step"


def _failures(caplog):
    """Each logged environment failure: its message and the exception whose traceback it shows."""
    return [(r.getMessage(), r.exc_info[1]) for r in caplog.records if r.exc_info]


@pytest.mark.parametrize(
    ("first", "logged"),
    [(0, [(0, "waiting for"), (1, "lower")]), (1, [(1, "waiting for")])],
    ids=["the-raised-one-first", "the-raised-one-last"],
)
def test_an_error_is_logged_when_it_is_not_raised_or_must_wait(caplog, first, logged):
    """The other environment fails only once the first failure is in the log."""
    errors = [RuntimeError("environment 0"), OSError("environment 1")]

    def fail(index):
        def on_step(step):
            deadline = time.monotonic() + THREAD_WAIT
            while index != first and not _failures(caplog) and time.monotonic() < deadline:
                time.sleep(0.005)
            raise errors[index]

        return on_step

    pool = ThreadedPool([_FailingEnv(index, fail(index)) for index in (0, 1)])
    try:
        with pytest.raises(RuntimeError):
            pool.step({0: 0, 1: 0})
    finally:
        pool.close()
    failures = _failures(caplog)
    assert [error for _, error in failures] == [errors[index] for index, _ in logged]
    for (message, _), (index, why) in zip(failures, logged, strict=True):
        assert f"Environment {index} failed" in message and why in message


def test_the_threads_are_gone_when_training_ends():
    seen = []

    class Watching(Recorder):
        def update(self, batch):
            seen.append(len(_pool_threads()))
            return super().update(batch)

    trainer, _ = scripted([[3], [4]], agent=Watching(), env_pool="threaded", num_episodes=4)
    trainer.train()
    assert seen and set(seen) == {2}, "two environments, two threads, while training"
    assert _pool_threads() == []


def test_the_threads_are_gone_when_an_environment_fails():
    def fail(step):
        if step == 3:
            raise RuntimeError("environment")

    with pytest.raises(RuntimeError, match="environment"):
        _trainer([_FailingEnv(0, lambda step: None), _FailingEnv(1, fail)]).train()
    assert _pool_threads() == []


def test_the_threads_are_gone_when_the_agent_fails():
    class Broken(Recorder):
        def update(self, batch):
            assert len(_pool_threads()) == 2, "training uses a thread per environment"
            raise RuntimeError("agent")

    trainer, _ = scripted([[3], [4]], agent=Broken(), env_pool="threaded", num_episodes=4)
    with pytest.raises(RuntimeError, match="agent"):
        trainer.train()
    assert _pool_threads() == []


needs_pthread_kill = pytest.mark.skipif(
    not hasattr(signal, "pthread_kill"), reason="sends SIGINT to the main thread"
)


@pytest.fixture
def ctrl_c():
    """SIGINT raises KeyboardInterrupt, also where pytest was started with it ignored, as a shell
    starts a background job."""
    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, old)


def _interrupt_main_thread():
    signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)


def _interrupted(call, ready):
    """Make ``call`` in the main thread and press Ctrl-C 0.2 s after ``ready()`` holds."""

    def press():
        deadline = time.monotonic() + THREAD_WAIT
        while not ready() and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.2)
        _interrupt_main_thread()

    thread = threading.Thread(target=press)
    # Started and joined in the block: a Ctrl-C that comes late fails this test, not the session.
    with pytest.raises(KeyboardInterrupt):
        thread.start()
        call()
        thread.join()
    thread.join()


@needs_pthread_kill
def test_ctrl_c_ends_training_once_every_environment_finished_its_step(ctrl_c):
    entered = threading.Event()

    def interrupt(step):
        if step == 2:  # once environment 0 is in its step: one not begun yet is cancelled
            entered.wait(THREAD_WAIT)
            _interrupt_main_thread()

    def slow(step):
        if step == 2:
            entered.set()
            time.sleep(0.3)

    envs = [_FailingEnv(0, slow), _FailingEnv(1, interrupt)]
    with pytest.raises(KeyboardInterrupt):
        _trainer(envs).train()
    assert [env.inside for env in envs] == [False, False]
    assert [env.steps for env in envs] == [2, 2]
    assert _pool_threads() == []


@needs_pthread_kill
def test_a_second_ctrl_c_stops_waiting_for_an_environment_that_hangs(ctrl_c):
    hang, entered = threading.Event(), threading.Event()

    def stuck(step):
        entered.set()
        hang.wait(2 * THREAD_WAIT)

    envs = [_FailingEnv(0, stuck), _FailingEnv(1, lambda step: None)]
    pool = ThreadedPool(envs)
    pool.reset([0, 1], None)
    try:
        for wait_for_it in (lambda: pool.step({0: 0, 1: 0}), pool.close):
            _interrupted(wait_for_it, ready=entered.is_set)
        assert entered.is_set() and envs[0].inside, "Ctrl-C twice should not wait for the step"
    finally:
        hang.set()  # as closing the environment ends a step that waits for its process
    # Not joined: an interrupted join leaves Python 3.12 taking the running thread for finished.
    deadline = time.monotonic() + THREAD_WAIT
    while _pool_threads() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _pool_threads() == [], "the threads end by themselves once the step returns"


@needs_pthread_kill
def test_an_error_is_shown_while_another_environment_hangs(ctrl_c, caplog):
    """The run waits for the environment that hangs, and Ctrl-C then replaces the error."""
    hang, error = threading.Event(), RuntimeError("environment 1")

    def fail(step):
        raise error

    envs = [_FailingEnv(0, lambda step: hang.wait(2 * THREAD_WAIT)), _FailingEnv(1, fail)]
    pool = ThreadedPool(envs)
    shown_before_ctrl_c = []

    def shown():
        shown_before_ctrl_c[:] = _failures(caplog)
        return bool(shown_before_ctrl_c)

    try:
        _interrupted(lambda: pool.step({0: 0, 1: 0}), ready=shown)
        assert envs[0].inside, "environment 0 should still hang"
    finally:
        hang.set()
        pool.close()
    ((message, shown_error),) = shown_before_ctrl_c
    assert shown_error is error and "Environment 1" in message
    assert len(_failures(caplog)) == 1, "shown once"


# ----------------------------------------------------------------------------------------------
# The scripts
# ----------------------------------------------------------------------------------------------


def test_train_py_trains_with_the_threaded_pool(tmp_path, monkeypatch):
    runs = {}
    for env_pool in ("inline", "threaded"):
        folder = tmp_path / env_pool
        folder.mkdir()
        config = minimal_config(
            folder,
            agent={"type": "reinforce", "config": {"seed": 3, "hidden_dim": 8}},
            training={"num_envs": 3, "num_episodes": 6, "save_frequency": 6, "env_pool": env_pool},
        )
        run_main(["--config", config], monkeypatch)
        runs[env_pool] = checkpoint_arrays(next(folder.rglob("agent_episode_6.pt")))
    assert runs["inline"].keys() == runs["threaded"].keys()
    for key, value in runs["inline"].items():
        np.testing.assert_array_equal(runs["threaded"][key], value, err_msg=key)


def test_train_py_refuses_an_unknown_pool(tmp_path, monkeypatch):
    config = minimal_config(tmp_path, training={"num_envs": 2, "env_pool": "processes"})
    with pytest.raises(ValueError, match="env_pool"):
        run_main(["--config", config], monkeypatch)


def test_the_benchmark_measures_the_same_run_with_the_threaded_pool(tmp_path):
    records = []
    for env_pool in ("inline", "threaded"):
        folder = tmp_path / env_pool
        benchmark_report(folder, 3, env_pool=env_pool)
        metrics = json.loads((folder / "out-3" / "benchmark_metrics.json").read_text())
        runs = metrics["detailed_runs"]["reinforce"]
        records.append([{k: v for k, v in run.items() if k != "duration"} for run in runs])
    assert records[0] and records[0] == records[1]


def test_the_benchmark_refuses_an_unknown_pool(tmp_path):
    with pytest.raises(ValueError, match="env_pool"):
        benchmark_report(tmp_path, 3, env_pool="processes")

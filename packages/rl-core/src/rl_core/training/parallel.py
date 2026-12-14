"""Several training environments stepped in lockstep (``training.num_envs``).

The trainer asks a pool for every environment's step at once: one :meth:`EnvPool.reset` for the
environments that start an episode, then one :meth:`EnvPool.step` with the action of every one that
is playing. ``training.env_pool`` chooses the pool: :class:`InlinePool` (``inline``, the default)
steps the environments one after another, :class:`ThreadedPool` (``threaded``) at the same time, one
thread each. A run gives the same numbers with either. The calls are batched so that worker
processes, or a simulator that steps many robots as one array, could implement the same interface.

A pool never resets an environment on its own: the trainer decides when each one starts an episode
(after the curriculum's settings, and only while the budget allows), so the observation a step
returns is always the true last one of a finished episode.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence, Set
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from functools import partial
from typing import Any, NamedTuple, Protocol, TypeVar

import numpy as np

from ..environments import ResumableEnv
from ..utils.config_values import positive_int
from .curriculum import require_schedulable

_logger = logging.getLogger(__name__)

NUM_ENVS_KEY = "num_envs"
ENV_POOL_KEY = "env_pool"

_Result = TypeVar("_Result")


class ResetResult(NamedTuple):
    """One environment's start of an episode."""

    env_index: int
    observation: Any
    info: dict[str, Any]


class StepResult(NamedTuple):
    """One environment's step, as ``env.step`` returned it."""

    env_index: int
    observation: Any
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


class EnvPool(Protocol):
    """Training environments the trainer resets and steps together."""

    @property
    def num_envs(self) -> int: ...

    def reset(
        self, indices: Sequence[int], settings: Mapping[str, Any] | None
    ) -> list[ResetResult]: ...

    def step(self, actions: Mapping[int, Any]) -> list[StepResult]: ...

    def close(self) -> None:
        """Release what the pool itself holds. The environments stay open: they are the caller's."""
        ...


def _reset_env(env: Any, index: int, settings: Mapping[str, Any] | None) -> ResetResult:
    """Start an episode in ``env``, giving it the curriculum's ``settings`` first when there are any."""
    if settings is not None:
        require_schedulable(env).apply_settings(settings)
    observation, info = env.reset()
    return ResetResult(index, observation, info)


def _step_env(env: Any, index: int, action: Any) -> StepResult:
    observation, reward, terminated, truncated, info = env.step(action)
    return StepResult(index, observation, reward, terminated, truncated, info)


class InlinePool:
    """
    The environments themselves, stepped one after another in this process.

    An environment not named in a :meth:`step` call is not touched, so an environment that has
    finished its last episode draws nothing more from its generators.
    """

    def __init__(self, envs: Sequence[Any]) -> None:
        self.envs = tuple(envs)

    @property
    def num_envs(self) -> int:
        return len(self.envs)

    def reset(
        self, indices: Sequence[int], settings: Mapping[str, Any] | None = None
    ) -> list[ResetResult]:
        """Start an episode in each of ``indices``, in ascending order, giving each the
        curriculum's ``settings`` first when there are any."""
        return [_reset_env(self.envs[index], index, settings) for index in sorted(indices)]

    def step(self, actions: Mapping[int, Any]) -> list[StepResult]:
        """Step each environment named in ``actions`` with its action, in ascending order."""
        return [_step_env(self.envs[index], index, actions[index]) for index in sorted(actions)]

    def close(self) -> None:
        """Nothing to release."""


def _log_failures(futures: Mapping[Future[Any], int], among: Set[Future[Any]], why: str) -> None:
    """Log the error, with its traceback, of each call ``among`` the ``futures`` that failed."""
    for future, index in futures.items():
        if future in among and (error := future.exception()) is not None:
            _logger.warning("Environment %d failed (%s): %r", index, why, error, exc_info=error)


class ThreadedPool:
    """
    The environments stepped at the same time in this process, each always in its own thread.

    The results are those of :class:`InlinePool`, in the same order, whichever environment finishes
    first: each owns its generators. Environments must share no state they change.

    It saves time only where ``step`` waits or releases the GIL, as one that asks a simulator run as
    a child process does. An environment computed in Python runs no faster, and pays for the
    hand-over between threads.

    An environment is built and closed in the caller's thread, but reset and stepped in its own, which
    ends in :meth:`close`, before the environment is closed. So what is bound to a thread and made in
    ``reset`` holds in every ``step`` but not in ``env.close()``: a child process started with
    ``PR_SET_PDEATHSIG`` is killed by :meth:`close`. NumPy's ``errstate`` is per thread too, so a
    caller's does not reach the steps.

    The threads start with the first calls. While they live, a ``fork``
    that does not ``exec`` may deadlock the child: an environment that starts its process in
    ``reset`` should use ``subprocess``, or multiprocessing's ``spawn``.
    """

    def __init__(self, envs: Sequence[Any]) -> None:
        self.envs = tuple(envs)
        # An executor of one thread per environment, not one of N threads, which would give each call
        # to whichever is free: state bound to the thread that reset an environment holds in step.
        self._executors = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"env-pool-{index}")
            for index in range(len(self.envs))
        ]

    @property
    def num_envs(self) -> int:
        return len(self.envs)

    def reset(
        self, indices: Sequence[int], settings: Mapping[str, Any] | None = None
    ) -> list[ResetResult]:
        """:meth:`InlinePool.reset`, at the same time; an error is raised as :meth:`step` does."""
        return self._call_each(
            {index: partial(_reset_env, self.envs[index], index, settings) for index in indices}
        )

    def step(self, actions: Mapping[int, Any]) -> list[StepResult]:
        """
        Step each environment named in ``actions`` with its action, at the same time; the results
        are in ascending order of index.

        Raises:
            Whatever the environment of the lowest index that failed raised, unchanged, once every
            other has finished its step (with :class:`InlinePool` those after it are not stepped).
            The errors that are not raised are logged.
        """
        return self._call_each(
            {i: partial(_step_env, self.envs[i], i, action) for i, action in actions.items()}
        )

    def _call_each(self, calls: Mapping[int, Callable[[], _Result]]) -> list[_Result]:
        """Make each environment's call in its thread; the results by ascending index. A failure is
        logged unless it is the one raised and no other environment had to be waited for."""
        futures = {self._executors[index].submit(calls[index]): index for index in sorted(calls)}
        done: set[Future[_Result]] = set()
        pending = set(futures)
        try:
            while pending:
                done, pending = wait(pending, return_when=FIRST_EXCEPTION)
                if pending:  # one of them may hang, and the failure would never be raised
                    _log_failures(futures, done, "waiting for the other environments' steps")
        except KeyboardInterrupt:
            _logger.warning(
                "Interrupted: stopping once every environment has finished its step "
                "(Ctrl-C again stops waiting)"
            )
            raise  # close() waits for the steps in progress
        failed = [future for future in futures if future.exception() is not None]
        _log_failures(futures, done & set(failed[1:]), "a lower environment's error is raised")
        return [future.result() for future in futures]

    def close(self) -> None:
        """
        Wait for the calls in progress and end the threads, so that the environments can be closed.

        After an interrupted call (Ctrl-C) some environments may still be in their step. A second
        Ctrl-C, for one that hangs, ends this wait too: each thread then ends when its step returns,
        which closing the environment may bring about. A step that never returns keeps its thread,
        and Python waits for it at exit, so the process may need another Ctrl-C to end. An
        environment whose step can hang should have a timeout of its own.
        """
        # An error that arrives during this wait is not logged: Ctrl-C in a terminal also reaches the
        # environments' child processes, so each would report its simulator dying.
        for executor in self._executors:  # all told before any is waited for
            executor.shutdown(wait=False, cancel_futures=True)
        for executor in self._executors:
            executor.shutdown(wait=True)


_POOLS: dict[str, Callable[[Sequence[Any]], EnvPool]] = {
    "inline": InlinePool,
    "threaded": ThreadedPool,
}


def num_envs_of(training: Mapping[str, Any]) -> int:
    """``training.num_envs``: a positive integer, 1 when unset."""
    return positive_int(training, NUM_ENVS_KEY, 1)


def env_pool_of(training: Mapping[str, Any]) -> Callable[[Sequence[Any]], EnvPool]:
    """The pool ``training.env_pool`` names, to be built from the environments: ``inline`` when unset.

    Raises:
        ValueError: If it names no pool.
    """
    name = training.get(ENV_POOL_KEY, "inline")
    if not isinstance(name, str) or name not in _POOLS:
        raise ValueError(f"{ENV_POOL_KEY} must be one of {', '.join(_POOLS)}, got {name!r}")
    return _POOLS[name]


def single_env_training(training: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of a training section without ``num_envs`` and ``env_pool``, for a trainer that only
    evaluates on one environment (``record.py``, the robustness sweep) from a config that trains
    several."""
    several = (NUM_ENVS_KEY, ENV_POOL_KEY)
    return {key: value for key, value in training.items() if key not in several}


def env_state_key(index: int, key: str) -> str:
    """The trainer-file key of environment ``index``'s generator state ``key``: environment 0 keeps
    the keys a one-environment run has always written."""
    return key if index == 0 else f"env{index}_{key}"


def rng_states(envs: Sequence[Any]) -> dict[str, np.ndarray]:
    """Every resumable environment's generators, under :func:`env_state_key`."""
    return {
        env_state_key(index, key): value
        for index, env in enumerate(envs)
        if isinstance(env, ResumableEnv)
        for key, value in env.rng_state().items()
    }


def split_rng_states(envs: Sequence[Any], state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The saved ``state`` of each environment, keyed as its own ``rng_state()``."""
    split = []
    for index, env in enumerate(envs):
        own = env.rng_state() if isinstance(env, ResumableEnv) else {}
        split.append(
            {
                key: state[env_state_key(index, key)]
                for key in own
                if env_state_key(index, key) in state
            }
        )
    return split

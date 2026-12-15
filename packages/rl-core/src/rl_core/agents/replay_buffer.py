"""Experience replay buffer for off-policy reinforcement learning."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from rl_core.seeding import (
    AGENT_REPLAY_STREAM,
    check_generator_state,
    derive_rng,
    generator_state,
    restore_generator,
)

from .observation_normalizer import RunningMeanStd

_COLUMNS = ("observations", "actions", "rewards", "next_observations", "dones")


class ReplayBuffer:
    """
    Fixed-capacity FIFO ring buffer storing transition tuples for off-policy RL.

    Stores transitions in pre-allocated NumPy arrays to ensure O(1) insertions
    and efficient uniform batch sampling without python list overhead.

    Transitions are represented as:
        (observation, action, reward, next_observation, done)

    Actions are discrete (int64 scalars) by default, or continuous float64 vectors of length
    ``action_dim`` when it is given.

    With a ``normalizer`` (an agent's ``normalize_observations`` statistics) the buffer stores the
    raw observations a trainer batch carries (``raw_observations``, ``raw_next_observations``) and
    normalises each sampled batch with the statistics as they are then, as Stable-Baselines3 does,
    so no stored input goes stale as the statistics move. The buffer only reads them.

    With a ``mask_width`` (a discrete agent's number of actions) it also takes each transition's
    next-state action mask (``next_action_masks``, the legal actions of ``next_observation``) in a
    column made on the first masked batch, so an unmasked buffer holds none. A buffer holds masked
    transitions or unmasked ones, never both: an environment reports masks on every step or none.
    """

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        seed: int | None = None,
        *,
        action_dim: int | None = None,
        normalizer: RunningMeanStd | None = None,
        mask_width: int | None = None,
    ) -> None:
        """
        Initialise the ReplayBuffer.

        Args:
            capacity: Maximum number of transitions to store.
            observation_dim: Dimensionality of observation vectors.
            seed: Optional RNG seed for reproducible random sampling.
            action_dim: Length of a continuous action vector, or None for discrete actions.
            normalizer: Running statistics that sampled observations are normalised with, or
                None to store and sample the observations as given.
            mask_width: The number of discrete actions a next-state mask has, or None for a
                buffer that takes no masks.

        Raises:
            ValueError: If capacity, observation_dim or action_dim is non-positive.
        """
        if capacity <= 0:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
        if observation_dim <= 0:
            raise ValueError(f"observation_dim must be a positive integer, got {observation_dim!r}")

        if action_dim is not None and action_dim <= 0:
            raise ValueError(f"action_dim must be a positive integer, got {action_dim!r}")

        self.capacity: int = int(capacity)
        self.action_dim: int | None = None if action_dim is None else int(action_dim)
        self.observation_dim: int = int(observation_dim)
        self._normalizer: RunningMeanStd | None = normalizer
        # Sampling on the agent's replay stream of the seed, apart from the environment's numbers.
        self._rng: np.random.Generator = derive_rng(seed, AGENT_REPLAY_STREAM)

        self.observations: npt.NDArray[np.float64] = np.zeros(
            (self.capacity, self.observation_dim), dtype=np.float64
        )
        self.actions: npt.NDArray[Any] = (
            np.zeros(self.capacity, dtype=np.int64)
            if self.action_dim is None
            else np.zeros((self.capacity, self.action_dim), dtype=np.float64)
        )
        self.rewards: npt.NDArray[np.float64] = np.zeros(self.capacity, dtype=np.float64)
        self.next_observations: npt.NDArray[np.float64] = np.zeros(
            (self.capacity, self.observation_dim), dtype=np.float64
        )
        self.dones: npt.NDArray[np.bool_] = np.zeros(self.capacity, dtype=bool)
        self.mask_width: int | None = None if mask_width is None else int(mask_width)
        # Made by the first masked batch; None while the buffer holds no masked transition.
        self.next_action_masks: npt.NDArray[np.bool_] | None = None

        self._idx: int = 0
        self._size: int = 0

    def add(
        self,
        obs: npt.ArrayLike,
        action: int | npt.ArrayLike,
        reward: float,
        next_obs: npt.ArrayLike,
        done: bool,
    ) -> None:
        """
        Insert a single transition into the ring buffer.

        Overwrites the oldest transition when the buffer reaches capacity.

        Args:
            obs: Observation vector before transition.
            action: Discrete action taken, or a continuous action vector of length ``action_dim``.
            reward: Scalar reward received.
            next_obs: Observation vector after transition.
            done: Whether the transition is terminal, so its Bellman target must not bootstrap
                from ``next_obs``. Store a time-limit cut as not terminal.
        """
        self._prepare_mask_column(masked=False)
        self.observations[self._idx] = np.asarray(obs, dtype=np.float64)
        self.actions[self._idx] = self._actions_array(action, single=True)
        self.rewards[self._idx] = float(reward)
        self.next_observations[self._idx] = np.asarray(next_obs, dtype=np.float64)
        self.dones[self._idx] = bool(done)

        self._idx = (self._idx + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def add_batch(
        self,
        obs: npt.ArrayLike,
        actions: npt.ArrayLike,
        rewards: npt.ArrayLike,
        next_obs: npt.ArrayLike,
        dones: npt.ArrayLike,
        *,
        next_action_masks: npt.ArrayLike | None = None,
    ) -> None:
        """
        Insert a batch of transitions into the ring buffer.

        Args:
            obs: Array of observations of shape (N, observation_dim).
            actions: Discrete actions of shape (N,), or continuous ones of shape (N, action_dim).
            rewards: Array of scalar rewards of shape (N,).
            next_obs: Array of next observations of shape (N, observation_dim).
            dones: Terminal flags of shape (N,): True means no bootstrap from the next
                observation (a true termination, not a time-limit cut).
            next_action_masks: The legal actions of each next observation, shape
                (N, mask_width), or None for an environment that reports no masks.

        Raises:
            ValueError: If input array lengths do not match, continuous actions are not
                shaped (N, action_dim), or the masks cannot be stored: see
                :meth:`_checked_next_masks` and :meth:`_prepare_mask_column`.
        """
        columns: dict[str, npt.NDArray[Any]] = {
            "observations": np.asarray(obs, dtype=np.float64),
            "actions": self._actions_array(actions, single=False),
            "rewards": np.asarray(rewards, dtype=np.float64),
            "next_observations": np.asarray(next_obs, dtype=np.float64),
            "dones": np.asarray(dones, dtype=bool),
        }
        n = len(columns["observations"])
        lengths = {name: len(column) for name, column in columns.items()}
        if set(lengths.values()) != {n}:
            raise ValueError(
                f"Inconsistent batch lengths: obs={n}, actions={lengths['actions']}, "
                f"rewards={lengths['rewards']}, next_obs={lengths['next_observations']}, "
                f"dones={lengths['dones']}"
            )
        masks = self._checked_next_masks(next_action_masks, columns["dones"])
        if n == 0:
            return
        self._prepare_mask_column(masked=masks is not None)
        if masks is not None:
            columns["next_action_masks"] = masks

        # If incoming batch exceeds buffer capacity, keep the most recent elements
        if n > self.capacity:
            columns = {name: column[-self.capacity :] for name, column in columns.items()}
            n = self.capacity

        # From the write index towards the end, then (if it wraps) from index 0.
        first = min(n, self.capacity - self._idx)
        for name, column in columns.items():
            stored = getattr(self, name)
            stored[self._idx : self._idx + first] = column[:first]
            stored[: n - first] = column[first:]

        self._idx = (self._idx + n) % self.capacity
        self._size = min(self._size + n, self.capacity)

    def add_transitions(self, batch: dict[str, Any]) -> int:
        """
        Store a trainer batch: a transition is terminal only if the episode really ended there.

        Uses the batch's ``terminated`` flags when present (the trainer sends them), else its
        ``dones``, so a cut at the time limit still bootstraps from the next state. A batch
        without ``next_observations`` or without either flag is not stored. With a normalizer
        the batch's ``raw_observations`` and ``raw_next_observations`` are stored instead of its
        (normalised) ``observations`` and ``next_observations``.

        Returns:
            The number of transitions stored (0 if the batch was not stored).

        Raises:
            ValueError: If ``terminated`` has a different length from ``actions``, or, with a
                normalizer, a stored batch lacks ``raw_observations`` or ``raw_next_observations``.
        """
        terminal = batch.get("terminated", batch.get("dones"))
        if "terminated" in batch and len(batch["terminated"]) != len(batch.get("actions", [])):
            raise ValueError(
                f"terminated has {len(batch['terminated'])} flags for "
                f"{len(batch.get('actions', []))} actions"
            )
        if "next_observations" not in batch or terminal is None:
            return 0
        prefix = ""
        if self._normalizer is not None:
            prefix = "raw_"
            for key in ("raw_observations", "raw_next_observations"):
                if key not in batch:
                    raise ValueError(
                        f"a normalising agent's batch needs {key}: its buffer stores the raw "
                        "observations and normalises them when sampled (the Trainer sends them)"
                    )
        self.add_batch(
            batch[f"{prefix}observations"],
            batch["actions"],
            batch["rewards"],
            batch[f"{prefix}next_observations"],
            terminal,
            next_action_masks=batch.get("next_action_masks"),
        )
        return len(batch["actions"])

    def _checked_next_masks(
        self, masks: npt.ArrayLike | None, dones: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.bool_] | None:
        """
        A batch's next-state masks as booleans, or None for a batch without them.

        Raises:
            ValueError: If this buffer takes no masks, the masks are not one row of
                ``mask_width`` per transition, or a transition that is not terminal leads to a
                state with no legal action (its target would bootstrap from no action).
        """
        if masks is None:
            return None
        if self.mask_width is None:
            raise ValueError(
                "next_action_masks given, but this replay buffer takes no action masks"
            )
        array = np.asarray(masks)
        expected = (len(dones), self.mask_width)
        if array.shape != expected:
            raise ValueError(f"next_action_masks must have shape {expected}, got {array.shape}")
        legal = array.astype(bool)
        stuck = np.flatnonzero(~legal.any(axis=1) & ~dones)
        if stuck.size:
            raise ValueError(
                f"next_action_masks allows no legal action in row {int(stuck[0])}, which is not "
                "terminal: its target would bootstrap from a state with no action"
            )
        return legal

    def _prepare_mask_column(self, masked: bool) -> None:
        """
        Make the mask column for an empty buffer's first masked batch, or drop it for an unmasked
        one.

        Raises:
            ValueError: If the buffer holds transitions of the other kind.
        """
        if self._size == 0:
            if not masked:
                self.next_action_masks = None
            elif self.next_action_masks is None:
                self.next_action_masks = np.zeros((self.capacity, self.mask_width or 0), dtype=bool)
            return
        if masked != (self.next_action_masks is not None):
            raise ValueError(
                "A replay buffer cannot mix transitions with and without next_action_masks: an "
                "environment reports info['action_mask'] on every step or on none"
            )

    def _actions_array(self, actions: Any, single: bool) -> npt.NDArray[Any]:
        """
        Actions as stored: int64 when discrete; float64 of shape (action_dim,) for one continuous
        action or (N, action_dim) for a batch, never reshaped to fit.

        Raises:
            ValueError: If a continuous action array has any other shape.
        """
        if self.action_dim is None:
            return np.asarray(actions, dtype=np.int64)
        arr = np.asarray(actions, dtype=np.float64)
        batch_length = arr.shape[0] if arr.ndim else 0
        expected = (self.action_dim,) if single else (batch_length, self.action_dim)
        if arr.shape != expected:
            kind = "action" if single else "actions"
            raise ValueError(
                f"Continuous {kind} must have shape {expected} (action_dim={self.action_dim}), "
                f"got {arr.shape}"
            )
        return arr

    def sample(self, batch_size: int) -> dict[str, Any]:
        """
        Sample a random batch of transitions uniformly without replacement.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            Dictionary with keys 'observations', 'actions', 'rewards',
            'next_observations', and 'dones', and 'next_action_masks' for masked transitions;
            with a normalizer, both observation arrays are normalised by its current statistics.

        Raises:
            ValueError: If batch_size <= 0 or batch_size > len(self).
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if batch_size > self._size:
            raise ValueError(
                f"Cannot sample {batch_size} samples from buffer with size {self._size}"
            )

        indices = self._rng.choice(self._size, size=batch_size, replace=False)

        sample = {
            "observations": self._sampled(self.observations[indices]),
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_observations": self._sampled(self.next_observations[indices]),
            "dones": self.dones[indices],
        }
        if self.next_action_masks is not None:
            sample["next_action_masks"] = self.next_action_masks[indices]
        return sample

    def _sampled(self, observations: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Stored observations as a sample gives them: normalised now, with a normalizer."""
        if self._normalizer is None:
            return observations
        return self._normalizer.normalize(observations)

    def can_sample(self, batch_size: int) -> bool:
        """Return True if the buffer contains at least batch_size transitions."""
        return self._size >= batch_size

    KEY_PREFIX = "replay_"

    def checkpoint_state(self) -> dict[str, np.ndarray]:
        """
        The buffer as checkpoint arrays under ``replay_`` keys: the filled part of each column
        (sampling draws indices below the size, so the rest is never read), the capacity, the
        next write index, the size and the sampling generator; and ``replay_next_action_masks``
        for masked transitions. The columns are views of the buffer, valid until the next write.
        """
        state = {f"{self.KEY_PREFIX}{name}": getattr(self, name)[: self._size] for name in _COLUMNS}
        if self.next_action_masks is not None:
            state[f"{self.KEY_PREFIX}next_action_masks"] = self.next_action_masks[: self._size]
        state[f"{self.KEY_PREFIX}capacity"] = np.array(self.capacity)
        state[f"{self.KEY_PREFIX}idx"] = np.array(self._idx)
        state[f"{self.KEY_PREFIX}size"] = np.array(self._size)
        state[f"{self.KEY_PREFIX}rng"] = generator_state(self._rng)
        return state

    def restore(self, data: Mapping[str, Any]) -> None:
        """
        Replace the contents with a checkpoint's; a checkpoint without ``replay_`` keys empties
        the buffer. Without ``replay_next_action_masks`` (an unmasked or older checkpoint) the
        restored transitions are unmasked.

        Raises:
            ValueError: Naming the key, if the saved capacity differs from this buffer's, the
                write index or size is inconsistent, a column's shape or dtype does not fit, or
                masks are saved for a buffer that takes none. The buffer is then unchanged.
        """
        key = self.KEY_PREFIX
        if f"{key}size" not in data:
            self.clear()
            return
        names = ("capacity", "idx", "rng", *_COLUMNS)
        missing = [f"{key}{name}" for name in names if f"{key}{name}" not in data]
        if missing:
            raise ValueError(
                f"Checkpoint holds part of a replay buffer; missing {', '.join(missing)}"
            )
        idx, size = self._checked_position(data)
        columns = {name: np.asarray(data[f"{key}{name}"]) for name in _COLUMNS}
        for name, column in columns.items():
            current = getattr(self, name)
            if column.shape != (size, *current.shape[1:]) or column.dtype != current.dtype:
                raise ValueError(
                    f"{key}{name} has shape {column.shape} and dtype {column.dtype}, expected "
                    f"{(size, *current.shape[1:])} and {current.dtype}"
                )
        masks = self._checked_saved_masks(data, size)
        check_generator_state(self._rng, data[f"{key}rng"], f"{key}rng")
        restore_generator(self._rng, data[f"{key}rng"])
        for name, column in columns.items():
            getattr(self, name)[:size] = column
        self.next_action_masks = None
        if masks is not None:
            self.next_action_masks = np.zeros((self.capacity, masks.shape[1]), dtype=bool)
            self.next_action_masks[:size] = masks
        self._idx, self._size = idx, size

    def _checked_saved_masks(
        self, data: Mapping[str, Any], size: int
    ) -> npt.NDArray[np.bool_] | None:
        """The checkpoint's mask column once it fits this buffer, or None if it saved none."""
        key = f"{self.KEY_PREFIX}next_action_masks"
        if key not in data:
            return None
        masks = np.asarray(data[key])
        if self.mask_width is None:
            raise ValueError(f"{key} is saved, but this replay buffer takes no action masks")
        expected = (size, self.mask_width)
        if masks.shape != expected or masks.dtype != bool:
            raise ValueError(
                f"{key} has shape {masks.shape} and dtype {masks.dtype}, expected {expected} "
                "and bool"
            )
        return masks

    def _checked_position(self, data: Mapping[str, Any]) -> tuple[int, int]:
        """The saved write index and size, once they fit this buffer's capacity."""
        key = self.KEY_PREFIX
        for name in ("capacity", "idx", "size"):
            if np.asarray(data[f"{key}{name}"]).shape != ():
                raise ValueError(f"{key}{name} must be a single integer")
        capacity, idx, size = (int(data[f"{key}{n}"]) for n in ("capacity", "idx", "size"))
        if capacity != self.capacity:
            raise ValueError(
                f"{key}capacity is {capacity}, this buffer holds {self.capacity}: a wrapped "
                "buffer cannot move to another capacity"
            )
        if not 0 <= size <= capacity:
            raise ValueError(f"{key}size {size} is outside [0, {capacity}]")
        if not 0 <= idx < capacity or (size < capacity and idx != size):
            raise ValueError(f"{key}idx {idx} does not fit size {size} and capacity {capacity}")
        return idx, size

    def clear(self) -> None:
        """Reset the buffer to empty state; its next batch may be masked or not."""
        self._idx = 0
        self._size = 0

    def __len__(self) -> int:
        """Return the current number of transitions stored."""
        return self._size

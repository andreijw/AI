"""Shared base class for actor-critic style agents."""

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np

from rl_core.seeding import AGENT_EXPLORATION_STREAM, AGENT_WEIGHTS_STREAM, derive_rng
from rl_core.utils.config_values import positive_int

from .base_agent import BaseAgent
from .discrete_sampling import DiscreteSampling
from .inference import DenseLayer, InferencePolicy
from .optim import Optimizer, optimizer_from_config
from .returns import episode_end
from .softmax import stable_softmax


class ActorCriticBase(DiscreteSampling, BaseAgent):
    """
    Shared base for actor-critic style agents (A2C / PPO) with a two-headed MLP.

    Provides a common shared-trunk / dual-head network architecture, forward
    pass, discounted-return computation, stochastic/greedy action selection,
    and NumPy-npz checkpoint save/load.

    Subclasses must implement :meth:`update` and must set ``self.learning_rate``
    (with their own default) before finishing ``__init__``.

    Config keys shared by all subclasses (all optional):
        gamma        (float): Discount factor ∈ (0, 1]. Default: 0.99.
        hidden_dim   (int):   Shared hidden layer width. Default: 128.
        value_coef   (float): Critic-loss weight. Default: 0.5.
        entropy_coef (float): Entropy-bonus weight. Default: 0.01.
        seed         (int):   RNG seed for weight initialisation. Default: None.
        optimizer    (str):   "sgd" or "adam" (see :mod:`rl_core.agents.optim`). Default: "sgd".
        max_grad_norm (float): Global gradient-norm clip, with either optimizer. Default: none.
    """

    learning_rate: float

    def __init__(self, observation_dim: int, action_dim: int, config: dict[str, Any]):
        super().__init__(observation_dim, action_dim, config)

        self.gamma: float = float(config.get("gamma", 0.99))
        self.hidden_dim: int = positive_int(config, "hidden_dim", 128)
        self.value_coef: float = float(config.get("value_coef", 0.5))
        self.entropy_coef: float = float(config.get("entropy_coef", 0.01))

        self._validate_dims(observation_dim, action_dim)
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in the interval (0, 1], got {self.gamma!r}")
        if self.value_coef < 0.0:
            raise ValueError(f"value_coef must be non-negative, got {self.value_coef!r}")
        if self.entropy_coef < 0.0:
            raise ValueError(f"entropy_coef must be non-negative, got {self.entropy_coef!r}")

        # He-initialised weights for ReLU activations.
        rng = derive_rng(config.get("seed"), AGENT_WEIGHTS_STREAM)
        # Action sampling (_select_action_from_probs) on its own stream.
        self._explore_rng = derive_rng(config.get("seed"), AGENT_EXPLORATION_STREAM)
        scale1 = np.sqrt(2.0 / observation_dim)
        scale_head = np.sqrt(2.0 / self.hidden_dim)

        # Shared trunk: obs → hidden
        self._W1: np.ndarray = rng.standard_normal((observation_dim, self.hidden_dim)) * scale1
        self._b1: np.ndarray = np.zeros(self.hidden_dim)

        # Policy head (actor): hidden → action_dim (softmax)
        self._W_pi: np.ndarray = rng.standard_normal((self.hidden_dim, action_dim)) * scale_head
        self._b_pi: np.ndarray = np.zeros(action_dim)

        # Value head (critic): hidden → scalar
        self._W_v: np.ndarray = rng.standard_normal(self.hidden_dim) * scale_head
        self._b_v: float = 0.0

        self._optimizer: Optimizer | None = optimizer_from_config(config, self._parameters())

    def _parameters(self) -> dict[str, Any]:
        """The network parameters by name, keyed as in :meth:`_zero_ac_gradients`."""
        return {
            "W1": self._W1,
            "b1": self._b1,
            "W_pi": self._W_pi,
            "b_pi": self._b_pi,
            "W_v": self._W_v,
            "b_v": self._b_v,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _forward(
        self, obs: np.ndarray, action_mask: np.ndarray | None = None
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """
        Forward pass through the shared trunk and both heads.

        Args:
            obs: Single observation vector of shape (observation_dim,).
            action_mask: Optional booleans (action_dim,): the probabilities are then the softmax
                over the legal actions, exactly 0 elsewhere.

        Returns:
            Tuple of (action_probabilities, state_value, hidden_activations).
        """
        h = np.maximum(0.0, obs @ self._W1 + self._b1)  # ReLU hidden layer

        # Policy head
        probs = stable_softmax(h @ self._W_pi + self._b_pi, action_mask)

        # Value head (scalar)
        value = float(h @ self._W_v) + self._b_v

        return probs, value, h

    def _forward_batch(
        self, observations: np.ndarray, action_masks: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Forward pass for a batch of observations; row ``i`` matches :meth:`_forward` on row ``i``.

        Args:
            observations: Array of shape (B, observation_dim).
            action_masks: Optional booleans (B, action_dim), each row's legal actions.

        Returns:
            Tuple of (probabilities (B, action_dim), values (B,), hidden activations (B, H)).
        """
        h = np.maximum(0.0, observations @ self._W1 + self._b1)
        probs = stable_softmax(h @ self._W_pi + self._b_pi, action_masks)  # per row
        values = h @ self._W_v + self._b_v
        return probs, values, h

    def _parse_trajectory(
        self, batch: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """
        Extract and validate a trajectory batch into typed arrays.

        Raises ``ValueError`` if the lengths of observations, actions, and
        rewards do not all match.

        Args:
            batch: Dictionary with keys "observations", "actions", "rewards".

        Returns:
            Tuple of (observations, actions, rewards, n_steps).
        """
        observations = np.asarray(batch["observations"], dtype=np.float64)
        actions = np.asarray(batch["actions"], dtype=int)
        rewards = np.asarray(batch["rewards"], dtype=np.float64)
        n_steps = len(rewards)
        if not (len(observations) == len(actions) == n_steps):
            raise ValueError(
                "Inconsistent trajectory lengths: "
                f"observations={len(observations)}, "
                f"actions={len(actions)}, "
                f"rewards={n_steps}"
            )
        return observations, actions, rewards, n_steps

    def _bootstrap_cut(
        self, batch: dict[str, Any], rewards: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        One episode's end flags, and its rewards with a time-limit cut bootstrapped.

        The last step always ends the advantage estimate (see :func:`episode_end`). If the episode
        was cut rather than terminated (its final ``terminated``, or else ``done``, is False) and
        its next state is known, ``gamma * V(next_observations[-1])`` is added to a copy of its
        last reward, as Stable-Baselines3 does for timeouts; without a next state the cut is
        treated as an end. ``rewards`` is not modified.

        Returns:
            ``(dones, rewards)``, each of shape (n_steps,).
        """
        dones, bootstrap_obs = episode_end(
            len(rewards),
            batch.get("dones"),
            batch.get("terminated"),
            batch.get("next_observations"),
        )
        if bootstrap_obs is not None:
            _, next_value, _ = self._forward(bootstrap_obs)
            rewards = rewards.copy()
            rewards[-1] += self.gamma * next_value
        return dones, rewards

    def _zero_ac_gradients(self) -> dict[str, Any]:
        """
        Return a zeroed gradient dictionary matching the network parameters.

        Returns:
            Dict with keys ``W1``, ``b1``, ``W_pi``, ``b_pi``, ``W_v``, ``b_v``.
        """
        return {
            "W1": np.zeros_like(self._W1),
            "b1": np.zeros_like(self._b1),
            "W_pi": np.zeros_like(self._W_pi),
            "b_pi": np.zeros_like(self._b_pi),
            "W_v": np.zeros_like(self._W_v),
            "b_v": 0.0,
        }

    def _accumulate_ac_gradients(
        self,
        grads: dict[str, Any],
        obs: np.ndarray,
        h: np.ndarray,
        d_pi_logits: np.ndarray,
        d_v_out: float,
    ) -> None:
        """
        Accumulate actor-critic gradients for one time-step in-place.

        Args:
            grads:       Gradient accumulator dict (modified in-place).
            obs:         Observation vector for this step.
            h:           Hidden activations from the forward pass.
            d_pi_logits: Gradient w.r.t. policy logits.
            d_v_out:     Gradient w.r.t. value head output.
        """
        grads["W_pi"] += np.outer(h, d_pi_logits)
        grads["b_pi"] += d_pi_logits
        grads["W_v"] += d_v_out * h
        grads["b_v"] += d_v_out

        # Backpropagate through the shared trunk
        d_h = self._W_pi @ d_pi_logits + d_v_out * self._W_v
        d_pre_h = d_h * (h > 0)  # ReLU derivative

        grads["W1"] += np.outer(obs, d_pre_h)
        grads["b1"] += d_pre_h

    def _apply_ac_gradients(self, grads: dict[str, Any], scale: float) -> None:
        """
        Apply accumulated gradients to the network parameters.

        Args:
            grads: Gradient accumulator dict (from :meth:`_zero_ac_gradients`).
            scale: Multiplier applied to each gradient before subtraction
                   (typically ``learning_rate / n_steps``).
        """
        self._W1 -= scale * grads["W1"]
        self._b1 -= scale * grads["b1"]
        self._W_pi -= scale * grads["W_pi"]
        self._b_pi -= scale * grads["b_pi"]
        self._W_v -= scale * grads["W_v"]
        self._b_v -= scale * grads["b_v"]

    def _step(
        self, grads: dict[str, Any], n_steps: int, learning_rate: float | None = None
    ) -> None:
        """
        Take one optimiser step on gradients summed over ``n_steps`` steps.

        With plain SGD (the default) the parameters move by ``learning_rate / n_steps`` times
        the summed gradients. With ``optimizer: adam`` the mean gradient is stepped with Adam at
        ``learning_rate``. ``learning_rate`` defaults to ``self.learning_rate``; a scheduled
        rate is passed explicitly.
        """
        lr = self.learning_rate if learning_rate is None else learning_rate
        if self._optimizer is None:
            self._apply_ac_gradients(grads, lr / n_steps)
            return
        mean = {name: gradient / n_steps for name, gradient in grads.items()}
        self._apply_ac_gradients(self._optimizer.step(mean, lr), 1.0)

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    def _action_probabilities(
        self, observation: np.ndarray, action_mask: np.ndarray | None
    ) -> np.ndarray:
        """The policy head's probabilities (``DiscreteSampling`` acts on them)."""
        return self._forward(observation, action_mask)[0]

    @abstractmethod
    def update(self, batch: dict[str, Any]) -> dict[str, float]:
        """Update agent parameters using collected trajectory data."""

    def _inference_network(self) -> InferencePolicy:
        """ReLU hidden layer, then the policy head's logits (the value head is not exported)."""
        return InferencePolicy(
            layers=(
                DenseLayer(self._W1, self._b1, relu=True),
                DenseLayer(self._W_pi, self._b_pi, relu=False),
            ),
            head="argmax",
        )

    def _checkpoint_arrays(self) -> dict[str, Any]:
        arrays: dict[str, Any] = {k: np.asarray(v) for k, v in self._parameters().items()}
        if self._optimizer is not None:
            arrays.update(self._optimizer.state())
        return arrays

    def _load_checkpoint_arrays(self, data: Mapping[str, Any]) -> None:
        self._W1 = data["W1"]
        self._b1 = data["b1"]
        self._W_pi = data["W_pi"]
        self._b_pi = data["b_pi"]
        self._W_v = data["W_v"]
        self._b_v = float(data["b_v"])
        if self._optimizer is not None:
            self._optimizer.load_state(data)

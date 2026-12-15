"""Acting from a discrete policy's action probabilities, for the agents that have one."""

from abc import abstractmethod

import numpy as np


class DiscreteSampling:
    """Mixin for an agent whose policy gives a probability per discrete action (REINFORCE and the
    discrete Actor-Critics, ``ActorCriticBase``). Listed before ``BaseAgent``, which sets
    ``action_dim``; the agent creates ``_explore_rng`` (AGENT_EXPLORATION_STREAM) and provides
    :meth:`_action_probabilities`."""

    action_dim: int
    _explore_rng: np.random.Generator

    @abstractmethod
    def _action_probabilities(
        self, observation: np.ndarray, action_mask: np.ndarray | None
    ) -> np.ndarray:
        """The policy's probabilities for one observation, over the legal actions of
        ``action_mask`` (exactly 0 elsewhere) when it is given."""

    def select_action(self, observation: np.ndarray, training: bool = True) -> int:
        """
        Select an action given an observation.

        During training the action is sampled from the policy distribution. During evaluation
        the greedy (highest-probability) action is returned.

        Args:
            observation: Current observation vector.
            training:    If True, sample stochastically; otherwise act greedily.

        Returns:
            Selected action index.
        """
        return self._select_action_from_probs(
            self._action_probabilities(observation, None), training
        )

    def select_masked_action(
        self, observation: np.ndarray, action_mask: np.ndarray, training: bool = True
    ) -> int:
        """
        As :meth:`select_action`, from the softmax over the legal actions only: an illegal action
        has probability exactly 0, so it is never sampled nor chosen greedily.

        Args:
            observation: Current observation vector.
            action_mask: Booleans, one per action, True where legal; at least one is.
            training:    If True, sample stochastically; otherwise act greedily.
        """
        probs = self._action_probabilities(observation, action_mask)
        return self._select_action_from_probs(probs, training)

    def _select_action_from_probs(self, probs: np.ndarray, training: bool) -> int:
        """
        Sample or greedily select an action from a probability distribution, sampling with the
        subclass's ``_explore_rng``.

        Args:
            probs:    Action probability distribution.
            training: If True, sample stochastically; otherwise act greedily.

        Returns:
            Selected action index.
        """
        if training:
            return int(self._explore_rng.choice(self.action_dim, p=probs))
        return int(np.argmax(probs))

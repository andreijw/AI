"""Which actions are legal now: ``info["action_mask"]`` from an environment's ``reset`` and
``step``, read, checked and used to choose an action.

The convention is Gymnasium's (its Taxi environment): an array of one entry per action of a
``Discrete(n)`` space, 1 (or True) where the action is legal. The mask in a step's ``info`` is that
of the observation the step returns. An environment reports it on every reset and step or on none.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

ACTION_MASK_KEY = "action_mask"

type Mask = npt.NDArray[np.bool_]


class _Agent(Protocol):
    """What :func:`choose_action` needs of an agent (``BaseAgent`` has both; the environments
    package does not import the agents package)."""

    def select_action(self, observation: Any, training: bool = True) -> Any: ...

    def select_masked_action(
        self, observation: Any, action_mask: Mask, training: bool = True
    ) -> Any: ...


def action_mask_from_info(info: Mapping[str, Any], action_dim: int) -> Mask | None:
    """
    The legal actions ``info`` reports, as a new boolean array, or None if it reports none.

    The array is a copy: an environment that rewrites one buffer in place cannot change a mask
    already handed to the agent or stored with a step.

    Raises:
        ValueError: If the mask is not one entry per action, or holds anything but 0 and 1.
    """
    if ACTION_MASK_KEY not in info:
        return None
    raw = np.asarray(info[ACTION_MASK_KEY])
    if raw.shape != (action_dim,):
        raise ValueError(
            f"{ACTION_MASK_KEY} must hold one entry for each of the {action_dim} actions, "
            f"got shape {raw.shape}"
        )
    if raw.dtype != bool and not np.isin(raw, (0, 1)).all():
        raise ValueError(f"{ACTION_MASK_KEY} entries must be 0 or 1 (or booleans), got {raw}")
    return np.array(raw, dtype=bool)


def require_legal_action(mask: Mask, where: str) -> None:
    """
    Raises:
        ValueError: If ``mask`` allows no action; ``where`` says which step, for the message.
    """
    if not mask.any():
        raise ValueError(f"{ACTION_MASK_KEY} allows no legal action ({where})")


def choose_action(
    agent: _Agent, observation: Any, action_mask: Mask | None, training: bool, where: str = ""
) -> Any:
    """
    The agent's action: ``select_action`` as without masks when ``action_mask`` is None, otherwise
    ``select_masked_action`` among the legal actions.

    Raises:
        ValueError: If the mask allows no action, or the agent cannot take masks.
    """
    if action_mask is None:
        return agent.select_action(observation, training=training)
    require_legal_action(action_mask, where or "where an action is chosen")
    return agent.select_masked_action(observation, action_mask, training=training)

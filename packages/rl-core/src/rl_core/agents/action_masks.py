"""Scores restricted to the legal actions of a mask: the maths a masking agent and an exported
policy share. Reading a mask from an environment is ``rl_core.environments.action_masks``."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

_NO_LEGAL_ACTION = "action_mask allows no legal action, so there is no action to choose"


def legal_logits(values: npt.ArrayLike, mask: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    ``values`` with every illegal entry replaced by ``-inf``, so a softmax gives it probability 0
    and an argmax never picks it. Legal entries are returned unchanged, bit for bit.

    Args:
        values: Scores of shape (A,) or (B, A): logits or Q-values.
        mask: Booleans of the same shape, True where the action is legal. Each row needs one.
    """
    return np.where(mask, values, -np.inf)


def masked_argmax(values: npt.ArrayLike, mask: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """
    The first largest legal value of each row: an index for (A,), an array of them for (B, A).

    Raises:
        ValueError: If a row allows no action: no answer would be legal.
    """
    if not np.asarray(mask, dtype=bool).any(axis=-1).all():
        raise ValueError(_NO_LEGAL_ACTION)
    return np.argmax(legal_logits(values, mask), axis=-1).astype(np.int64)


def uniform_legal_action(rng: np.random.Generator, mask: npt.ArrayLike) -> int:
    """
    A legal action drawn uniformly (Gymnasium's ``Discrete.sample(mask=...)``) with one
    ``integers`` draw, so with every action legal it is the draw ``rng.integers(0, A)`` gives.

    Raises:
        ValueError: If the mask allows no action.
    """
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        raise ValueError(_NO_LEGAL_ACTION)
    return int(legal[rng.integers(0, len(legal))])


def batch_action_masks(
    batch: Mapping[str, Any], n_steps: int, action_dim: int
) -> npt.NDArray[np.bool_] | None:
    """
    A trainer batch's ``action_masks`` (the legal actions of each step's observation) as booleans
    of shape (n_steps, action_dim), or None for a batch without them.

    Raises:
        ValueError: If the masks have another shape, or a step's action is illegal under its own
            mask (the masks are then not those the actions were chosen under).
    """
    if "action_masks" not in batch:
        return None
    masks = np.asarray(batch["action_masks"], dtype=bool)
    if masks.shape != (n_steps, action_dim):
        raise ValueError(
            f"action_masks must have shape {(n_steps, action_dim)} (one mask per step), "
            f"got {masks.shape}"
        )
    actions = np.asarray(batch["actions"], dtype=np.int64)
    illegal = np.flatnonzero(~masks[np.arange(n_steps), actions])
    if illegal.size:
        step = int(illegal[0])
        raise ValueError(
            f"action_masks: step {step} (from 0) took action {actions[step]}, which its own mask "
            "makes illegal"
        )
    return masks

"""The numerically stable softmax shared by the discrete policy agents."""

import numpy as np

from .action_masks import legal_logits


def stable_softmax(logits: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """
    Softmax over the last axis, shifted by each row's maximum so ``exp`` never overflows.

    Subtracting the maximum leaves the result unchanged mathematically and keeps every exponent
    at or below zero, so logits of ±1000 give finite probabilities instead of inf / inf.

    Args:
        logits: Array of shape (action_dim,) for one observation, or (batch, action_dim) for a
            batch; each row is normalised on its own.
        mask: Optional booleans of the same shape, True where an action is legal (each row needs
            one). Illegal actions get probability exactly 0 and the legal ones the softmax of their
            own logits. Without it the computation is the unmasked one, unchanged.

    Returns:
        Array of the same shape and float dtype as ``logits`` whose rows sum to one.
        ``logits`` is not modified.
    """
    if mask is not None:
        logits = legal_logits(logits, mask)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / exp_logits.sum(axis=-1, keepdims=True)

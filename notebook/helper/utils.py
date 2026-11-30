"""Shared math helpers: softmax, NLL, BIC, sampling, and clipping."""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import log_loss
from sklearn.utils.extmath import softmax as sklearn_softmax

from notebook.helper.config import BETA_MAX, BETA_MIN, LOG_FLOOR


def softmax(x: list[float]) -> list[float]:
    """Return a probability distribution from unnormalized scores.

    Uses ``sklearn.utils.extmath.softmax``. A row of non-finite or all-zero
    weights becomes uniform. Probabilities are floored at ``LOG_FLOOR`` and
    renormalized so NLL never sees an exact zero.
    """
    if not x:
        return []
    scores = np.asarray(x, dtype=float)
    finite = np.isfinite(scores)
    if not finite.any():
        share = 1.0 / len(x)
        return [share] * len(x)
    safe = np.where(finite, scores, -np.inf)
    weights = sklearn_softmax(safe.reshape(1, -1))[0]
    total = float(weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        share = 1.0 / len(x)
        return [share] * len(x)
    floored = np.maximum(weights, LOG_FLOOR)
    floored /= floored.sum()
    return floored.tolist()


def nll(probability: float) -> float:
    """Negative log probability of one observed action, floored at ``LOG_FLOOR``.

    Implemented via ``sklearn.metrics.log_loss`` (sum, not mean).
    """
    clipped = float(np.clip(probability, LOG_FLOOR, 1.0))
    return float(log_loss([1], [clipped], normalize=False, labels=[0, 1]))


def bic(nll_value: float, k: int, n_samples: int) -> float:
    """Bayesian Information Criterion from NLL: ``2 * NLL + k * log(n)``.

    Equivalent to ``-2 * llf + k * log(n)`` with ``llf = -nll_value``.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if k < 0:
        raise ValueError("k must be non-negative")
    return float(2.0 * nll_value + k * np.log(n_samples))


def change_in_bic(bic_reference: float, bic_other: float) -> float:
    """``bic_other - bic_reference``. Positive means ``bic_other`` is worse."""
    return bic_other - bic_reference


def _sample(probabilities: list[float]) -> int:
    """Draw an index from a discrete distribution."""
    if not probabilities:
        raise ValueError("cannot sample from an empty action set")
    threshold = random.random()
    cumulative = 0.0
    last = len(probabilities) - 1
    for action, probability in enumerate(probabilities):
        cumulative += probability
        if threshold <= cumulative or action == last:
            return action
    return last


def _ln(probability: float) -> float:
    """Natural log, floored so a zero probability cannot yield -inf."""
    return float(np.log(max(probability, LOG_FLOOR)))


def _clip_beta(beta: float) -> float:
    """Keep beta inside the range used by the published simulations."""
    return float(min(max(beta, BETA_MIN), BETA_MAX))


def _state_index(state: int, n_states: int) -> int:
    """Return ``state`` as an index, rejecting bools and out-of-range values."""
    if isinstance(state, bool):
        raise TypeError("state must be an integer index, not bool")
    try:
        index = state.__index__()
    except AttributeError as exc:
        raise TypeError("state must be an integer index") from exc
    if not 0 <= index < n_states:
        raise IndexError(f"state {index} is outside 0..{n_states - 1}")
    return index


def _clip_params(
    values: Sequence[float], bounds: Sequence[tuple[float, float]]
) -> list[float]:
    return [
        min(max(float(value), low), high) for value, (low, high) in zip(values, bounds)
    ]

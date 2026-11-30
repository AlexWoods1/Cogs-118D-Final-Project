"""Shared math helpers: thin wrappers around numpy / scipy / sklearn / statsmodels."""

from __future__ import annotations

import operator
from collections.abc import Sequence

import numpy as np
from scipy.special import softmax as scipy_softmax
from sklearn.metrics import log_loss
from statsmodels.tools.eval_measures import bic as statsmodels_bic

from notebook.helper.config import BETA_MAX, BETA_MIN, LOG_FLOOR


def softmax(x: list[float]) -> list[float]:
    """Return a probability distribution from unnormalized scores.

    Uses ``scipy.special.softmax``. Non-finite scores are treated as ``-inf``.
    Probabilities are floored at ``LOG_FLOOR`` and renormalized so NLL never
    sees an exact zero.
    """
    if not x:
        return []
    scores = np.asarray(x, dtype=float)
    finite = np.isfinite(scores)
    if not finite.any():
        share = 1.0 / len(x)
        return [share] * len(x)
    safe = np.where(finite, scores, -np.inf)
    weights = scipy_softmax(safe)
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
    """Bayesian Information Criterion from NLL via ``statsmodels``.

    ``statsmodels`` takes log-likelihood, so we pass ``llf = -nll_value``.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if k < 0:
        raise ValueError("k must be non-negative")
    return float(statsmodels_bic(-nll_value, n_samples, k))


def _sample(probabilities: list[float]) -> int:
    """Draw an index from a discrete distribution via ``numpy.random.choice``."""
    if not probabilities:
        raise ValueError("cannot sample from an empty action set")
    return int(np.random.choice(len(probabilities), p=probabilities))


def _ln(probability: float) -> float:
    """Natural log, floored so a zero probability cannot yield -inf."""
    return float(np.log(np.clip(probability, LOG_FLOOR, None)))


def _clip_beta(beta: float) -> float:
    """Keep beta inside the range used by the published simulations."""
    return float(np.clip(beta, BETA_MIN, BETA_MAX))


def _state_index(state: int, n_states: int) -> int:
    """Return ``state`` as an index, rejecting bools and out-of-range values."""
    if isinstance(state, bool):
        raise TypeError("state must be an integer index, not bool")
    try:
        index = operator.index(state)
    except TypeError as exc:
        raise TypeError("state must be an integer index") from exc
    if not 0 <= index < n_states:
        raise IndexError(f"state {index} is outside 0..{n_states - 1}")
    return index


def _clip_params(
    values: Sequence[float], bounds: Sequence[tuple[float, float]]
) -> list[float]:
    lows, highs = zip(*bounds) if bounds else ((), ())
    return np.clip(values, lows, highs).astype(float).tolist()

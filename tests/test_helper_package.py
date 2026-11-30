"""Package layout and library-backed math helpers for notebook.helper."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import log_loss
from scipy.special import softmax as scipy_softmax
from sklearn.metrics import log_loss
from statsmodels.tools.eval_measures import bic as statsmodels_bic

from notebook import helper
from notebook.helper import (
    AdaptiveCapacity,
    Hybrid,
    Payload,
    Policy,
    RLWM,
    StandardRL,
    bic,
    nll,
    softmax,
)
from notebook.helper.config import (
    BETA_MAX,
    BETA_MIN,
    COST_LEARNING_RATE,
    LOG_FLOOR,
    REWARD_LEARNING_RATE,
)

EXPECTED_MODULES = (
    "adaptive_capacity",
    "compressed",
    "config",
    "fitting",
    "hybrid",
    "loading",
    "payload",
    "plotting",
    "policy",
    "rlwm",
    "standard_rl",
    "utils",
)


@pytest.mark.parametrize("module_name", EXPECTED_MODULES)
def test_helper_submodules_import(module_name: str) -> None:
    module = importlib.import_module(f"notebook.helper.{module_name}")
    assert module.__name__ == f"notebook.helper.{module_name}"


def test_policy_classes_live_in_dedicated_modules() -> None:
    assert Policy.__module__ == "notebook.helper.policy"
    assert StandardRL.__module__ == "notebook.helper.standard_rl"
    assert AdaptiveCapacity.__module__ == "notebook.helper.adaptive_capacity"
    assert Hybrid.__module__ == "notebook.helper.hybrid"
    assert RLWM.__module__ == "notebook.helper.rlwm"
    assert Payload.__module__ == "notebook.helper.payload"
    assert issubclass(StandardRL, Policy)
    assert issubclass(AdaptiveCapacity, Policy)
    assert issubclass(Hybrid, Policy)
    assert issubclass(RLWM, Policy)


def test_config_exposes_experiment_constants() -> None:
    assert COST_LEARNING_RATE == pytest.approx(0.01)
    assert REWARD_LEARNING_RATE == pytest.approx(0.01)
    assert BETA_MIN == pytest.approx(0.1)
    assert BETA_MAX == pytest.approx(30.0)
    assert LOG_FLOOR == pytest.approx(1e-12)
    assert helper.DATA_DIR == Path(__file__).resolve().parents[1] / "Data"


def test_softmax_matches_scipy_special() -> None:
    scores = [1.0, 2.0, 3.0]
    expected = scipy_softmax(np.asarray(scores, dtype=float))
    floored = np.maximum(expected, LOG_FLOOR)
    floored /= floored.sum()
    assert softmax(scores) == pytest.approx(floored.tolist())


def test_nll_matches_sklearn_log_loss() -> None:
    for probability in (1.0, 0.5, 1e-12, 0.0):
        clipped = float(np.clip(probability, LOG_FLOOR, 1.0))
        expected = float(log_loss([1], [clipped], normalize=False, labels=[0, 1]))
        assert nll(probability) == pytest.approx(expected)


def test_bic_matches_statsmodels() -> None:
    nll_value, k, n_samples = 3.5, 4, 20
    expected = float(statsmodels_bic(-nll_value, n_samples, k))
    assert bic(nll_value, k, n_samples) == pytest.approx(expected)
    assert bic(nll_value, k, n_samples) == pytest.approx(
        2.0 * nll_value + k * math.log(n_samples)
    )

"""Choice models from Lai & Gershman (2024).

Standard RL is softmax Q-learning. AdaptiveCapacity and Hybrid are the
capacity-limited actor-critic (their Adaptive: Capacity and Adaptive:
Capacity-Value models). RLWM is the Collins & Frank mixture they use as a
comparison. Equation numbers refer to that paper. The fixed smoothing rates
match the published code: cost and average reward both use 0.01.

``update`` applies the reward to the action drawn by the latest ``get_move``
on that same state. States and actions are 0-based indexes.

Session logs live in ``../Data`` relative to the notebook folder. Use
``load_session`` or ``load_sessions`` to read them. Those dicts are not
``Payload`` objects.
"""

from __future__ import annotations

from .adaptive_capacity import AdaptiveCapacity
from .compressed import CompressedPolicy
from .config import (
    BETA_MAX,
    BETA_MIN,
    CHOICE_ACTIONS,
    CHOICE_INDEX,
    COST_LEARNING_RATE,
    DATA_DIR,
    LOG_FLOOR,
    REWARD_LEARNING_RATE,
    _BETA_MAX,
    _BETA_MIN,
    _COST_LEARNING_RATE,
    _LOG_FLOOR,
    _REWARD_LEARNING_RATE,
)
from .fitting import (
    _policy_specs,
    _set_params,
    _state_probs,
    compare_policies,
    empirical_reward_table,
    fit_policy,
    model_recovery,
    score_nll,
    simulate_trials,
)
from .hybrid import Hybrid
from .loading import (
    choice_trials_from_sessions,
    load_session,
    load_sessions,
    to_df,
)
from .payload import Move, Payload
from .plotting import plot_model_recovery
from .policy import Policy
from .rlwm import RLWM
from .standard_rl import StandardRL
from .utils import (
    _clip_beta,
    _clip_params,
    _ln,
    _sample,
    _state_index,
    bic,
    softmax,
)

__all__ = [
    "AdaptiveCapacity",
    "BETA_MAX",
    "BETA_MIN",
    "CHOICE_ACTIONS",
    "CHOICE_INDEX",
    "COST_LEARNING_RATE",
    "CompressedPolicy",
    "DATA_DIR",
    "Hybrid",
    "LOG_FLOOR",
    "Move",
    "Payload",
    "Policy",
    "REWARD_LEARNING_RATE",
    "RLWM",
    "StandardRL",
    "_BETA_MAX",
    "_BETA_MIN",
    "_COST_LEARNING_RATE",
    "_LOG_FLOOR",
    "_REWARD_LEARNING_RATE",
    "_clip_beta",
    "_clip_params",
    "_ln",
    "_policy_specs",
    "_sample",
    "_set_params",
    "_state_index",
    "_state_probs",
    "bic",
    "choice_trials_from_sessions",
    "compare_policies",
    "empirical_reward_table",
    "fit_policy",
    "load_session",
    "load_sessions",
    "model_recovery",
    "plot_model_recovery",
    "score_nll",
    "simulate_trials",
    "softmax",
    "to_df",
]

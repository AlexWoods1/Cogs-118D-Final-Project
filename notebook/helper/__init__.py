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

from notebook.helper.adaptive_capacity import AdaptiveCapacity
from notebook.helper.compressed import CompressedPolicy
from notebook.helper.config import (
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
from notebook.helper.fitting import (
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
from notebook.helper.hybrid import Hybrid
from notebook.helper.loading import (
    choice_trials_from_sessions,
    load_session,
    load_sessions,
    to_df,
)
from notebook.helper.payload import Move, Payload
from notebook.helper.plotting import plot_model_recovery
from notebook.helper.policy import Policy
from notebook.helper.rlwm import RLWM
from notebook.helper.standard_rl import StandardRL
from notebook.helper.utils import (
    _clip_beta,
    _clip_params,
    _ln,
    _sample,
    _state_index,
    bic,
    change_in_bic,
    nll,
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
    "change_in_bic",
    "choice_trials_from_sessions",
    "compare_policies",
    "empirical_reward_table",
    "fit_policy",
    "load_session",
    "load_sessions",
    "model_recovery",
    "nll",
    "plot_model_recovery",
    "score_nll",
    "simulate_trials",
    "softmax",
    "to_df",
]

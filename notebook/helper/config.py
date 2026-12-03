"""Experiment constants for Lai & Gershman choice models.

Fixed smoothing rates match the published ``actor_critic_lik_rt.m`` code.
``beta`` is clipped to ``[BETA_MIN, BETA_MAX]``. Probabilities are floored at
``LOG_FLOOR`` before taking logs so NLL never sees an exact zero.
"""

from __future__ import annotations

from pathlib import Path

# Published fixed rates. Not free parameters.
COST_LEARNING_RATE = 0.01
REWARD_LEARNING_RATE = 0.01
BETA_MIN = 0.1
BETA_MAX = 30.0
LOG_FLOOR = 1e-12

# First-choice coding for maze-pilot BIC / NLL comparison.
CHOICE_ACTIONS: tuple[str, ...] = ("learned", "novel", "other")
CHOICE_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(CHOICE_ACTIONS)
}

_HELPER_DIR = Path(__file__).resolve().parent
_NOTEBOOK_DIR = _HELPER_DIR.parent
_PROJECT_ROOT = _NOTEBOOK_DIR.parent
DATA_DIR = _PROJECT_ROOT / "Data"

SESSION_META_KEYS = (
    "participantIndex",
    "participant_index",
    "seed",
    "phase",
    "completed",
    "clientSessionId",
    "score",
    "taskVersion",
    "task_version",
    "privacyAcknowledged",
)

# Backward-compatible private aliases used by tests.
_COST_LEARNING_RATE = COST_LEARNING_RATE
_REWARD_LEARNING_RATE = REWARD_LEARNING_RATE
_BETA_MIN = BETA_MIN
_BETA_MAX = BETA_MAX
_LOG_FLOOR = LOG_FLOOR

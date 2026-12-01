"""Trial design knobs for the flashed path-memory task.

Geometry and the three fixed routes stay in ``maze.py``. Narrative design
notes live in ``TRIAL_DESIGN.md``.
"""

from __future__ import annotations

from typing import Literal

type PathColor = Literal["green", "yellow", "red"]
type Stage = Literal["practice", "test"]

PATH_COLORS: tuple[PathColor, ...] = ("green", "yellow", "red")

# Practice and test each show every color this many times.
PRACTICE_REPEATS = 5
TEST_TRIALS_PER_PATH = 5

# How long the path stays lit before the board goes dark.
STUDY_MS = 4000
FLASH_MS = 3000

# Offline HTML embeds one schedule per learning-order permutation.
# The intake form selects one with TSN % COUNT.
PARTICIPANT_EXPORT_COUNT = 6


def practice_trial_count() -> int:
    """Return how many practice trials a session contains."""
    return PRACTICE_REPEATS * len(PATH_COLORS)


def test_trial_count() -> int:
    """Return how many test trials a session contains."""
    return TEST_TRIALS_PER_PATH * len(PATH_COLORS)


def session_trial_count() -> int:
    """Return the full practice-plus-test length."""
    return practice_trial_count() + test_trial_count()

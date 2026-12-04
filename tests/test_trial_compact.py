"""Compact ↔ expand round-trip for path-choice trials."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maze_pilot.path_choice import (  # noqa: E402
    compact_trial,
    expand_trial,
    expand_trials,
    session_score,
)


def test_expand_derives_choice_flags_and_points() -> None:
    compact = {
        "trial": 1,
        "trial_type": "conflict",
        "a_start": "5,3",
        "a_dirs": "RUURU",
        "b_start": "3,0",
        "b_dirs": "UUURRRRR",
        "target": "A",
        "choice": "B",
        "outcome": "reached",
        "actions": "PB@352 U@827 U@1140 U@1315 R@1541 R@1732 R@2037 R@2349 R@2706",
        "timestamp": "2026-12-03T20:09:35.871Z",
    }
    row = expand_trial(compact, participant="200178425", reward=10)
    assert row["a_len"] == 5
    assert row["b_len"] == 8
    assert row["a_complexity"] == 3
    assert row["b_complexity"] == 1
    assert row["shorter"] == "A"
    assert row["simpler"] == "B"
    assert row["chose_simpler"] is True
    assert row["chose_shorter"] is False
    assert row["exact"] is True
    assert row["points"] == 10
    assert row["user_dirs"] == "UUURRRRR"
    assert row["pick_rt"] == 352
    assert row["total_rt"] == 2706


def test_compact_drops_derived_fields() -> None:
    full = expand_trial(
        {
            "trial": 2,
            "trial_type": "random",
            "a_start": "0,3",
            "a_dirs": "DDDD",
            "b_start": "0,0",
            "b_dirs": "DDDDDRR",
            "target": "A",
            "choice": "A",
            "outcome": "reached",
            "actions": "PA@362 D@745 D@1057 D@1218 D@1343",
            "timestamp": "t",
            "undos": 0,
            "switches": 0,
        }
    )
    slim = compact_trial(full)
    assert "a_complexity" not in slim
    assert "points" not in slim
    assert "chose_simpler" not in slim
    assert slim["a_dirs"] == "DDDD"
    again = expand_trial(slim)
    assert again["exact"] is True
    assert again["chose_shorter"] is True


def test_expand_trials_accumulates_score() -> None:
    session = {
        "participant_index": "200000001",
        "config": {"reward": 10, "flashMs": 3000, "moveCost": 0},
        "trials": [
            {
                "trial": 1,
                "trial_type": "random",
                "a_start": "0,0",
                "a_dirs": "RR",
                "b_start": "1,0",
                "b_dirs": "DD",
                "target": "A",
                "choice": "A",
                "outcome": "reached",
                "actions": "PA@100 R@200 R@300",
                "timestamp": "t1",
            },
            {
                "trial": 2,
                "trial_type": "random",
                "a_start": "0,0",
                "a_dirs": "RR",
                "b_start": "1,0",
                "b_dirs": "DD",
                "target": "B",
                "choice": "B",
                "outcome": "gave-up",
                "actions": "PB@100",
                "timestamp": "t2",
            },
            "skip-me",
        ],
    }
    rows = expand_trials(session)
    assert len(rows) == 2
    assert rows[0]["flash_ms"] == 3000
    assert rows[0]["participant"] == "200000001"
    assert rows[0]["total_points"] == 10
    assert rows[1]["points"] == 0
    assert rows[1]["total_points"] == 10
    assert session_score(session) == 10.0
    assert expand_trials({"trials": "nope"}) == []
    assert expand_trials({"trials": None}) == []


def test_compact_keeps_nonzero_meta_and_round_trips() -> None:
    full = expand_trial(
        {
            "trial": 3,
            "trial_type": "conflict",
            "a_start": "0,0",
            "a_dirs": "RUR",
            "b_start": "1,0",
            "b_dirs": "DDDD",
            "target": "A",
            "choice": "A",
            "initial_choice": "B",
            "outcome": "reached",
            "actions": "PA@40 R@80 U@120 R@160",
            "timestamp": "t3",
            "undos": 1,
            "switches": 2,
            "invalid_presses": 0,
            "deadline_ms": 3500,
        }
    )
    slim = compact_trial(full)
    assert slim["initial_choice"] == "B"
    assert slim["undos"] == 1
    assert slim["switches"] == 2
    assert "invalid_presses" not in slim
    assert slim["deadline_ms"] == 3500
    again = expand_trial(slim, prior_points=5)
    assert again["exact"] is True
    assert again["chose_shorter"] is True
    assert again["total_points"] == 15.0
    # Already-expanded rows pass through unchanged.
    assert expand_trial(full)["points"] == full["points"]

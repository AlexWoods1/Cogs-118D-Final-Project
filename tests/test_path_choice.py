"""Tests for path-choice score helpers and cohort analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "Analysis"
for path in (ROOT, ANALYSIS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from path_choice_cohort import (  # noqa: E402
    session_score as cohort_session_score,
    summarize_participant,
    trial_rows,
)
from maze_pilot.path_choice import (  # noqa: E402
    choice_rates,
    expand_trial,
    is_path_choice_session,
    session_score,
    trial_points,
)


def _trial(**overrides: object) -> dict:
    row = {
        "participant": "200000001",
        "trial": 1,
        "trial_type": "conflict",
        "conflict": True,
        "a_complexity": 4,
        "b_complexity": 1,
        "a_len": 3,
        "b_len": 6,
        "choice": "B",
        "chose_simpler": True,
        "chose_shorter": False,
        "chose_target": True,
        "exact": True,
        "points": 10,
        "total_points": 10,
        "outcome": "reached",
    }
    row.update(overrides)
    return row


def _session(*, score: float | None = 20, trials: list[dict] | None = None) -> dict:
    payload = {
        "participantIndex": "200000001",
        "participant_index": "200000001",
        "seed": "path-choice-v1",
        "phase": "session",
        "completed": True,
        "taskVersion": "path-choice-v1",
        "trials": (
            trials
            if trials is not None
            else [
                _trial(trial=1, points=10, total_points=10),
                _trial(
                    trial=2,
                    points=10,
                    total_points=20,
                    exact=False,
                    chose_simpler=False,
                ),
            ]
        ),
        "moves": [],
        "privacyAcknowledged": True,
    }
    if score is not None:
        payload["score"] = score
    return payload


def test_is_path_choice_session_detects_version_and_fields() -> None:
    assert is_path_choice_session(_session())
    assert is_path_choice_session({"task_version": "path-choice-v1", "trials": []})
    assert is_path_choice_session({"trials": [_trial()]})
    assert is_path_choice_session(
        {"trials": [{"a_dirs": "RR", "b_dirs": "DD", "choice": "A"}]}
    )
    assert not is_path_choice_session(
        {"trials": [{"path": [[0, 5], [1, 5]], "routeChoice": "learned"}]}
    )
    assert not is_path_choice_session({"trials": "bad"})
    assert not is_path_choice_session({"trials": [None, "x"]})


def test_session_score_prefers_top_level_then_last_trial() -> None:
    assert session_score(_session(score=42)) == 42.0
    assert session_score(_session(score="15")) == 15.0
    bare = _session(score=None)
    bare.pop("score", None)
    assert session_score(bare) == 20.0
    assert session_score({"score": "", "trials": []}) == 0.0
    assert session_score({"score": {"bad": True}, "trials": []}) == 0.0
    assert session_score({"trials": []}) == 0.0
    assert (
        session_score(
            {
                "score": "",
                "trials": [
                    {
                        "a_complexity": 1,
                        "points": 1,
                        "chose_simpler": True,
                        "total_points": 9,
                    }
                ],
            }
        )
        == 9.0
    )


def test_trial_points_and_choice_rates() -> None:
    trials = [
        _trial(chose_simpler=True, chose_shorter=False, exact=True, points=10),
        _trial(chose_simpler=False, chose_shorter=True, exact=False, points=0),
        _trial(chose_simpler="", chose_shorter="", exact=True, points=5),
        _trial(
            chose_simpler="true",
            chose_shorter="1",
            chose_target="True",
            exact="true",
            points="7",
        ),
    ]
    assert trial_points(trials[0]) == 10.0
    assert trial_points(trials[3]) == 7.0
    assert trial_points({"points": {"x": 1}}) == 0.0
    compact = {
        "a_dirs": "RR",
        "b_dirs": "DDD",
        "choice": "A",
        "outcome": "reached",
        "actions": "PA@10 R@20 R@30",
        "target": "A",
    }
    assert trial_points(compact) == 10.0
    rates = choice_rates(trials)
    assert rates["chose_simpler"] == pytest.approx(2 / 3)
    assert rates["chose_shorter"] == pytest.approx(2 / 3)
    assert rates["chose_target"] == pytest.approx(1.0)
    assert rates["exact"] == pytest.approx(0.75)
    assert choice_rates([]) == {
        "chose_simpler": None,
        "chose_shorter": None,
        "chose_target": None,
        "exact": None,
    }


def test_expand_handles_ties_none_choice_and_move_cost() -> None:
    tied = expand_trial(
        {
            "trial": 1,
            "trial_type": "random",
            "a_dirs": "RR",
            "b_dirs": "DD",
            "target": "B",
            "choice": "none",
            "outcome": "gave-up",
            "actions": "",
        }
    )
    assert tied["shorter"] == "equal"
    assert tied["simpler"] == "equal"
    assert tied["chose_shorter"] == ""
    assert tied["chose_simpler"] == ""
    assert tied["chose_target"] == ""
    assert tied["exact"] is False
    assert tied["points"] == 0.0

    costly = expand_trial(
        {
            "trial": 2,
            "a_dirs": "RRR",
            "b_dirs": "D",
            "target": "A",
            "choice": "A",
            "outcome": "reached",
            "actions": "PA@5 R@10 R@15 R@20",
            "deadline_ms": 4000,
            "initial_choice": "B",
            "undos": 2,
            "switches": 1,
            "invalid_presses": 3,
        },
        reward=10,
        move_cost=1,
        prior_points=4,
    )
    assert costly["exact"] is True
    assert costly["points"] == 7.0
    assert costly["total_points"] == 11.0
    assert costly["deadline_ms"] == 4000
    assert costly["initial_choice"] == "B"
    assert costly["target_length"] == "longer"
    assert costly["pick_rt"] == 5
    assert costly["total_rt"] == 20
    assert (
        expand_trial({"a_dirs": "R", "choice": "A", "actions": "PA@x"})["pick_rt"] == ""
    )
    assert expand_trial({"a_dirs": "R", "choice": "A", "actions": ""})["total_rt"] == ""


def test_cohort_trial_rows_include_session_score() -> None:
    payload = _session(score=30)
    rows = trial_rows(payload, "sample.json")
    assert len(rows) == 2
    assert rows[0]["session_score"] == 30.0
    assert cohort_session_score(payload) == 30.0
    summary = summarize_participant(rows)
    assert summary["score"] == 30.0
    assert summary["n_trials"] == 2


def test_cohort_writes_csv(tmp_path: Path) -> None:
    log = tmp_path / "path-choice-log-path-choice-v1-200000001.json"
    log.write_text(json.dumps(_session(score=15)), encoding="utf-8")
    from path_choice_cohort import main

    out = tmp_path / "out"
    assert main(["--data-dir", str(tmp_path), "--out-dir", str(out)]) == 0
    cohort = (out / "path-choice-cohort.csv").read_text(encoding="utf-8")
    assert "score" in cohort
    assert "200000001" in cohort

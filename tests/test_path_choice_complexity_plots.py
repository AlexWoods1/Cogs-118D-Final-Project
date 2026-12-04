"""Tests for Analysis/path_choice_complexity_plots.py helpers and CLI."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "Analysis"
NOTEBOOK = ROOT / "notebook"
for path in (ROOT, ANALYSIS, NOTEBOOK):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import helper  # noqa: E402
from path_choice_complexity_plots import (  # noqa: E402
    _binomial_ci,
    _display_type,
    _mean_ci,
    _spread_overlaps,
    _type_order,
    main,
    newest_path_choice_log,
    trial_complexity_rows,
    write_csv,
)


def _compact_trial(
    *,
    trial: int = 1,
    trial_type: str = "conflict",
    a_dirs: str = "RUURU",
    b_dirs: str = "UUURRRRR",
    choice: str = "B",
    outcome: str = "reached",
    actions: str | None = None,
) -> dict:
    if actions is None:
        if choice == "B":
            actions = "PB@100 " + " ".join(
                f"{d}@{200 + 50 * i}" for i, d in enumerate(b_dirs)
            )
        elif choice == "A":
            actions = "PA@100 " + " ".join(
                f"{d}@{200 + 50 * i}" for i, d in enumerate(a_dirs)
            )
        else:
            actions = ""
    return {
        "trial": trial,
        "trial_type": trial_type,
        "a_start": "5,3",
        "a_dirs": a_dirs,
        "b_start": "3,0",
        "b_dirs": b_dirs,
        "target": "A",
        "choice": choice,
        "outcome": outcome,
        "actions": actions,
        "timestamp": "2026-12-03T20:00:00.000Z",
    }


def _session(
    *,
    participant: str = "200000099",
    score: float = 20,
    completed: bool = True,
    updated_at: str = "2026-12-03T21:00:00.000Z",
    trials: list[dict] | None = None,
) -> dict:
    return {
        "participantIndex": participant,
        "participant_index": participant,
        "taskVersion": "path-choice-v1",
        "completed": completed,
        "score": score,
        "updated_at": updated_at,
        "config": {"reward": 10, "flashMs": 2750, "moveCost": 0},
        "trials": (
            trials
            if trials is not None
            else [
                _compact_trial(trial=1, choice="B"),
                _compact_trial(
                    trial=2,
                    trial_type="random",
                    a_dirs="RR",
                    b_dirs="DDD",
                    choice="A",
                    actions="PA@50 R@100 R@150",
                ),
            ]
        ),
    }


def test_trial_complexity_rows_skips_none_and_empty() -> None:
    session = _session(
        trials=[
            _compact_trial(trial=1, choice="B"),
            _compact_trial(trial=2, choice="none", actions=""),
            _compact_trial(trial=3, a_dirs="", b_dirs="UU", choice="B"),
            _compact_trial(
                trial=4,
                trial_type="random",
                a_dirs="RR",
                b_dirs="DD",
                choice="A",
                actions="PA@10 R@20 R@30",
            ),
        ]
    )
    rows = trial_complexity_rows(session)
    assert [r["trial"] for r in rows] == [1, 4]
    first = rows[0]
    assert first["choice"] == "B"
    assert first["chosen_dirs"] == "UUURRRRR"
    assert first["unchosen_dirs"] == "RUURU"
    assert first["chosen_ego_nats"] == pytest.approx(
        helper.dirs_ego_complexity_nats("UUURRRRR")
    )
    assert first["unchosen_allo_nats"] == pytest.approx(
        helper.dirs_complexity_nats("RUURU")
    )
    assert first["chosen_len"] == 8
    assert first["unchosen_len"] == 5


def test_newest_path_choice_log_prefers_updated_at(tmp_path: Path) -> None:
    older = tmp_path / "path-choice-log-path-choice-v1-1.json"
    newer = tmp_path / "path-choice-log-path-choice-v1-2.json"
    incomplete = tmp_path / "path-choice-log-path-choice-v1-3.json"
    older.write_text(
        json.dumps(_session(participant="1", updated_at="2026-01-01T00:00:00Z")),
        encoding="utf-8",
    )
    newer.write_text(
        json.dumps(_session(participant="2", updated_at="2026-12-01T00:00:00Z")),
        encoding="utf-8",
    )
    incomplete.write_text(
        json.dumps(
            _session(
                participant="3",
                completed=False,
                updated_at="2026-12-31T00:00:00Z",
            )
        ),
        encoding="utf-8",
    )
    assert newest_path_choice_log(tmp_path) == newer


def test_newest_path_choice_log_errors_when_empty(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="No completed path-choice"):
        newest_path_choice_log(tmp_path)


def test_spread_overlaps_and_type_helpers() -> None:
    xs, ys = _spread_overlaps([1.0, 1.0, 2.0], [3.0, 3.0, 4.0], scale=0.1)
    assert math.isclose(xs[2], 2.0)
    assert math.isclose(ys[2], 4.0)
    assert not math.isclose(xs[0], xs[1]) or not math.isclose(ys[0], ys[1])
    assert _type_order("conflict") < _type_order("random") < _type_order("other")
    assert _display_type("conflict") == "Conflict"
    assert _display_type("random") == "Aligned"
    assert _display_type("weird") == "Weird"


def test_mean_ci_and_binomial_ci() -> None:
    assert _mean_ci([]) == (0.0, 0.0, 0.0)
    assert _mean_ci([4.0]) == (4.0, 0.0, 0.0)
    mean, lo, hi = _mean_ci([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert lo == hi
    assert lo > 0
    assert _binomial_ci(0, 0) == (0.0, 0.0)
    lo_pct, hi_pct = _binomial_ci(5, 10)
    assert 0.0 < lo_pct < 50.0 < hi_pct < 100.0


def test_write_csv_and_main_primary_figures(tmp_path: Path) -> None:
    write_csv([], tmp_path / "empty.csv")
    assert (tmp_path / "empty.csv").read_text(encoding="utf-8") == ""

    log = tmp_path / "path-choice-log-path-choice-v1-200000099.json"
    log.write_text(json.dumps(_session()), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["--log", str(log), "--out-dir", str(out)]) == 0
    stem = "path-choice-complexity-200000099"
    assert (out / f"{stem}.csv").exists()
    assert (out / f"{stem}-rates.png").exists()
    assert (out / f"{stem}-mean-complexity.png").exists()
    assert (out / f"{stem}-offered.png").exists()
    assert not (out / f"{stem}-complexity.png").exists()

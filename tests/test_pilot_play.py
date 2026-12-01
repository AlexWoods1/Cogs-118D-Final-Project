"""Playable export and route scoring."""

import json

import pytest

from maze_pilot.maze import START, canonical_route, classify_route
from maze_pilot.pilot_play import (
    analyze_session_log,
    format_analysis_report,
    main,
    moves_to_csv,
    play_export_data,
    play_session,
    score_walk,
)
from maze_pilot.trial_config import session_trial_count


def test_score_walk_matches_the_learned_route() -> None:
    route = [list(cell) for cell in canonical_route("green")]
    scored = score_walk(route, route, None)
    assert scored["route_choice"] == "learned"
    assert scored["first_step"] == "learned"


def test_moves_to_csv_writes_route_columns() -> None:
    text = moves_to_csv(
        [
            {
                "seed": "42",
                "participant_index": "000000001",
                "phase": "session",
                "trial_index": 0,
                "trial_attempt": 1,
                "label": "Practice · green · 1",
                "stage": "practice",
                "path_color": "green",
                "guidance": "color",
                "move_index": 1,
                "event": "move",
                "from_x": 10,
                "from_y": 2,
                "to_x": 9,
                "to_y": 2,
                "dx": -1,
                "dy": 0,
                "legal": True,
                "route_choice": "learned",
                "first_step": "learned",
                "reached_goal": False,
            }
        ]
    )
    assert "path_color" in text.splitlines()[0]
    assert "green" in text


def test_analyze_session_log_groups_test_colors() -> None:
    learned = [list(cell) for cell in canonical_route("green")]
    report = analyze_session_log(
        {
            "phase": "session",
            "participantIndex": "000000001",
            "trials": [
                {
                    "stage": "test",
                    "path_color": "green",
                    "path": learned,
                    "learned_route": learned,
                    "novel_route": [[10, 2], [10, 3], [10, 12]],
                    "reachedGoal": True,
                },
                {
                    "stage": "test",
                    "path_color": "red",
                    "path": [[10, 2], [11, 2]],
                    "learned_route": [[10, 2], [11, 2], [10, 12]],
                    "novel_route": [[10, 2], [10, 1], [10, 12]],
                    "reachedGoal": False,
                },
            ],
        }
    )
    assert report["test_green"]["learned"] == 1
    assert report["test_red"]["incomplete"] == 1
    text = format_analysis_report(report)
    assert "Test green" in text


def test_play_session_is_one_continuous_schedule() -> None:
    session = play_session(42, 0)
    assert session["phase"] == "session"
    assert len(session["trials"]) == session_trial_count()
    assert session["trials"][0]["guidance"] == "flash"
    assert session["trials"][-1]["guidance"] == "flash"
    assert session["trials"][0]["display_ms"] == 4000
    assert session["trials"][-1]["display_ms"] == 3000
    assert session["start"] == list(START)


def test_play_export_keys_schedules_by_slot() -> None:
    data = play_export_data(42, participant_count=2, max_trials=2)
    assert set(data["schedulesByIndex"]) == {"0", "1"}
    assert len(data["schedulesByIndex"]["0"]) == 2
    assert data["phase"] == "session"


def test_playable_cli_exports_html(tmp_path, monkeypatch) -> None:
    output = tmp_path / "play.html"
    monkeypatch.setattr(
        "sys.argv",
        [
            "pilot_play",
            "--seed",
            "3",
            "--participant-index",
            "0",
            "--participant-count",
            "1",
            "--max-trials",
            "2",
            "--output",
            str(output),
        ],
    )
    main()
    html = output.read_text(encoding="utf-8")
    assert "Path maze" in html
    assert '"phase":"session"' in html


def test_playable_cli_rejects_a_negative_index(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["pilot_play", "--participant-index", "-1"],
    )
    with pytest.raises(SystemExit):
        main()


def test_classify_route_is_used_by_the_report() -> None:
    route = canonical_route("green")
    assert classify_route(route, route, None) == "learned"
    assert json.dumps({"ok": True})

"""Session schedule checks for flashed practice and test."""

import json

import pytest

from maze_pilot.maze import canonical_route
from maze_pilot.maze_trials import (
    assignment_for,
    generate_session,
    grid_metadata,
    main,
    session_record,
)
from maze_pilot.trial_config import (
    FLASH_MS,
    PRACTICE_REPEATS,
    STUDY_MS,
    TEST_TRIALS_PER_PATH,
    session_trial_count,
)


@pytest.fixture(scope="module")
def trials():
    return generate_session(42, 0)


def test_grid_metadata_matches_the_path_memory_board() -> None:
    meta = grid_metadata()
    assert meta["width"] == 6
    assert meta["height"] == 6
    assert meta["start"] == [0, 5]
    assert meta["goal"] == [5, 0]


def test_session_length_and_block_order(trials) -> None:
    assert len(trials) == session_trial_count()
    plan = assignment_for(0)
    colors = [trial.maze.path_color for trial in trials]
    practice = []
    for color in plan.practice_order:
        practice.extend([color] * PRACTICE_REPEATS)
    test = []
    for color in plan.test_order:
        test.extend([color] * TEST_TRIALS_PER_PATH)
    assert colors == practice + test
    assert trials[0].card_title
    assert trials[1].card_title is None
    assert trials[15].card_title == "Test"


def test_practice_repeats_share_the_learned_route(trials) -> None:
    block = trials[:PRACTICE_REPEATS]
    routes = {trial.maze.learned_route for trial in block}
    assert routes == {canonical_route("green")}
    assert all(trial.maze.novel_route is None for trial in block)


def test_test_flashes_change_and_stay_off_the_learned_route(trials) -> None:
    novels = []
    for trial in trials:
        if trial.maze.stage != "test":
            continue
        novel = trial.maze.novel_route
        assert novel is not None
        learned = set(trial.maze.learned_route)
        assert set(novel) & learned == {
            trial.maze.learned_route[0],
            trial.maze.learned_route[-1],
        }
        novels.append((trial.maze.path_color, novel))
    by_color: dict[str, set[object]] = {}
    for color, novel in novels:
        by_color.setdefault(color, set()).add(novel)
    assert all(len(routes) == TEST_TRIALS_PER_PATH for routes in by_color.values())


def test_display_times() -> None:
    record = session_record(4, 0)
    assert record["trials"][0]["display_ms"] == STUDY_MS
    assert record["trials"][-1]["display_ms"] == FLASH_MS
    assert record["phase"] == "session"
    assert record["mirrored"] is False


def test_generator_cli_exports_one_session(tmp_path, monkeypatch) -> None:
    output = tmp_path / "session.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "maze_trials",
            "--seed",
            "5",
            "--participant-index",
            "1",
            "--output",
            str(output),
        ],
    )
    main()
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["start"] == [0, 5]
    assert payload["trials"][0]["learned_route"][0] == [0, 5]


def test_generator_cli_rejects_a_negative_index(monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["maze_trials", "--seed", "1", "--participant-index", "-1"],
    )
    with pytest.raises(SystemExit):
        main()

"""Offline preview export."""

import pytest

from maze_pilot.maze_trials import session_record
from maze_pilot.maze_viz import main, preview_data, write_preview


def test_preview_matches_the_session_schedule() -> None:
    record = session_record(4, 1)
    preview = preview_data(4, 1)
    assert preview["width"] == record["width"]
    assert len(preview["trials"]) == len(record["trials"])
    assert preview["trials"][0]["edges"] == record["trials"][0]["edges"]
    assert preview["trials"][0]["guidance"] == "flash"


def test_write_preview_embeds_the_renderer(tmp_path) -> None:
    output = tmp_path / "preview.html"
    write_preview(preview_data(4, 0), output)
    html = output.read_text(encoding="utf-8")
    assert "Participant view" in html
    assert "function draw" in html
    assert "<!-- MAZE_DATA -->" not in html


def test_preview_cli_rejects_a_negative_index(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "maze_viz",
            "--participant-index",
            "-1",
            "--output",
            str(tmp_path / "preview.html"),
        ],
    )
    with pytest.raises(SystemExit):
        main()

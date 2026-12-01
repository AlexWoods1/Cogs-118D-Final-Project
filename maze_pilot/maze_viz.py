"""Offline preview of one green/red session.

The participant panel matches the playable page. The answer panel outlines the
learned route and, on test trials, the novel route.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from maze_pilot.maze_trials import generate_session, grid_metadata, trial_record
from maze_pilot.offline_html import write_offline_html
from maze_pilot.session_cli import (
    add_output_arg,
    add_seed_participant_args,
    reject_negative_participant_index,
)


def preview_data(seed: int, participant_index: int) -> dict[str, object]:
    """Build the preview payload for one participant slot."""
    trials = [
        trial_record(trial) for trial in generate_session(seed, participant_index)
    ]
    return {
        "seed": str(seed),
        "participantIndex": str(participant_index),
        **grid_metadata(),
        "trials": trials,
    }


def write_preview(data: dict[str, object], output: Path) -> None:
    """Embed the preview data and renderer in one HTML file."""
    source = Path(__file__).parent
    write_offline_html(
        template_path=source / "maze_viz.html",
        script_path=source / "maze_viz.js",
        data=data,
        output=output,
        data_marker="<!-- MAZE_DATA -->",
        script_marker="<!-- MAZE_SCRIPT -->",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview one green/red maze session.")
    add_seed_participant_args(parser)
    add_output_arg(parser, default=Path("build/maze-preview.html"))
    args = parser.parse_args()
    reject_negative_participant_index(parser, args)
    return args


def main() -> None:
    """Write the offline preview."""
    args = _parse_args()
    write_preview(preview_data(args.seed, args.participant_index), args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

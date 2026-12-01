"""Playable green/red maze sessions and log scoring.

The export embeds one schedule per counterbalance slot. The page selects a
slot with Participant TSN modulo the number of embedded schedules.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict, cast

from maze_pilot.maze import (
    GOAL,
    HEIGHT,
    START,
    WIDTH,
    Cell,
    classify_first_step,
    classify_route,
)
from maze_pilot.maze_trials import session_record
from maze_pilot.offline_html import write_offline_html
from maze_pilot.session_cli import (
    add_output_arg,
    add_seed_participant_args,
    reject_negative_participant_index,
)
from maze_pilot.trial_config import PARTICIPANT_EXPORT_COUNT

type RouteChoice = str
type FirstStep = str | None


class PlayData(TypedDict):
    """JSON embedded in the offline participant page."""

    seed: str
    participantIndex: str
    phase: str
    width: int
    height: int
    start: list[int]
    goal: list[int]
    trials: list[dict[str, object]]
    schedulesByIndex: dict[str, list[dict[str, object]]]


_CSV_FIELDS = (
    "seed",
    "participant_index",
    "phase",
    "trial_index",
    "trial_attempt",
    "label",
    "stage",
    "path_color",
    "guidance",
    "move_index",
    "event",
    "from_x",
    "from_y",
    "to_x",
    "to_y",
    "dx",
    "dy",
    "legal",
    "route_choice",
    "first_step",
    "reached_goal",
)


def score_walk(
    path: Sequence[Sequence[int]],
    learned_route: Sequence[Sequence[int]],
    novel_route: Sequence[Sequence[int]] | None,
) -> dict[str, object]:
    """Score one walked path against the trial's routes."""
    walked = tuple((int(cell[0]), int(cell[1])) for cell in path)
    learned = tuple((int(cell[0]), int(cell[1])) for cell in learned_route)
    novel = (
        None
        if novel_route is None
        else tuple((int(cell[0]), int(cell[1])) for cell in novel_route)
    )
    return {
        "route_choice": classify_route(walked, learned, novel),
        "first_step": classify_first_step(walked, learned, novel),
    }


def moves_to_csv(rows: Sequence[Mapping[str, object]]) -> str:
    """Write one CSV row per attempted move."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=_CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({field: row.get(field, "") for field in _CSV_FIELDS})
    return buffer.getvalue()


def _choice_counts(trials: Sequence[Mapping[str, object]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for trial in trials:
        choice = trial.get("routeChoice") or trial.get("route_choice") or "incomplete"
        counts[str(choice)] += 1
    return dict(counts)


def analyze_session_log(payload: Mapping[str, object]) -> dict[str, object]:
    """Summarize route choices by stage and path color."""
    raw_trials = payload.get("trials")
    trials = raw_trials if isinstance(raw_trials, list) else []
    scored: list[dict[str, object]] = []
    for trial in trials:
        if not isinstance(trial, Mapping):
            continue
        path = trial.get("path")
        learned = trial.get("learned_route")
        if not isinstance(path, list) or not isinstance(learned, list):
            scored.append(dict(trial))
            continue
        novel = trial.get("novel_route")
        novel_cells = novel if isinstance(novel, list) else None
        row = dict(trial)
        row.update(
            score_walk(
                cast(Sequence[Sequence[int]], path),
                cast(Sequence[Sequence[int]], learned),
                cast(Sequence[Sequence[int]] | None, novel_cells),
            )
        )
        scored.append(row)

    def subset(stage: str, color: str | None = None) -> list[Mapping[str, object]]:
        rows = [row for row in scored if row.get("stage") == stage]
        if color is None:
            return rows
        return [row for row in rows if row.get("path_color") == color]

    return {
        "phase": payload.get("phase"),
        "participant_index": payload.get("participantIndex")
        or payload.get("participant_index"),
        "n_trials": len(scored),
        "practice": _choice_counts(subset("practice")),
        "test": _choice_counts(subset("test")),
        "test_green": _choice_counts(subset("test", "green")),
        "test_red": _choice_counts(subset("test", "red")),
    }


def format_analysis_report(report: Mapping[str, object]) -> str:
    """Render a short text report for a saved play log."""
    lines = [
        f"Phase {report.get('phase')} · Participant {report.get('participant_index')}",
        f"Trials {report.get('n_trials')}",
        f"Practice {report.get('practice')}",
        f"Test {report.get('test')}",
        f"Test green {report.get('test_green')}",
        f"Test red {report.get('test_red')}",
        "",
    ]
    return "\n".join(lines)


def play_session(seed: int, participant_index: int) -> PlayData:
    """Assemble the playable schedule for one counterbalance slot."""
    record = session_record(seed, participant_index)
    trials = cast(list[dict[str, object]], record["trials"])
    return {
        "seed": str(seed),
        "participantIndex": str(participant_index),
        "phase": "session",
        "width": WIDTH,
        "height": HEIGHT,
        "start": [START[0], START[1]],
        "goal": [GOAL[0], GOAL[1]],
        "trials": trials,
        "schedulesByIndex": {str(participant_index): trials},
    }


def play_export_data(
    seed: int,
    *,
    participant_count: int = PARTICIPANT_EXPORT_COUNT,
    max_trials: int | None = None,
) -> PlayData:
    """Embed schedules for slots ``0 .. participant_count-1``."""
    if participant_count <= 0:
        raise ValueError("participant_count must be positive")
    schedules: dict[str, list[dict[str, object]]] = {}
    for index in range(participant_count):
        trials = play_session(seed, index)["trials"]
        if max_trials is not None:
            trials = trials[:max_trials]
        schedules[str(index)] = trials
    return {
        "seed": str(seed),
        "participantIndex": "",
        "phase": "session",
        "width": WIDTH,
        "height": HEIGHT,
        "start": [START[0], START[1]],
        "goal": [GOAL[0], GOAL[1]],
        "trials": [],
        "schedulesByIndex": schedules,
    }


def write_playable(data: PlayData, output: Path) -> None:
    """Embed session data and the participant client in one HTML file."""
    source = Path(__file__).parent
    write_offline_html(
        template_path=source / "pilot_play.html",
        script_path=source / "pilot_play.js",
        data=data,
        output=output,
        data_marker="<!-- SESSION_DATA -->",
        script_marker="<!-- PLAY_SCRIPT -->",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export or analyze an offline green/red maze session."
    )
    add_seed_participant_args(parser)
    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="Optional cap on exported trials.",
    )
    parser.add_argument(
        "--participant-count",
        type=int,
        default=PARTICIPANT_EXPORT_COUNT,
        help=(
            "Embed schedules for slots 0 .. N-1 "
            f"(default {PARTICIPANT_EXPORT_COUNT})."
        ),
    )
    parser.add_argument(
        "--analyze",
        type=Path,
        default=None,
        help="Analyze a downloaded JSON play log instead of exporting HTML.",
    )
    add_output_arg(parser, default=Path("build/maze-pilot.html"))
    args = parser.parse_args()
    reject_negative_participant_index(parser, args)
    if args.max_trials is not None and args.max_trials <= 0:
        parser.error("--max-trials must be positive")
    if args.participant_count is not None and args.participant_count <= 0:
        parser.error("--participant-count must be positive")
    return args


def main() -> None:
    """Export a playable session or print an analysis report for a saved log."""
    args = _parse_args()
    if args.analyze is not None:
        payload = json.loads(args.analyze.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise SystemExit("Play log must be a JSON object")
        print(format_analysis_report(analyze_session_log(payload)), end="")
        return
    session = play_export_data(
        args.seed,
        participant_count=args.participant_count,
        max_trials=args.max_trials,
    )
    write_playable(session, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

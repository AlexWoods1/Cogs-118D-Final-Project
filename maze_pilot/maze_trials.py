"""Seeded flashed-path session schedules.

One session studies green, yellow, and red five times each, then tests each
color five times. ``participant_index % 6`` picks the learning order.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from random import Random
from typing import Literal

from maze_pilot.maze import (
    GOAL,
    HEIGHT,
    START,
    WIDTH,
    Cell,
    Maze,
    PathColor,
    practice_maze,
    test_maze,
)
from maze_pilot.session_cli import (
    add_output_arg,
    add_seed_participant_args,
    reject_negative_participant_index,
)
from maze_pilot.trial_config import (
    FLASH_MS,
    PARTICIPANT_EXPORT_COUNT,
    PATH_COLORS,
    PRACTICE_REPEATS,
    STUDY_MS,
    TEST_TRIALS_PER_PATH,
)

_ORDERS = tuple(permutations(PATH_COLORS))

type Stage = Literal["practice", "test"]
type Guidance = Literal["flash"]


@dataclass(frozen=True)
class Assignment:
    """Learning and test color order for one participant slot."""

    practice_order: tuple[PathColor, ...]
    test_order: tuple[PathColor, ...]


@dataclass(frozen=True)
class Trial:
    """One maze plus the card shown before it, if this trial opens a block."""

    maze: Maze
    label: str
    card_title: str | None = None
    card_body: str | None = None

    @property
    def guidance(self) -> Guidance:
        return "flash"


def assignment_for(participant_index: int) -> Assignment:
    """Map a nonnegative index onto a learning order and a different test order."""
    if participant_index < 0:
        raise ValueError("participant_index must be nonnegative")
    slot = participant_index % PARTICIPANT_EXPORT_COUNT
    return Assignment(_ORDERS[slot], _ORDERS[(slot + 3) % len(_ORDERS)])


def _session_rng(seed: int, participant_index: int) -> Random:
    """Create the random stream for one participant's test mazes."""
    if participant_index < 0:
        raise ValueError("participant_index must be nonnegative")
    return Random(f"{seed}:{participant_index}:session")


def _practice_card(color: PathColor) -> tuple[str, str]:
    name = color.capitalize()
    return (
        f"Practice: {name} path",
        f"The {color} path will flash, then disappear. Walk it from the start to the finish.",
    )


def _test_card() -> tuple[str, str]:
    return (
        "Test",
        "Two routes will flash together: the path you learned, and a new blue one. "
        "When the board goes dark, follow either route to the finish.",
    )


def _block(
    stage: Stage,
    color: PathColor,
    count: int,
    *,
    rng: Random | None,
    reserved: set[tuple[Cell, ...]],
    card: tuple[str, str] | None,
) -> list[Trial]:
    trials: list[Trial] = []
    for number in range(1, count + 1):
        if stage == "practice":
            maze = practice_maze(color)
        else:
            if rng is None:
                raise ValueError("Test trials need a random stream")
            maze = test_maze(color, rng=rng, reserved_extra=reserved)
        title, body = (None, None) if number > 1 or card is None else card
        label = f"{stage.capitalize()} · {color} · {number}"
        trials.append(Trial(maze, label, title, body))
    return trials


def generate_session(seed: int, participant_index: int) -> tuple[Trial, ...]:
    """Build the practice and test trials for one participant slot."""
    plan = assignment_for(participant_index)
    rng = _session_rng(seed, participant_index)
    reserved: dict[PathColor, set[tuple[Cell, ...]]] = {
        color: set() for color in PATH_COLORS
    }
    trials: list[Trial] = []
    for color in plan.practice_order:
        trials.extend(
            _block(
                "practice",
                color,
                PRACTICE_REPEATS,
                rng=None,
                reserved=reserved[color],
                card=_practice_card(color),
            )
        )
    for index, color in enumerate(plan.test_order):
        trials.extend(
            _block(
                "test",
                color,
                TEST_TRIALS_PER_PATH,
                rng=rng,
                reserved=reserved[color],
                card=_test_card() if index == 0 else None,
            )
        )
    return tuple(trials)


def _cell(cell: Cell) -> list[int]:
    return [cell[0], cell[1]]


def _route(route: Sequence[Cell] | None) -> list[list[int]] | None:
    if route is None:
        return None
    return [_cell(cell) for cell in route]


def _edges(edges: frozenset[Edge]) -> list[list[list[int]]]:
    return sorted(([_cell(first), _cell(second)] for first, second in edges))


def trial_record(trial: Trial) -> dict[str, object]:
    """Serialize one trial for JSON, preview, and the playable page."""
    maze = trial.maze
    return {
        "label": trial.label,
        "stage": maze.stage,
        "path_color": maze.path_color,
        "mirrored": maze.mirrored,
        "guidance": trial.guidance,
        "card_title": trial.card_title,
        "card_body": trial.card_body,
        "learned_route": _route(maze.learned_route),
        "novel_route": _route(maze.novel_route),
        "edges": _edges(maze.open_edges),
        "display_ms": STUDY_MS if maze.stage == "practice" else FLASH_MS,
    }


def grid_metadata() -> dict[str, object]:
    """Return the grid constants shared by every session."""
    return {
        "width": WIDTH,
        "height": HEIGHT,
        "start": _cell(START),
        "goal": _cell(GOAL),
    }


def session_record(seed: int, participant_index: int) -> dict[str, object]:
    """Build the JSON payload for one participant session."""
    plan = assignment_for(participant_index)
    trials = generate_session(seed, participant_index)
    return {
        "seed": seed,
        "participant_index": participant_index,
        "phase": "session",
        "mirrored": False,
        "practice_order": list(plan.practice_order),
        "test_order": list(plan.test_order),
        **grid_metadata(),
        "trials": [trial_record(trial) for trial in trials],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Emit a green/red maze session as JSON."
    )
    add_seed_participant_args(parser)
    add_output_arg(parser, default=Path("-"))
    args = parser.parse_args()
    reject_negative_participant_index(parser, args)
    return args


def main() -> None:
    """Print one session schedule."""
    args = _parse_args()
    payload = session_record(args.seed, args.participant_index)
    text = json.dumps(payload, indent=2)
    if str(args.output) == "-":
        print(text)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()

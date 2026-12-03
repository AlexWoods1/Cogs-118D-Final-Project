"""Session log loading and DataFrame helpers."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from . import config as _config
from .config import CHOICE_INDEX, SESSION_META_KEYS

_DELTA_TO_DIR: dict[tuple[int, int], str] = {
    (0, -1): "U",
    (1, 0): "R",
    (0, 1): "D",
    (-1, 0): "L",
}
_DIR_TO_DELTA: dict[str, tuple[int, int]] = {
    letter: delta for delta, letter in _DELTA_TO_DIR.items()
}
# Clockwise heading index for egocentric re-encoding.
_DIR_HEADING: dict[str, int] = {"U": 0, "R": 1, "D": 2, "L": 3}
_HEADING_TO_EGO: dict[int, str] = {0: "F", 1: "R", 2: "B", 3: "L"}


def _parse_cells(
    cells: Sequence[Sequence[int]] | str | None,
) -> list[list[int]] | None:
    """Normalize a cell path from a list or a ``to_df`` JSON string."""
    if cells is None:
        return None
    if isinstance(cells, str):
        text = cells.strip()
        if not text or text.lower() == "nan":
            return None
        parsed = json.loads(text)
        if parsed is None:
            return None
        if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes)):
            raise TypeError("path JSON must decode to a list of cells")
        cells = parsed
    if not isinstance(cells, Sequence) or isinstance(cells, (str, bytes)):
        raise TypeError("path must be a list of cells or a JSON string")
    return [[int(cell[0]), int(cell[1])] for cell in cells]


def dirs_from_path(cells: Sequence[Sequence[int]] | str | None) -> str:
    """Encode a cell sequence as U/R/D/L letters (e.g. ``RRUUURRRUU``).

    ``cells`` is the walked route: ``[[x0, y0], [x1, y1], ...]``, or the same
    value as a JSON string from ``to_df``. Each step must be an orthogonal
    neighbor. An empty or single-cell path returns ``\"\"``.
    """
    parsed = _parse_cells(cells)
    if not parsed:
        return ""
    letters: list[str] = []
    for prev, nxt in zip(parsed, parsed[1:]):
        dx = int(nxt[0]) - int(prev[0])
        dy = int(nxt[1]) - int(prev[1])
        try:
            letters.append(_DELTA_TO_DIR[(dx, dy)])
        except KeyError as exc:
            raise ValueError(
                f"non-orthogonal step {tuple(prev)} -> {tuple(nxt)}"
            ) from exc
    return "".join(letters)


def dirs_from_moves(moves: Sequence[Mapping[str, Any]] | None) -> str:
    """Encode logged move rows as U/R/D/L using each row's ``dx`` / ``dy``.

    Skips rows without both deltas (timeouts, restarts, etc.).
    """
    if not moves:
        return ""
    letters: list[str] = []
    for row in moves:
        if "dx" not in row or "dy" not in row:
            continue
        key = (int(row["dx"]), int(row["dy"]))
        try:
            letters.append(_DELTA_TO_DIR[key])
        except KeyError as exc:
            raise ValueError(f"unsupported move delta {key}") from exc
    return "".join(letters)


def dirs_from_trial(trial: Mapping[str, Any]) -> str:
    """Return the U/R/D/L string for one trial's walked ``path``."""
    path = trial.get("path")
    if path is None:
        return ""
    if not isinstance(path, Sequence) or isinstance(path, (str, bytes)):
        raise TypeError("trial path must be a list of cells")
    return dirs_from_path(path)


def _actions_from_cells(
    cells: Sequence[Sequence[int]],
) -> list[tuple[int, int]]:
    actions: list[tuple[int, int]] = []
    for prev, nxt in zip(cells, cells[1:]):
        dx = int(nxt[0]) - int(prev[0])
        dy = int(nxt[1]) - int(prev[1])
        if (dx, dy) not in _DELTA_TO_DIR:
            raise ValueError(f"non-orthogonal step {tuple(prev)} -> {tuple(nxt)}")
        actions.append((dx, dy))
    return actions


def _actions_from_dirs(dirs: str) -> list[tuple[int, int]]:
    actions: list[tuple[int, int]] = []
    for letter in dirs:
        try:
            actions.append(_DIR_TO_DELTA[letter])
        except KeyError as exc:
            raise ValueError(f"unknown direction {letter!r}") from exc
    return actions


def _complexity_from_labels(labels: Sequence[object]) -> float:
    """C^π = sum_s p(s) log(p(a|s)/p(a)) for a deterministic path (nats).

    With uniform p(s) this equals the action-marginal entropy H(A).
    """
    steps = len(labels)
    if steps == 0:
        return 0.0
    counts = Counter(labels)
    marginal = {label: count / steps for label, count in counts.items()}
    # p(a|s)=1 and p(s)=1/T, so each term is -log p(a).
    return sum((1.0 / steps) * (-math.log(marginal[label])) for label in labels)


def _turns_from_actions(actions: Sequence[tuple[int, int]]) -> int:
    """Count direction changes along an action sequence."""
    if len(actions) < 2:
        return 0
    return sum(1 for prev, nxt in zip(actions, actions[1:]) if prev != nxt)


def ego_from_dirs(dirs: str | None) -> str:
    """Re-encode allocentric U/R/D/L as egocentric F/L/R/B.

    The first step sets the heading and is coded ``F``. Later steps are
    forward / left / right / about-face relative to the current heading.
    """
    if not dirs:
        return ""
    try:
        heading = _DIR_HEADING[dirs[0]]
    except KeyError as exc:
        raise ValueError(f"unknown direction {dirs[0]!r}") from exc
    letters = ["F"]
    for letter in dirs[1:]:
        try:
            nxt = _DIR_HEADING[letter]
        except KeyError as exc:
            raise ValueError(f"unknown direction {letter!r}") from exc
        letters.append(_HEADING_TO_EGO[(nxt - heading) % 4])
        heading = nxt
    return "".join(letters)


def ego_from_path(cells: Sequence[Sequence[int]] | str | None) -> str:
    """Egocentric F/L/R/B encoding of a cell path (list or JSON string)."""
    return ego_from_dirs(dirs_from_path(cells))


def ego_from_trial(trial: Mapping[str, Any]) -> str:
    """Egocentric F/L/R/B encoding of one trial's walked ``path``.

    Pass one trial dict (for example ``session[\"trials\"][0]``), not a
    DataFrame column. For ``to_df`` rows use ``ego_from_path(row[\"path\"])``.
    """
    return ego_from_dirs(dirs_from_trial(trial))


def path_turns(cells: Sequence[Sequence[int]] | str | None) -> int:
    """Allocentric turn count: world-direction changes.

    Matches the designed manipulation: green=1, yellow=3, red=7.
    """
    parsed = _parse_cells(cells)
    if not parsed or len(parsed) < 3:
        return 0
    return _turns_from_actions(_actions_from_cells(parsed))


def dirs_turns(dirs: str | None) -> int:
    """Allocentric turn count for a U/R/D/L string."""
    if not dirs or len(dirs) < 2:
        return 0
    return _turns_from_actions(_actions_from_dirs(dirs))


def ego_turns(ego: str | None) -> int:
    """Egocentric turn count: non-forward body turns (L/R/B)."""
    if not ego:
        return 0
    return sum(1 for letter in ego if letter != "F")


def path_ego_turns(cells: Sequence[Sequence[int]] | str | None) -> int:
    """Egocentric turn count for a cell path (list or JSON string)."""
    return ego_turns(ego_from_path(cells))


def dirs_ego_turns(dirs: str | None) -> int:
    """Egocentric turn count for a U/R/D/L string."""
    return ego_turns(ego_from_dirs(dirs))


def path_complexity_nats(cells: Sequence[Sequence[int]] | str | None) -> float:
    """Allocentric action-marginal C^pi of a cell path, in nats.

    Every 5U+5R route yields ``ln 2``. Prefer ``path_ego_complexity_nats``
    or ``path_turns`` to separate green/yellow/red.
    """
    parsed = _parse_cells(cells)
    if not parsed or len(parsed) < 2:
        return 0.0
    return _complexity_from_labels(_actions_from_cells(parsed))


def dirs_complexity_nats(dirs: str | None) -> float:
    """Allocentric action-marginal C^pi of a U/R/D/L string, in nats."""
    if not dirs:
        return 0.0
    return _complexity_from_labels(_actions_from_dirs(dirs))


def ego_complexity_nats(ego: str | None) -> float:
    """Egocentric action-marginal C^pi over F/L/R/B, in nats."""
    if not ego:
        return 0.0
    return _complexity_from_labels(list(ego))


def path_ego_complexity_nats(cells: Sequence[Sequence[int]] | str | None) -> float:
    """Egocentric C^pi for a cell path (list or JSON string), in nats."""
    return ego_complexity_nats(ego_from_path(cells))


def dirs_ego_complexity_nats(dirs: str | None) -> float:
    """Egocentric C^pi for a U/R/D/L string, in nats."""
    return ego_complexity_nats(ego_from_dirs(dirs))


def load_session(path: str | Path) -> dict[str, Any]:
    """Load one maze-pilot session JSON into a dict.

    Paths may be absolute, relative to the process cwd, or a bare filename
    under ``DATA_DIR`` (for example ``maze-pilot-log-42-<TSN>.json``).

    Returns:
        Session fields such as ``participantIndex``, ``seed``, ``phase``,
        ``trials``, and ``moves``.
    """
    resolved = Path(path)
    if not resolved.is_file():
        candidate = _config.DATA_DIR / resolved.name
        if candidate.is_file():
            resolved = candidate
    if not resolved.is_file():
        raise FileNotFoundError(f"session log not found: {path}")
    with resolved.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"session log must be a JSON object: {resolved}")
    return data


def is_path_maze_session(session: Mapping[str, Any]) -> bool:
    """Return True when the session uses the green/red 6x6 path-memory maze.

    Rejects older beacon-task logs (larger grid, start not ``[0, 5]``) and
    path-choice-v1 logs (``a_complexity`` / ``points`` trial rows).
    """
    if is_path_choice_session(session):
        return False
    trials = session.get("trials")
    if not isinstance(trials, Sequence) or isinstance(trials, (str, bytes)):
        return False
    for trial in trials:
        if not isinstance(trial, Mapping):
            continue
        path = trial.get("path") or trial.get("learned_route")
        if not isinstance(path, Sequence) or isinstance(path, (str, bytes)):
            continue
        if len(path) < 2:
            continue
        try:
            cells = [(int(cell[0]), int(cell[1])) for cell in path]
        except TypeError, ValueError, IndexError:
            return False
        if cells[0] != (0, 5):
            return False
        if any(not (0 <= x < 6 and 0 <= y < 6) for x, y in cells):
            return False
        return True
    return False


def is_path_choice_session(session: Mapping[str, Any]) -> bool:
    """Return True for the path-choice task (score / conflict / two routes)."""
    version = session.get("taskVersion") or session.get("task_version")
    if version == "path-choice-v1":
        return True
    trials = session.get("trials")
    if not isinstance(trials, Sequence) or isinstance(trials, (str, bytes)):
        return False
    for trial in trials:
        if isinstance(trial, Mapping) and "a_complexity" in trial and "points" in trial:
            return True
    return False


def session_score(session: Mapping[str, Any]) -> float:
    """Return path-choice session score (top-level or last ``total_points``)."""
    raw = session.get("score")
    if raw is not None and raw != "":
        try:
            return float(raw)
        except TypeError, ValueError:
            pass
    trials = session.get("trials")
    if isinstance(trials, Sequence) and not isinstance(trials, (str, bytes)):
        for trial in reversed(list(trials)):
            if isinstance(trial, Mapping) and trial.get("total_points") is not None:
                try:
                    return float(trial["total_points"])
                except TypeError, ValueError:
                    break
    return 0.0


def load_sessions(
    data_dir: str | Path | None = None,
    *,
    pattern: str = "maze-pilot-log-*.json",
    path_maze_only: bool = True,
    path_choice_only: bool = False,
) -> list[dict[str, Any]]:
    """Load every matching session log under ``data_dir``.

    ``data_dir`` defaults to ``DATA_DIR``. Files are sorted by path so the
    order is stable across runs. By default, beacon-task / non-6x6 logs are
    skipped (``path_maze_only=True``). Pass ``path_choice_only=True`` (and
    usually ``pattern="path-choice-log-*.json"``) for the path-choice task.
    """
    root = _config.DATA_DIR if data_dir is None else Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"data directory not found: {root}")
    sessions = [load_session(path) for path in sorted(root.glob(pattern))]
    if path_choice_only:
        sessions = [session for session in sessions if is_path_choice_session(session)]
    elif path_maze_only:
        sessions = [session for session in sessions if is_path_maze_session(session)]
    return sessions


def _as_session_list(
    sessions: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Normalize one session or a sequence of sessions to a list."""
    if isinstance(sessions, Mapping):
        return [sessions]
    return list(sessions)


def _session_meta(session: Mapping[str, Any]) -> dict[str, Any]:
    """Copy top-level session fields used to tag every row."""
    meta: dict[str, Any] = {}
    for key in SESSION_META_KEYS:
        if key in session and session[key] is not None:
            meta[key] = session[key]
    participant = meta.get("participantIndex") or meta.get("participant_index")
    if participant is not None:
        meta["participantIndex"] = str(participant)
        meta["participant_index"] = str(participant)
    if "seed" in meta:
        meta["seed"] = str(meta["seed"])
    return meta


def _flatten_row(row: Mapping[str, Any], meta: Mapping[str, Any]) -> dict[str, Any]:
    """Build one DataFrame row. Nested values become JSON strings."""
    flat = dict(meta)
    for key, value in row.items():
        if isinstance(value, (list, dict)):
            flat[key] = json.dumps(value, separators=(",", ":"))
        else:
            flat[key] = value
    return flat


def to_df(
    sessions: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    table: Literal["moves", "trials"] = "moves",
):
    """Build a pandas DataFrame from session ``moves`` or ``trials``.

    Pass one session dict or a list from ``load_sessions``. Session-level
    fields (participant, seed, phase) are copied onto every row when the row
    does not already set them. Nested values such as trial ``path`` are stored
    as JSON strings so the frame stays rectangular.

    Args:
        sessions: One session payload or a sequence of them.
        table: ``\"moves\"`` for step-level rows, ``\"trials\"`` for one row
            per trial attempt.

    Returns:
        A ``pandas.DataFrame``. Empty input yields an empty frame.
    """
    import pandas as pd

    if table not in ("moves", "trials"):
        raise ValueError("table must be 'moves' or 'trials'")

    rows: list[dict[str, Any]] = []
    for session in _as_session_list(sessions):
        if not isinstance(session, Mapping):
            raise TypeError("each session must be a mapping")
        records = session.get(table, [])
        if records is None:
            records = []
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise TypeError(f"session[{table!r}] must be a list")
        meta = _session_meta(session)
        for record in records:
            if not isinstance(record, Mapping):
                raise TypeError(f"each {table[:-1]} record must be a mapping")
            rows.append(_flatten_row(record, meta))
    return pd.DataFrame(rows)


def choice_trials_from_sessions(
    sessions: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    state_key: str = "path_color",
) -> tuple[list[tuple[int, int, float]], list[str]]:
    """Convert logged test route choices into ``(state, action, reward)`` trials.

    Practice trials are skipped. Test choices are the route taken after the flash.
    ``mixed`` maps to ``other``. ``incomplete`` and unknown choices are skipped.
    ``state_key`` selects the discrete state (default ``path_color``). Reward is
    ``1`` when the committed route is the learned route, else ``0``.

    Returns:
        ``(trials, state_labels)`` where ``action`` indexes ``CHOICE_ACTIONS``
        and ``state`` indexes ``state_labels``.
    """
    labels: list[str] = []
    label_index: dict[str, int] = {}
    trials: list[tuple[int, int, float]] = []

    for session in _as_session_list(sessions):
        for trial in session.get("trials") or []:
            if not isinstance(trial, Mapping):
                continue
            if trial.get("stage") not in (None, "test"):
                continue
            choice = trial.get("routeChoice") or trial.get("route_choice")
            if choice == "mixed":
                choice = "other"
            if choice not in CHOICE_INDEX:
                continue
            raw_state = trial.get(state_key)
            if raw_state is None:
                continue
            label = str(raw_state)
            if label not in label_index:
                label_index[label] = len(labels)
                labels.append(label)
            reward = 1.0 if choice == "learned" else 0.0
            trials.append((label_index[label], CHOICE_INDEX[str(choice)], reward))
    return trials, labels

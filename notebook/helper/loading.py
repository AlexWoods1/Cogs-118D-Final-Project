"""Session log loading and DataFrame helpers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from . import config as _config
from .config import CHOICE_INDEX, SESSION_META_KEYS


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


def load_sessions(
    data_dir: str | Path | None = None,
    *,
    pattern: str = "maze-pilot-log-*.json",
) -> list[dict[str, Any]]:
    """Load every matching session log under ``data_dir``.

    ``data_dir`` defaults to ``DATA_DIR``. Files are sorted by path so the
    order is stable across runs.
    """
    root = _config.DATA_DIR if data_dir is None else Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"data directory not found: {root}")
    return [load_session(path) for path in sorted(root.glob(pattern))]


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

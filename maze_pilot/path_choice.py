"""Path-choice session helpers: score extraction and trial filters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def is_path_choice_session(session: Mapping[str, Any]) -> bool:
    """Return True for path-choice-v1 payloads (not the green/red maze)."""
    version = session.get("taskVersion") or session.get("task_version")
    if version == "path-choice-v1":
        return True
    trials = session.get("trials")
    if not isinstance(trials, Sequence) or isinstance(trials, (str, bytes)):
        return False
    for trial in trials:
        if not isinstance(trial, Mapping):
            continue
        if "a_complexity" in trial and "points" in trial:
            return True
    return False


def session_score(session: Mapping[str, Any]) -> float:
    """Session score from top-level ``score`` or last trial ``total_points``."""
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


def trial_points(trial: Mapping[str, Any]) -> float:
    """Points earned on one trial."""
    try:
        return float(trial.get("points") or 0)
    except TypeError, ValueError:
        return 0.0


def choice_rates(
    trials: Sequence[Mapping[str, Any]],
) -> dict[str, float | None]:
    """Rates for chose_simpler / chose_shorter / chose_target / exact."""

    def rate(field: str) -> float | None:
        usable = [t for t in trials if t.get(field) not in ("", None)]
        if not usable:
            return None
        hits = sum(1 for t in usable if t.get(field) in (True, "True", "true", 1, "1"))
        return hits / len(usable)

    exact = [t for t in trials if "exact" in t]
    exact_rate = None
    if exact:
        exact_rate = sum(
            1 for t in exact if t.get("exact") in (True, "True", "true", 1, "1")
        ) / len(exact)
    return {
        "chose_simpler": rate("chose_simpler"),
        "chose_shorter": rate("chose_shorter"),
        "chose_target": rate("chose_target"),
        "exact": exact_rate,
    }

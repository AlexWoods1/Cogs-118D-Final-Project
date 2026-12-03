"""Path-choice session helpers: compact trial expand, score, filters."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any


def is_path_choice_session(session: Mapping[str, Any]) -> bool:
    """Return True for path-choice payloads (compact or legacy)."""
    version = session.get("taskVersion") or session.get("task_version")
    if version == "path-choice-v1":
        return True
    trials = session.get("trials")
    if not isinstance(trials, Sequence) or isinstance(trials, (str, bytes)):
        return False
    for trial in trials:
        if not isinstance(trial, Mapping):
            continue
        if "a_dirs" in trial and "b_dirs" in trial and "choice" in trial:
            return True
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
    trials = expand_trials(session)
    if trials:
        try:
            return float(trials[-1].get("total_points") or 0)
        except TypeError, ValueError:
            return 0.0
    return 0.0


def trial_points(trial: Mapping[str, Any]) -> float:
    """Points earned on one trial (expand first if compact)."""
    row = trial if "points" in trial else expand_trial(trial)
    try:
        return float(row.get("points") or 0)
    except TypeError, ValueError:
        return 0.0


def choice_rates(
    trials: Sequence[Mapping[str, Any]],
) -> dict[str, float | None]:
    """Rates for chose_simpler / chose_shorter / chose_target / exact."""
    expanded = [t if "chose_simpler" in t else expand_trial(t) for t in trials]

    def rate(field: str) -> float | None:
        usable = [t for t in expanded if t.get(field) not in ("", None)]
        if not usable:
            return None
        hits = sum(1 for t in usable if t.get(field) in (True, "True", "true", 1, "1"))
        return hits / len(usable)

    exact = [t for t in expanded if "exact" in t]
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


def _turns(dirs: str) -> int:
    return sum(1 for i in range(1, len(dirs)) if dirs[i] != dirs[i - 1])


def _cmp(x: int, y: int) -> str:
    if x < y:
        return "A"
    if y < x:
        return "B"
    return "equal"


def _user_dirs(actions: str) -> str:
    out: list[str] = []
    for tok in actions.split():
        if len(tok) >= 2 and tok[0] in "UDLR" and tok[1] == "@":
            out.append(tok[0])
    return "".join(out)


def _pick_rt(actions: str) -> int | str:
    for tok in actions.split():
        if tok.startswith("PA@") or tok.startswith("PB@"):
            try:
                return int(tok.split("@", 1)[1])
            except ValueError:
                return ""
    return ""


def _total_rt(actions: str) -> int | str:
    parts = actions.split()
    if not parts:
        return ""
    try:
        return int(parts[-1].split("@", 1)[1])
    except IndexError, ValueError:
        return ""


def expand_trial(
    raw: Mapping[str, Any],
    *,
    participant: str = "",
    flash_ms: int = 2750,
    reward: float = 10.0,
    move_cost: float = 0.0,
    prior_points: float = 0.0,
) -> dict[str, Any]:
    """Expand a compact trial (or pass through a legacy full row)."""
    if "a_complexity" in raw and "points" in raw and "chose_simpler" in raw:
        return dict(raw)

    a_dirs = str(raw.get("a_dirs") or "")
    b_dirs = str(raw.get("b_dirs") or "")
    a_len = len(a_dirs)
    b_len = len(b_dirs)
    a_cx = _turns(a_dirs)
    b_cx = _turns(b_dirs)
    shorter = _cmp(a_len, b_len)
    simpler = _cmp(a_cx, b_cx)
    choice = str(raw.get("choice") or "none")
    target = str(raw.get("target") or "A")
    actions = str(raw.get("actions") or "")
    user_dirs = _user_dirs(actions)
    outcome = str(raw.get("outcome") or "gave-up")
    chosen_dirs = a_dirs if choice == "A" else b_dirs if choice == "B" else ""
    exact = bool(chosen_dirs) and outcome == "reached" and user_dirs == chosen_dirs
    points = max(0.0, reward - move_cost * len(chosen_dirs)) if exact else 0.0
    t_len = a_len if target == "A" else b_len
    o_len = b_len if target == "A" else a_len
    t_cx = a_cx if target == "A" else b_cx
    o_cx = b_cx if target == "A" else a_cx
    deadline = raw.get("deadline_ms")
    deadline_ms: int | str = (
        deadline if isinstance(deadline, (int, float)) and deadline > 0 else ""
    )

    return {
        "participant": participant,
        "trial": int(raw.get("trial") or 0),
        "trial_type": raw.get("trial_type") or "random",
        "conflict": raw.get("trial_type") == "conflict",
        "flash_ms": flash_ms,
        "deadline_ms": deadline_ms,
        "a_start": str(raw.get("a_start") or ""),
        "a_dirs": a_dirs,
        "a_len": a_len,
        "a_complexity": a_cx,
        "b_start": str(raw.get("b_start") or ""),
        "b_dirs": b_dirs,
        "b_len": b_len,
        "b_complexity": b_cx,
        "shorter": shorter,
        "simpler": simpler,
        "target": target,
        "target_length": (
            "shorter" if t_len < o_len else "longer" if t_len > o_len else "same"
        ),
        "target_complexity": (
            "simpler" if t_cx < o_cx else "more complex" if t_cx > o_cx else "same"
        ),
        "initial_choice": str(
            raw.get("initial_choice") or (choice if choice != "none" else "none")
        ),
        "choice": choice,
        "chose_shorter": (
            "" if shorter == "equal" or choice == "none" else choice == shorter
        ),
        "chose_simpler": (
            "" if simpler == "equal" or choice == "none" else choice == simpler
        ),
        "chose_target": "" if choice == "none" else choice == target,
        "user_dirs": user_dirs,
        "outcome": outcome,
        "exact": exact,
        "points": points,
        "total_points": prior_points + points,
        "pick_rt": _pick_rt(actions),
        "total_rt": _total_rt(actions),
        "switches": int(raw.get("switches") or 0),
        "undos": int(raw.get("undos") or 0),
        "invalid_presses": int(raw.get("invalid_presses") or 0),
        "actions": actions,
        "timestamp": str(raw.get("timestamp") or ""),
    }


def expand_trials(session: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand all trials in a session payload."""
    raw_trials = session.get("trials")
    if not isinstance(raw_trials, Sequence) or isinstance(raw_trials, (str, bytes)):
        return []
    config = session.get("config") if isinstance(session.get("config"), Mapping) else {}
    participant = str(
        session.get("participantIndex")
        or session.get("participant_index")
        or config.get("pid")
        or ""
    )
    flash_ms = int(config.get("flashMs") or 2750)
    reward = float(config.get("reward") or 10)
    move_cost = float(config.get("moveCost") or 0)
    prior = 0.0
    out: list[dict[str, Any]] = []
    for raw in raw_trials:
        if not isinstance(raw, Mapping):
            continue
        row = expand_trial(
            raw,
            participant=participant,
            flash_ms=flash_ms,
            reward=reward,
            move_cost=move_cost,
            prior_points=prior,
        )
        prior = float(row.get("total_points") or prior)
        out.append(row)
    return out


def compact_trial(row: Mapping[str, Any]) -> dict[str, Any]:
    """Drop derivable fields from a full trial row (for re-exports)."""
    out: MutableMapping[str, Any] = {
        "trial": row.get("trial"),
        "trial_type": row.get("trial_type"),
        "a_start": row.get("a_start"),
        "a_dirs": row.get("a_dirs"),
        "b_start": row.get("b_start"),
        "b_dirs": row.get("b_dirs"),
        "target": row.get("target"),
        "choice": row.get("choice"),
        "outcome": row.get("outcome"),
        "actions": row.get("actions"),
        "timestamp": row.get("timestamp"),
    }
    initial = row.get("initial_choice")
    if initial and initial != row.get("choice"):
        out["initial_choice"] = initial
    for key in ("undos", "invalid_presses", "switches"):
        val = row.get(key) or 0
        if val:
            out[key] = val
    deadline = row.get("deadline_ms")
    if isinstance(deadline, (int, float)) and deadline > 0:
        out["deadline_ms"] = deadline
    return dict(out)

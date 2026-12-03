"""Aggregate path-choice session logs (score, simpler/shorter choice rates).

Reads completed JSON under Data/ written by ``node scripts/export-sessions.mjs``.
Expects path-choice-v1 trial rows with ``points`` / ``total_points`` / ``score``.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def discover_logs(data_dir: Path) -> list[Path]:
    """Prefer path-choice exports; fall back to maze-pilot filename pattern."""
    paths = sorted(data_dir.glob("path-choice-log-*.json"))
    if not paths:
        paths = sorted(data_dir.glob("maze-pilot-log-*.json"))
    completed: list[Path] = []
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            continue
        if payload.get("completed") is True or _is_path_choice(payload):
            completed.append(path)
    return completed or paths


def _is_path_choice(payload: Mapping[str, object]) -> bool:
    if payload.get("taskVersion") == "path-choice-v1":
        return True
    if payload.get("task_version") == "path-choice-v1":
        return True
    trials = payload.get("trials")
    if not isinstance(trials, list) or not trials:
        return False
    first = trials[0]
    return isinstance(first, Mapping) and "a_complexity" in first and "points" in first


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except TypeError, ValueError:
        return default


def session_score(payload: Mapping[str, object]) -> float:
    """Return session score from top-level field or last trial total_points."""
    if "score" in payload and payload["score"] is not None:
        return _as_float(payload["score"])
    trials = payload.get("trials")
    if isinstance(trials, list) and trials:
        last = trials[-1]
        if isinstance(last, Mapping) and "total_points" in last:
            return _as_float(last["total_points"])
    return 0.0


def trial_rows(payload: Mapping[str, object], source: str) -> list[dict[str, object]]:
    """Flatten one session into analysis rows (includes score)."""
    participant = str(
        payload.get("participantIndex") or payload.get("participant_index") or ""
    )
    score = session_score(payload)
    rows: list[dict[str, object]] = []
    trials = payload.get("trials")
    if not isinstance(trials, list):
        return rows
    for trial in trials:
        if not isinstance(trial, Mapping):
            continue
        if "a_complexity" not in trial:
            continue
        row = dict(trial)
        row["participant_index"] = participant
        row["session_score"] = score
        row["source"] = source
        rows.append(row)
    return rows


def _rate(rows: Sequence[Mapping[str, object]], field: str) -> float | None:
    usable = [row for row in rows if row.get(field) not in ("", None)]
    if not usable:
        return None
    hits = sum(1 for row in usable if row.get(field) in (True, "True", "true", 1))
    return hits / len(usable)


def summarize_participant(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """One summary row per participant, including score."""
    score = _as_float(rows[0].get("session_score"))
    return {
        "participant_index": rows[0].get("participant_index"),
        "n_trials": len(rows),
        "score": score,
        "exact_rate": sum(1 for row in rows if row.get("exact") in (True, "true", 1))
        / len(rows),
        "chose_simpler_rate": _rate(rows, "chose_simpler"),
        "chose_shorter_rate": _rate(rows, "chose_shorter"),
        "chose_target_rate": _rate(rows, "chose_target"),
        "conflict_n": sum(
            1 for row in rows if row.get("conflict") in (True, "true", 1)
        ),
        "mean_points": statistics.fmean(_as_float(row.get("points")) for row in rows),
    }


def write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "Data",
        help="Directory of exported session JSON",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "Results",
        help="Output directory for cohort CSV",
    )
    args = parser.parse_args(argv)
    logs = discover_logs(args.data_dir)
    if not logs:
        raise SystemExit(f"No path-choice logs under {args.data_dir}")

    all_rows: list[dict[str, object]] = []
    for path in logs:
        payload = json.loads(path.read_text(encoding="utf-8"))
        all_rows.extend(trial_rows(payload, path.name))
    if not all_rows:
        raise SystemExit("No path-choice trial rows found.")

    by_participant: dict[str, list[dict[str, object]]] = {}
    for row in all_rows:
        key = str(row.get("participant_index") or "")
        by_participant.setdefault(key, []).append(row)

    summaries = [summarize_participant(rows) for rows in by_participant.values()]
    write_csv(all_rows, args.out_dir / "path-choice-trials.csv")
    write_csv(summaries, args.out_dir / "path-choice-cohort.csv")
    print(f"participants {len(summaries)} · trials {len(all_rows)}")
    for summary in summaries:
        print(
            f"TSN {summary['participant_index']}: score={summary['score']} "
            f"exact={summary['exact_rate']:.2%} "
            f"simpler={summary['chose_simpler_rate']}"
        )
    print(f"wrote {args.out_dir / 'path-choice-trials.csv'}")
    print(f"wrote {args.out_dir / 'path-choice-cohort.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

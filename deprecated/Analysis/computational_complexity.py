"""Empirical computational complexity (InfoRL control information) for pilot logs.

Lancia et al. (2023) define control information as the expected KL divergence
between the agent's policy and a default policy. Here the default is the
trained learned route. For a single deterministic path this reduces to:

    I_hat = sum_t -log2 rho(a_t | s_t)

with a smoothed default so off-route actions stay finite.

Policy complexity I(S;A) (Lai & Gershman, 2024) needs many state-action
samples per condition. A single pilot path log is too sparse for a stable
Hutter MI estimate, so this script reports control information only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

DEPRECATED = Path(__file__).resolve().parents[1]
ROOT = DEPRECATED.parent
if str(DEPRECATED) not in sys.path:
    sys.path.insert(0, str(DEPRECATED))

from maze_pilot.maze import (  # noqa: E402
    GOAL,
    START,
    Cell,
    Edge,
    Maze,
    edge_between,
)

Action = tuple[int, int]


def _delta(first: Cell, second: Cell) -> Action:
    return second[0] - first[0], second[1] - first[1]


def default_action_probs(
    maze: Maze,
    cell: Cell,
    *,
    prefer_mass: float = 0.9,
) -> dict[Action, float]:
    """Build a smoothed default policy at *cell* from the learned route."""
    neighbors = maze.neighbors(cell)
    if not neighbors or cell == GOAL:
        return {}

    actions = [_delta(cell, neighbor) for neighbor in neighbors]
    learned = maze.learned_route
    preferred: Action | None = None
    if cell in learned:
        index = learned.index(cell)
        if index + 1 < len(learned):
            nxt = learned[index + 1]
            if nxt in neighbors:
                preferred = _delta(cell, nxt)

    if preferred is None or preferred not in actions:
        mass = 1.0 / len(actions)
        return {action: mass for action in actions}

    leftover = 1.0 - prefer_mass
    other = [action for action in actions if action != preferred]
    other_mass = leftover / len(other) if other else 0.0
    probs = {preferred: prefer_mass if other else 1.0}
    for action in other:
        probs[action] = other_mass
    return probs


def path_control_information(
    maze: Maze,
    path: Sequence[Sequence[int]],
    *,
    prefer_mass: float = 0.9,
) -> dict[str, float | int]:
    """Return path length and empirical control information in bits."""
    cells = [(int(point[0]), int(point[1])) for point in path]
    if len(cells) < 2:
        return {"steps": 0, "control_information_bits": 0.0, "default_follow_rate": 1.0}

    cost = 0.0
    followed = 0
    decisions = 0
    for current, nxt in zip(cells, cells[1:]):
        if current == GOAL:
            break
        action = _delta(current, nxt)
        probs = default_action_probs(maze, current, prefer_mass=prefer_mass)
        if not probs:
            continue
        decisions += 1
        preferred = max(probs, key=probs.get)
        if action == preferred:
            followed += 1
        probability = probs.get(action)
        if probability is None or probability <= 0:
            # Illegal under maze edges: treat as max-smoothed off-default mass.
            probability = min(probs.values())
        cost += -math.log2(probability)

    return {
        "steps": len(cells) - 1,
        "control_information_bits": cost,
        "default_follow_rate": followed / decisions if decisions else 1.0,
    }


def maze_from_log(trial: Mapping[str, object]) -> Maze:
    """Rebuild a trial maze from the open edges stored in the play log."""
    raw_edges = trial.get("edges")
    if not isinstance(raw_edges, Sequence) or not raw_edges:
        raise ValueError(
            "Trial log is missing open edges. Re-export a green/red session log."
        )
    edges: list[Edge] = []
    for edge in raw_edges:
        if not isinstance(edge, Sequence) or len(edge) != 2:
            continue
        first, second = edge
        edges.append(
            edge_between(
                (int(first[0]), int(first[1])),
                (int(second[0]), int(second[1])),
            )
        )
    learned_raw = trial.get("learned_route")
    if not isinstance(learned_raw, Sequence):
        raise ValueError("Trial log is missing learned_route")
    learned = tuple((int(cell[0]), int(cell[1])) for cell in learned_raw)
    novel_raw = trial.get("novel_route")
    novel = (
        tuple((int(cell[0]), int(cell[1])) for cell in novel_raw)
        if isinstance(novel_raw, Sequence)
        else None
    )
    color = str(trial.get("path_color") or "green")
    stage = str(trial.get("stage") or "test")
    return Maze(
        color if color in ("green", "yellow", "red") else "green",  # type: ignore[arg-type]
        stage if stage in ("practice", "test") else "test",  # type: ignore[arg-type]
        frozenset(edges),
        learned,
        novel,
        bool(trial.get("mirrored")),
    )


def final_attempts(
    trials: Sequence[Mapping[str, object]],
) -> list[Mapping[str, object]]:
    """Keep the last logged attempt for each trial index (restarts overwrite)."""
    by_index: dict[int, Mapping[str, object]] = {}
    for trial in trials:
        by_index[int(trial["trialIndex"])] = trial
    return [by_index[index] for index in sorted(by_index)]


def analyze_log(
    payload: Mapping[str, object],
    *,
    prefer_mass: float = 0.9,
) -> list[dict[str, object]]:
    """Score each logged trial's path against its learned default policy."""
    seed = int(payload["seed"])
    participant_index = int(
        payload.get("participantIndex") or payload.get("participant_index") or 0
    )
    phase = str(payload.get("phase") or "session")
    raw = [item for item in payload.get("trials", []) if isinstance(item, Mapping)]
    rows: list[dict[str, object]] = []
    for trial in final_attempts(raw):
        index = int(trial["trialIndex"])
        path = trial.get("path") or []
        if not isinstance(path, Sequence) or len(path) < 2:
            continue
        maze = maze_from_log(trial)
        metrics = path_control_information(maze, path, prefer_mass=prefer_mass)
        choice = trial.get("routeChoice") or trial.get("route_choice")
        rows.append(
            {
                "seed": seed,
                "participant_index": participant_index,
                "phase": phase,
                "trial_index": index,
                "trial_number": index + 1,
                "stage": trial.get("stage"),
                "path_color": trial.get("path_color"),
                "label": trial.get("label"),
                "route_choice": choice,
                "first_step": trial.get("firstStep") or trial.get("first_step"),
                "reached_goal": bool(trial.get("reachedGoal")),
                "start": list(START),
                "goal": list(GOAL),
                **metrics,
            }
        )
    return rows


def write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    """Write one complexity row per trial."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_control_information(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    """Bar plot of control information by trial, colored by first choice."""
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    colors = {
        "learned": "#2ca02c",
        "novel": "#1f77b4",
        "mixed": "#d62728",
        "incomplete": "#7f7f7f",
        "none": "#7f7f7f",
    }
    xs = [int(row["trial_number"]) for row in rows]
    ys = [float(row["control_information_bits"]) for row in rows]
    bar_colors = [colors.get(str(row["route_choice"]), "#7f7f7f") for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    ax = axes[0]
    ax.bar(xs, ys, color=bar_colors, edgecolor="#333333", linewidth=0.4)
    ax.set_xlabel("Trial number")
    ax.set_ylabel("Control information (bits)")
    ax.set_title("Computational complexity by trial")
    ax.set_xticks(xs)
    for choice in ("learned", "novel", "mixed"):
        ax.plot([], [], color=colors[choice], linewidth=6, label=choice)
    ax.legend(title="Route", frameon=False)

    ax2 = axes[1]
    groups: dict[str, list[float]] = {}
    for row in rows:
        key = f"{row.get('stage') or 'trial'} {row.get('path_color') or ''}".strip()
        groups.setdefault(key, []).append(float(row["control_information_bits"]))
    labels = sorted(groups)
    ax2.boxplot(
        [groups[label] for label in labels],
        tick_labels=labels,
        patch_artist=True,
        boxprops={"facecolor": "#dddddd"},
    )
    ax2.tick_params(axis="x", rotation=20)
    ax2.set_title("By stage and path")
    ax2.set_ylabel("Control information (bits)")
    fig.suptitle(
        f"InfoRL control information · seed {rows[0]['seed']} · "
        f"participant {rows[0]['participant_index']}",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot InfoRL computational complexity from a maze pilot log."
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=ROOT / "Data" / "maze-pilot-log-42-200178425.json",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "Results",
        help="Directory for the CSV table (default: Results/).",
    )
    parser.add_argument(
        "--media-dir",
        type=Path,
        default=ROOT / "media",
        help="Directory for the PNG plot (default: media/).",
    )
    parser.add_argument(
        "--prefer-mass",
        type=float,
        default=0.9,
        help="Default-policy mass on the next learned-route step (rest split).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    payload = json.loads(args.log.read_text(encoding="utf-8"))
    rows = analyze_log(payload, prefer_mass=args.prefer_mass)
    if not rows:
        raise SystemExit("No scored trials found in log.")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.media_dir.mkdir(parents=True, exist_ok=True)
    seed = rows[0]["seed"]
    participant = rows[0]["participant_index"]
    stem = f"computational-complexity-{seed}-{participant}"
    csv_path = args.results_dir / f"{stem}.csv"
    plot_path = args.media_dir / f"{stem}.png"
    write_csv(rows, csv_path)
    plot_control_information(rows, plot_path)
    # Keep a copy next to the results note for markdown embedding.
    results_plot = args.results_dir / f"{stem}.png"
    results_plot.write_bytes(plot_path.read_bytes())

    mean_bits = sum(float(row["control_information_bits"]) for row in rows) / len(rows)
    print(f"trials={len(rows)}")
    print(f"mean_control_information_bits={mean_bits:.3f}")
    print(csv_path)
    print(plot_path)
    print(results_plot)


if __name__ == "__main__":
    main()

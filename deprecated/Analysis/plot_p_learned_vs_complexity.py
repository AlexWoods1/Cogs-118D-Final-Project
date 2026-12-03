"""Rebuild p(learned) vs C^π (nats), replacing the old control-information JPG."""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DEPRECATED = Path(__file__).resolve().parents[1]
ROOT = DEPRECATED.parent
ANALYSIS = Path(__file__).resolve().parent
sys.path[:0] = [str(DEPRECATED), str(ANALYSIS)]

from computational_complexity import final_attempts, maze_from_log  # noqa: E402
from ttest_info_complexity import path_complexity_nats  # noqa: E402

ORDER = ("green", "yellow", "red")
LABEL = {"green": "Green", "yellow": "Yellow", "red": "Red"}
TURNS = {"green": 1, "yellow": 3, "red": 7}
POINT_COLOR = {"green": "#2ca02c", "yellow": "#c9a227", "red": "#d62728"}
ANNOT = {
    "green": (10, 14),
    "yellow": (10, -36),
    "red": (10, 14),
}


def load_rows() -> list[dict]:
    rows: list[dict] = []
    for path in sorted((ROOT / "Data").glob("maze-pilot-log-*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        participant = int(
            payload.get("participantIndex") or payload.get("participant_index") or 0
        )
        raw = [item for item in payload.get("trials", []) if isinstance(item, dict)]
        for trial in final_attempts(raw):
            if trial.get("stage") != "test":
                continue
            choice = trial.get("routeChoice") or trial.get("route_choice")
            if choice in (None, "incomplete"):
                continue
            color = trial.get("path_color")
            if color not in ORDER:
                continue
            learned = trial.get("learned_route")
            if not isinstance(learned, list) or len(learned) < 2:
                continue
            try:
                maze_from_log(trial)
            except ValueError:
                continue
            rows.append(
                {
                    "participant": participant,
                    "path_color": color,
                    "chose_learned": 1.0 if choice == "learned" else 0.0,
                    "C_nats": path_complexity_nats(learned),
                }
            )
    return rows


def _sem(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def main() -> None:
    rows = load_rows()
    if not rows:
        raise SystemExit("No usable test trials.")

    # participant-level means within color
    by_color_part: dict[str, dict[int, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_color_part[row["path_color"]][row["participant"]].append(row)

    fig, ax = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)

    cohort_x: list[float] = []
    cohort_y: list[float] = []
    cohort_xerr: list[float] = []
    cohort_yerr: list[float] = []
    color_stats: dict[str, dict[str, float | int]] = {}

    for color in ORDER:
        part_p: list[float] = []
        part_c: list[float] = []
        trial_n = 0
        for _participant, trials in by_color_part[color].items():
            if not trials:
                continue
            part_p.append(float(np.mean([t["chose_learned"] for t in trials])))
            part_c.append(float(np.mean([t["C_nats"] for t in trials])))
            trial_n += len(trials)
            ax.scatter(
                part_c[-1],
                part_p[-1],
                s=36,
                color=POINT_COLOR[color],
                alpha=0.45,
                edgecolors="none",
                zorder=2,
            )
        if not part_p:
            continue
        mean_p = float(np.mean(part_p))
        mean_c = float(np.mean(part_c))
        sem_p = _sem(part_p)
        sem_c = _sem(part_c)
        cohort_x.append(mean_c)
        cohort_y.append(mean_p)
        cohort_xerr.append(sem_c)
        cohort_yerr.append(sem_p)
        color_stats[color] = {
            "p": mean_p,
            "sem_p": sem_p,
            "C": mean_c,
            "sem_C": sem_c,
            "n": trial_n,
        }

    # Connect in green / yellow / red order for readability.
    xs = [float(color_stats[c]["C"]) for c in ORDER if c in color_stats]
    ys = [float(color_stats[c]["p"]) for c in ORDER if c in color_stats]
    xerr = [float(color_stats[c]["sem_C"]) for c in ORDER if c in color_stats]
    yerr = [float(color_stats[c]["sem_p"]) for c in ORDER if c in color_stats]

    ax.errorbar(
        xs,
        ys,
        xerr=xerr,
        yerr=yerr,
        fmt="o-",
        color="#222222",
        ecolor="#222222",
        elinewidth=1.2,
        capsize=3,
        markersize=7,
        linewidth=1.8,
        label=r"Cohort mean ± SEM",
        zorder=3,
    )
    ax.axhline(
        1 / 3,
        color="#999999",
        linestyle="--",
        linewidth=1.0,
        label="Chance (1/3 actions)",
    )

    for color in ORDER:
        if color not in color_stats:
            continue
        stats = color_stats[color]
        ax.annotate(
            f"{LABEL[color]} ({TURNS[color]} turn"
            f"{'' if TURNS[color] == 1 else 's'})\n"
            f"p={stats['p']:.0%} ± {stats['sem_p']:.0%}\n"
            f"C={stats['C']:.3f} ± {stats['sem_C']:.3f} nats\n"
            f"n={stats['n']} trials",
            (stats["C"], stats["p"]),
            textcoords="offset points",
            xytext=ANNOT[color],
            fontsize=8,
            color=POINT_COLOR[color],
        )

    # legend proxy for participant colors
    for color in ORDER:
        ax.scatter([], [], s=36, color=POINT_COLOR[color], label=LABEL[color])

    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel(r"Information complexity $C^\pi$ (nats)")
    ax.set_ylabel("p(choose learned path)")
    n_part = len({row["participant"] for row in rows})
    ax.set_title(
        rf"Learned-path choice vs $C^\pi$"
        f"\n{n_part} participants · {len(rows)} usable test trials"
        r" · $C^\pi=\sum_s p(s)\log[p(a|s)/p(a)]$"
    )
    ax.legend(frameon=False, loc="best", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out = ROOT / "Results" / "p-learned-vs-complexity.jpg"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(out)
    for color in ORDER:
        if color in color_stats:
            s = color_stats[color]
            print(f"{color}\tp={s['p']:.3f}\tC={s['C']:.6f}\tn={s['n']}")


if __name__ == "__main__":
    main()

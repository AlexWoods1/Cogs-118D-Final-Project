"""P(target) by relative C^π complexity, with comparison-path action context."""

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

COND_ORDER = (
    "comparison>target",
    "equal",
    "target>comparison",
)
COND_LABEL = {
    "comparison>target": "Comparison > target",
    "equal": "Control\n(equal complexity)",
    "target>comparison": "Target > comparison\n(more complex)",
}
COND_COLOR = {
    "comparison>target": "#1f77b4",
    "equal": "#7f7f7f",
    "target>comparison": "#d62728",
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
            novel = trial.get("novel_route")
            learned = trial.get("learned_route")
            if not isinstance(novel, list) or len(novel) < 2:
                continue
            if not isinstance(learned, list) or len(learned) < 2:
                continue
            try:
                maze_from_log(trial)
            except ValueError:
                continue
            c_target = path_complexity_nats(learned)
            c_comparison = path_complexity_nats(novel)
            if abs(c_target - c_comparison) < 1e-12:
                cond = "equal"
            elif c_comparison > c_target:
                cond = "comparison>target"
            else:
                cond = "target>comparison"
            rows.append(
                {
                    "participant": participant,
                    "actions": len(novel) - 1,
                    "chose_target": 1.0 if choice == "learned" else 0.0,
                    "cond": cond,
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

    by_cond_part: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    actions_by_cond: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        by_cond_part[row["cond"]][row["participant"]].append(row["chose_target"])
        actions_by_cond[row["cond"]].append(row["actions"])

    present = [cond for cond in COND_ORDER if by_cond_part[cond]]
    xs = np.arange(len(present))
    cohort_y: list[float] = []
    cohort_err: list[float] = []
    trial_ns: list[int] = []
    mean_actions: list[float] = []

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.8),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )
    ax = axes[0]

    for i, cond in enumerate(present):
        part_means = [
            float(np.mean(vals)) for vals in by_cond_part[cond].values() if vals
        ]
        trial_n = sum(len(vals) for vals in by_cond_part[cond].values())
        trial_ns.append(trial_n)
        mean_actions.append(float(np.mean(actions_by_cond[cond])))
        cohort_y.append(float(np.mean(part_means)))
        cohort_err.append(_sem(part_means))
        jitter = (
            np.linspace(-0.12, 0.12, num=len(part_means))
            if len(part_means) > 1
            else [0.0]
        )
        ax.scatter(
            np.full(len(part_means), i) + jitter,
            part_means,
            s=42,
            color=COND_COLOR[cond],
            alpha=0.45,
            edgecolors="none",
            zorder=2,
            label="Participants" if i == 0 else None,
        )

    ax.errorbar(
        xs,
        cohort_y,
        yerr=cohort_err,
        fmt="o-",
        color="#222222",
        ecolor="#222222",
        elinewidth=1.3,
        capsize=4,
        markersize=8,
        linewidth=1.8,
        label="Cohort mean ± SEM",
        zorder=3,
    )
    for i, (y, n, acts) in enumerate(
        zip(cohort_y, trial_ns, mean_actions, strict=True)
    ):
        ax.annotate(
            f"p={y:.0%}, n={n}\nmean actions={acts:.0f}",
            (i, y),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontsize=8,
            color="#333333",
        )

    ax.axhline(
        1 / 3, color="#999999", linestyle="--", linewidth=1.0, label="Chance (1/3)"
    )
    ax.set_xticks(xs)
    ax.set_xticklabels([COND_LABEL[c] for c in present], fontsize=9)
    ax.set_ylim(-0.05, 1.18)
    ax.set_ylabel("P(target path)")
    ax.set_xlabel(r"Relative $C^\pi$ complexity (nats)")
    ax.set_title(r"P(target) by $C^\pi$ condition")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    by_cell: dict[tuple[int, str], dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_cell[(row["actions"], row["cond"])][row["participant"]].append(
            row["chose_target"]
        )

    for cond in present:
        action_levels = sorted({actions for actions, c in by_cell if c == cond})
        xs_a: list[float] = []
        ys_a: list[float] = []
        err_a: list[float] = []
        for actions in action_levels:
            part_means = [
                float(np.mean(vals))
                for vals in by_cell[(actions, cond)].values()
                if vals
            ]
            if not part_means:
                continue
            xs_a.append(float(actions))
            ys_a.append(float(np.mean(part_means)))
            err_a.append(_sem(part_means))
            ax2.scatter(
                [actions] * len(part_means),
                part_means,
                s=26,
                color=COND_COLOR[cond],
                alpha=0.35,
                edgecolors="none",
                zorder=2,
            )
        if not xs_a:
            continue
        ax2.errorbar(
            xs_a,
            ys_a,
            yerr=err_a,
            fmt="o-",
            color=COND_COLOR[cond],
            ecolor=COND_COLOR[cond],
            elinewidth=1.1,
            capsize=3,
            markersize=6,
            linewidth=1.6,
            label=COND_LABEL[cond].replace("\n", " "),
            zorder=3,
        )

    ax2.axhline(1 / 3, color="#999999", linestyle="--", linewidth=1.0)
    ax2.set_xscale("log")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_xlabel("Number of actions on the comparison path")
    ax2.set_ylabel("P(target path)")
    ax2.set_title("Same data vs comparison-path actions")
    ax2.legend(frameon=False, fontsize=7, loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    n_part = len({row["participant"] for row in rows})
    fig.suptitle(
        rf"Target-path choice by relative $C^\pi$ · "
        f"{n_part} participants · {len(rows)} usable test trials",
        fontsize=11,
    )

    out = ROOT / "Results" / "p-target-vs-comparison-actions-by-complexity.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(out)
    for cond, y, n, acts in zip(present, cohort_y, trial_ns, mean_actions, strict=True):
        print(f"{cond}\tn={n}\tP(target)={y:.3f}\tmean_comparison_actions={acts:.1f}")
    for cond in COND_ORDER:
        if cond not in present:
            print(f"{cond}\tn=0\tP(target)=nan\tmean_comparison_actions=nan")


if __name__ == "__main__":
    main()

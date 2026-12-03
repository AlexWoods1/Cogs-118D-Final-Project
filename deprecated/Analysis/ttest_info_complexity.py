"""One-sided t-test: C(learned) > C(random) using policy information complexity.

Complexity of a deterministic path policy (nats):

    C^π(path) = sum_s p(s) log( p(a|s) / p(a) )

with natural log. Along the path, p(s) = 1/T over the T decision states,
p(a|s) = 1 for the taken action, and p(a) is the path's action marginal.
For each usable test trial, the learned route is compared with the flashed
novel (random) comparison route.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy import stats

DEPRECATED = Path(__file__).resolve().parents[1]
ROOT = DEPRECATED.parent
ANALYSIS = Path(__file__).resolve().parent
for path in (DEPRECATED, ANALYSIS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from computational_complexity import final_attempts, maze_from_log  # noqa: E402
from maze_pilot.maze import GOAL, PATH_COLORS, canonical_route  # noqa: E402

PATH_COLOR_SET = set(PATH_COLORS)
Action = tuple[int, int]


def path_actions(route: Sequence[Sequence[int]]) -> list[Action]:
    """Return the action sequence along *route* (stops at the goal)."""
    cells = [(int(point[0]), int(point[1])) for point in route]
    actions: list[Action] = []
    for current, nxt in zip(cells, cells[1:]):
        if current == GOAL:
            break
        actions.append((nxt[0] - current[0], nxt[1] - current[1]))
    return actions


def path_complexity_nats(route: Sequence[Sequence[int]]) -> float:
    """Return C^π(path) = sum_s p(s) log(p(a|s) / p(a)) in nats."""
    actions = path_actions(route)
    steps = len(actions)
    if steps == 0:
        return 0.0
    counts = Counter(actions)
    marginal = {action: count / steps for action, count in counts.items()}
    # Deterministic path policy: p(a|s)=1, p(s)=1/T.
    return sum((1.0 / steps) * (-math.log(marginal[action])) for action in actions)


def load_paired_complexities(
    data_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Return learned/random complexity arrays and row metadata from logs."""
    learned: list[float] = []
    random_vals: list[float] = []
    meta: list[dict] = []
    for path in sorted(data_dir.glob("maze-pilot-log-*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = [item for item in payload.get("trials", []) if isinstance(item, Mapping)]
        for trial in final_attempts(raw):
            if trial.get("stage") != "test":
                continue
            color = trial.get("path_color")
            if color not in PATH_COLOR_SET:
                continue
            novel = trial.get("novel_route")
            learned_route = trial.get("learned_route")
            if not isinstance(novel, Sequence) or len(novel) < 2:
                continue
            if not isinstance(learned_route, Sequence) or len(learned_route) < 2:
                continue
            try:
                maze_from_log(trial)
            except ValueError:
                continue
            c_learned = path_complexity_nats(learned_route)
            c_random = path_complexity_nats(novel)
            learned.append(c_learned)
            random_vals.append(c_random)
            meta.append(
                {
                    "source": path.name,
                    "trial_index": int(trial["trialIndex"]),
                    "path_color": color,
                    "C_learned": c_learned,
                    "C_random": c_random,
                    "diff": c_learned - c_random,
                }
            )
    return np.asarray(learned, dtype=float), np.asarray(random_vals, dtype=float), meta


def run_one_sided_paired(
    learned: np.ndarray, random_vals: np.ndarray
) -> dict[str, float | int]:
    """H1: mean(C_learned - C_random) > 0."""
    if learned.size < 2:
        raise SystemExit(f"Need at least 2 paired trials; got {learned.size}")
    diff = learned - random_vals
    result = stats.ttest_rel(learned, random_vals, alternative="greater")
    return {
        "n_pairs": int(learned.size),
        "mean_C_learned": float(np.mean(learned)),
        "mean_C_random": float(np.mean(random_vals)),
        "mean_diff": float(np.mean(diff)),
        "sd_diff": float(np.std(diff, ddof=1)),
        "t": float(result.statistic),
        "df": int(learned.size - 1),
        "p_one_sided": float(result.pvalue),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired t-test: C^π(learned) > C^π(random/novel) in nats."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "Data",
        help="Directory with maze-pilot-log-*.json (default: Data/).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    print("metric=C^pi(path) nats")
    print("C^pi(path) = sum_s p(s) log( p(a|s) / p(a) )")
    print("canonical_routes:")
    for color in PATH_COLORS:
        value = path_complexity_nats(canonical_route(color))
        print(f"  {color}={value:.6f}")

    learned, random_vals, meta = load_paired_complexities(args.data_dir)
    summary = run_one_sided_paired(learned, random_vals)

    n_pos = sum(1 for row in meta if row["diff"] > 1e-12)
    n_neg = sum(1 for row in meta if row["diff"] < -1e-12)
    n_tie = sum(1 for row in meta if abs(row["diff"]) <= 1e-12)

    print("H1: C(learned) > C(random/novel)")
    print(f"n_pairs={summary['n_pairs']}")
    print(f"mean_C_learned={summary['mean_C_learned']:.6f}")
    print(f"mean_C_random={summary['mean_C_random']:.6f}")
    print(f"mean_diff_learned_minus_random={summary['mean_diff']:.6f}")
    print(f"sd_diff={summary['sd_diff']:.6f}")
    print(f"t({summary['df']})={summary['t']:.4f}")
    print(f"p_one_sided={summary['p_one_sided']:.6g}")
    print(f"pairs_learned_gt_random={n_pos}")
    print(f"pairs_learned_lt_random={n_neg}")
    print(f"pairs_equal={n_tie}")
    reject = summary["p_one_sided"] < 0.05
    print(f"reject_H0_at_0.05={'yes' if reject else 'no'}")


if __name__ == "__main__":
    main()

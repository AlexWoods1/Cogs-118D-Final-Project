"""Lai & Gershman policy complexity I(S;A) for the newest path-choice session.

Loads the most recent completed ``Data/path-choice-log-*.json`` (or ``--log``),
expands compact trials, and for each offered route computes mutual information
between states and actions (policy complexity), Lai & Gershman (2024):

    C^π = I(S;A) = Σ_s p(s) log( p(a|s) / p(a) )

For a deterministic path with uniform p(s) over steps, H(A|S)=0, so this
equals the action-marginal entropy H(A) (nats):

* **Allocentric** ``I_allo(S;A)`` — actions in U/D/L/R.
* **Egocentric** ``I_ego(S;A)`` — same path re-encoded as F/L/R/B.

Primary figures under ``Results/`` (default):

1. Mean chosen vs unchosen ``I(S;A)`` bars.
2. Overall % chose simpler / shorter (with 95% CI).
3. Chosen-path ``I(S;A)`` vs ``Δ`` length.

Pass ``--all-figures`` for exploratory scatters (chosen×unchosen, deltas,
tradeoff, pick RT).

Example::

    uv run python Analysis/path_choice_complexity_plots.py
    uv run python Analysis/path_choice_complexity_plots.py --encoding allo
    uv run python Analysis/path_choice_complexity_plots.py --all-figures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebook"
for path in (ROOT, NOTEBOOK):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import helper  # noqa: E402
from maze_pilot.path_choice import expand_trials, is_path_choice_session  # noqa: E402


def _path_choice_log_candidates(
    data_dir: Path,
) -> list[tuple[str, float, Path, list[dict[str, object]]]]:
    """Completed path-choice exports with at least two choosable A/B trials."""
    candidates: list[tuple[str, float, Path, list[dict[str, object]]]] = []
    for path in data_dir.glob("path-choice-log-*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except OSError, json.JSONDecodeError:
            continue
        if not is_path_choice_session(payload):
            continue
        if payload.get("completed") is not True:
            continue
        # Keep the current flash-and-walk task; skip retired green/red maze logs.
        version = str(payload.get("task_version") or payload.get("taskVersion") or "")
        if version and version != "path-choice-v1":
            continue
        rows = trial_complexity_rows(payload)
        if len(rows) < 2:
            continue
        updated = str(payload.get("updated_at") or "")
        mtime = path.stat().st_mtime
        candidates.append((updated, mtime, path, rows))
    return candidates


def newest_path_choice_log(data_dir: Path) -> Path:
    """Return the newest completed path-choice export with A/B choices."""
    candidates = _path_choice_log_candidates(data_dir)
    if not candidates:
        raise SystemExit(f"No completed path-choice logs with choices under {data_dir}")
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def cohort_path_choice_rows(
    data_dir: Path,
    *,
    min_trials: int = 30,
) -> tuple[list[dict[str, object]], list[str]]:
    """Pool choosable trials across completed path-choice-v1 pilots."""
    by_participant: dict[str, list[dict[str, object]]] = {}
    for _updated, _mtime, path, rows in _path_choice_log_candidates(data_dir):
        if len(rows) < min_trials:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        participant = str(
            payload.get("participant_index") or payload.get("participantIndex") or path.stem
        )
        # Prefer the newest export when the same TSN appears more than once.
        by_participant[participant] = rows
    if not by_participant:
        raise SystemExit(
            f"No completed path-choice-v1 logs with ≥{min_trials} choice trials under {data_dir}"
        )
    participants = sorted(by_participant)
    pooled: list[dict[str, object]] = []
    for participant in participants:
        pooled.extend(by_participant[participant])
    return pooled, participants


def _dirs_for_choice(trial: Mapping[str, object], which: str) -> str:
    key = "a_dirs" if which == "A" else "b_dirs"
    return str(trial.get(key) or "")


def trial_complexity_rows(
    session: Mapping[str, object],
) -> list[dict[str, object]]:
    """One row per trial with a concrete A/B choice."""
    rows: list[dict[str, object]] = []
    for trial in expand_trials(session):
        choice = str(trial.get("choice") or "none")
        if choice not in ("A", "B"):
            continue
        other = "B" if choice == "A" else "A"
        chosen_dirs = _dirs_for_choice(trial, choice)
        unchosen_dirs = _dirs_for_choice(trial, other)
        if not chosen_dirs or not unchosen_dirs:
            continue
        # Lai I(S;A) / C^π via helper (deterministic-path reduction to H(A)).
        chosen_allo = helper.dirs_complexity_nats(chosen_dirs)
        unchosen_allo = helper.dirs_complexity_nats(unchosen_dirs)
        chosen_ego = helper.dirs_ego_complexity_nats(chosen_dirs)
        unchosen_ego = helper.dirs_ego_complexity_nats(unchosen_dirs)
        rows.append(
            {
                "participant_index": trial.get("participant")
                or session.get("participant_index"),
                "trial": trial.get("trial"),
                "trial_type": trial.get("trial_type"),
                "choice": choice,
                "chosen_dirs": chosen_dirs,
                "unchosen_dirs": unchosen_dirs,
                "chosen_ego_code": helper.ego_from_dirs(chosen_dirs),
                "unchosen_ego_code": helper.ego_from_dirs(unchosen_dirs),
                "chosen_len": len(chosen_dirs),
                "unchosen_len": len(unchosen_dirs),
                "chosen_I_SA_allo_nats": chosen_allo,
                "unchosen_I_SA_allo_nats": unchosen_allo,
                "chosen_I_SA_ego_nats": chosen_ego,
                "unchosen_I_SA_ego_nats": unchosen_ego,
                # Aliases used elsewhere in the project.
                "chosen_allo_nats": chosen_allo,
                "unchosen_allo_nats": unchosen_allo,
                "chosen_ego_nats": chosen_ego,
                "unchosen_ego_nats": unchosen_ego,
                "chosen_policy_complexity_allo": chosen_allo,
                "chosen_policy_complexity_ego": chosen_ego,
                "unchosen_policy_complexity_allo": unchosen_allo,
                "unchosen_policy_complexity_ego": unchosen_ego,
                "exact": trial.get("exact"),
                "outcome": trial.get("outcome"),
                "pick_rt": trial.get("pick_rt"),
                "total_rt": trial.get("total_rt"),
                "a_dirs": _dirs_for_choice(trial, "A"),
                "b_dirs": _dirs_for_choice(trial, "B"),
            }
        )
    return rows


_TYPE_STYLE = {
    "conflict": ("#1f4fd6", "o", "Conflict"),
    "aligned": ("#d97706", "s", "Aligned"),
    "random": ("#d97706", "s", "Aligned"),
}


def _type_order(name: str) -> tuple[int, str]:
    if name == "conflict":
        return (0, name)
    if name in ("aligned", "random"):
        return (1, name)
    return (2, name)


def _spread_overlaps(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    scale: float,
) -> tuple[list[float], list[float]]:
    """Jitter coincident points so overlaps stay visible."""
    buckets: dict[tuple[float, float], list[int]] = {}
    for i, (x, y) in enumerate(zip(xs, ys)):
        key = (round(float(x), 6), round(float(y), 6))
        buckets.setdefault(key, []).append(i)
    out_x = [float(x) for x in xs]
    out_y = [float(y) for y in ys]
    for indices in buckets.values():
        n = len(indices)
        if n == 1:
            continue
        # Small ring around the true coordinate.
        radius = scale * (0.35 + 0.12 * min(n, 6))
        for k, idx in enumerate(indices):
            angle = (2.0 * math.pi * k) / n
            out_x[idx] += radius * math.cos(angle)
            out_y[idx] += radius * math.sin(angle)
    return out_x, out_y


def _scatter(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    out: Path,
    trial_types: Sequence[str] | None = None,
    discrete: bool = False,
    above_label: str = "Chose higher",
    below_label: str = "Chose lower",
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=160)
    fig.patch.set_facecolor("#f7f5f1")
    ax.set_facecolor("#fbfaf7")

    x_vals = [float(x) for x in xs]
    y_vals = [float(y) for y in ys]
    if not x_vals:
        raise SystemExit(f"no points to plot for {out}")

    lo = min(min(x_vals), min(y_vals))
    hi = max(max(x_vals), max(y_vals))
    pad = max((hi - lo) * 0.12, 0.35 if discrete else 0.08)
    lim = (lo - pad, hi + pad)

    # Soft preference regions relative to the identity line.
    ax.fill_between(
        lim,
        lim,
        [lim[1], lim[1]],
        color="#9bb7ff",
        alpha=0.12,
        zorder=0,
    )
    ax.fill_between(
        lim,
        [lim[0], lim[0]],
        lim,
        color="#f0c48a",
        alpha=0.14,
        zorder=0,
    )
    ax.plot(
        lim,
        lim,
        color="#5c5c5c",
        linestyle=(0, (4, 3)),
        linewidth=1.2,
        zorder=1,
        label="Equal (y = x)",
    )

    types = (
        [str(t) for t in trial_types]
        if trial_types is not None
        else ["trial"] * len(x_vals)
    )
    spread = 0.28 if discrete else max((hi - lo) * 0.022, 0.015)
    plot_x, plot_y = _spread_overlaps(x_vals, y_vals, scale=spread)

    by_type: dict[str, list[int]] = {}
    for i, name in enumerate(types):
        by_type.setdefault(name, []).append(i)

    for name in sorted(by_type, key=_type_order):
        idxs = by_type[name]
        color, marker, label = _TYPE_STYLE.get(
            name, ("#555555", "D", name.capitalize())
        )
        ax.scatter(
            [plot_x[i] for i in idxs],
            [plot_y[i] for i in idxs],
            s=78,
            alpha=0.9,
            c=color,
            marker=marker,
            edgecolors="white",
            linewidths=0.9,
            zorder=3,
            label=f"{label} (n={len(idxs)})",
        )

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    if discrete:
        ticks = list(range(int(math.floor(lo)), int(math.ceil(hi)) + 1))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)

    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.grid(True, which="major", color="#d9d4cb", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Corner cues for the shaded preference regions.
    ax.text(
        0.03,
        0.97,
        above_label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#1f4fd6",
        alpha=0.85,
    )
    ax.text(
        0.97,
        0.03,
        below_label,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#9a5b00",
        alpha=0.85,
    )

    handles, labels = ax.get_legend_handles_labels()
    # Keep identity line last in the legend.
    equal = [(h, lab) for h, lab in zip(handles, labels) if lab.startswith("Equal")]
    rest = [(h, lab) for h, lab in zip(handles, labels) if not lab.startswith("Equal")]
    ordered = rest + equal
    ax.legend(
        [h for h, _ in ordered],
        [lab for _, lab in ordered],
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        framealpha=0.95,
        fancybox=False,
        edgecolor="#d0cbc2",
        title="Trial type",
        fontsize=9,
        title_fontsize=9,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _display_type(name: str) -> str:
    color, _marker, label = _TYPE_STYLE.get(name, ("#555555", "D", name.capitalize()))
    _ = color
    return label


def _mean_ci(values: Sequence[float]) -> tuple[float, float, float]:
    """Return mean and 95% CI half-width (t interval; 0 if n < 2)."""
    import numpy as np
    from scipy import stats

    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = float(arr.mean())
    if n < 2:
        return mean, 0.0, 0.0
    se = float(arr.std(ddof=1) / math.sqrt(n))
    half = float(stats.t.ppf(0.975, n - 1) * se)
    return mean, half, half


def _group_order(trial_types: Sequence[str]) -> list[str]:
    return sorted(set(trial_types), key=_type_order)


def plot_difference_scores(
    rows: Sequence[Mapping[str, object]],
    *,
    encoding: str,
    tsn: object,
    out: Path,
) -> None:
    """Strip + mean ± 95% CI for ΔI(S;A) and Δlength by trial type."""
    import numpy as np

    if encoding == "ego":
        chosen_key, unchosen_key = "chosen_ego_nats", "unchosen_ego_nats"
        i_label = r"$\Delta I(S;A)$ egocentric (nats)"
    else:
        chosen_key, unchosen_key = "chosen_allo_nats", "unchosen_allo_nats"
        i_label = r"$\Delta I(S;A)$ allocentric (nats)"

    types = [str(r["trial_type"]) for r in rows]
    order = _group_order(types)
    delta_i = [float(r[chosen_key]) - float(r[unchosen_key]) for r in rows]
    delta_l = [float(r["chosen_len"]) - float(r["unchosen_len"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.8), dpi=160)
    fig.patch.set_facecolor("#f7f5f1")
    panels = (
        (axes[0], delta_i, i_label, "Chose more complex", "Chose simpler"),
        (
            axes[1],
            delta_l,
            r"$\Delta$ length (moves)",
            "Chose longer",
            "Chose shorter",
        ),
    )

    rng = np.random.default_rng(0)
    for ax, values, ylabel, pos_cue, neg_cue in panels:
        ax.set_facecolor("#fbfaf7")
        ax.axhline(0.0, color="#5c5c5c", linestyle=(0, (4, 3)), linewidth=1.2, zorder=1)
        for x, name in enumerate(order):
            idxs = [i for i, t in enumerate(types) if t == name]
            vals = [values[i] for i in idxs]
            color, marker, label = _TYPE_STYLE.get(
                name, ("#555555", "D", name.capitalize())
            )
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(
                np.full(len(vals), x) + jitter,
                vals,
                s=54,
                alpha=0.78,
                c=color,
                marker=marker,
                edgecolors="white",
                linewidths=0.8,
                zorder=3,
                label=f"{label} (n={len(vals)})" if ax is axes[0] else None,
            )
            mean, lo_err, hi_err = _mean_ci(vals)
            ax.errorbar(
                [x],
                [mean],
                yerr=[[lo_err], [hi_err]],
                fmt="D",
                color="#111111",
                markersize=7,
                capsize=5,
                elinewidth=1.4,
                zorder=4,
                label="Mean ± 95% CI" if ax is axes[0] and x == 0 else None,
            )
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([_display_type(name) for name in order])
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(
            "Complexity difference" if ax is axes[0] else "Length difference",
            fontsize=12,
            pad=10,
        )
        ax.grid(True, axis="y", color="#d9d4cb", linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ymax = max(abs(v) for v in values) if values else 1.0
        ax.set_ylim(-ymax * 1.15 - 0.05, ymax * 1.15 + 0.05)
        ax.text(
            0.98,
            0.97,
            pos_cue,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color="#1f4fd6",
            alpha=0.85,
        )
        ax.text(
            0.98,
            0.03,
            neg_cue,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#9a5b00",
            alpha=0.85,
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(3, len(handles)),
        frameon=True,
        framealpha=0.95,
        edgecolor="#d0cbc2",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=9,
    )
    fig.suptitle(
        f"Chosen − unchosen differences · {tsn}",
        fontsize=13,
        y=1.08,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff_plane(
    rows: Sequence[Mapping[str, object]],
    *,
    encoding: str,
    tsn: object,
    out: Path,
) -> None:
    """Δ length vs Δ I(S;A): joint complexity–length tradeoff by trial type."""
    if encoding == "ego":
        chosen_key, unchosen_key = "chosen_ego_nats", "unchosen_ego_nats"
        xlabel = r"$\Delta I(S;A)$ egocentric (nats)"
    else:
        chosen_key, unchosen_key = "chosen_allo_nats", "unchosen_allo_nats"
        xlabel = r"$\Delta I(S;A)$ allocentric (nats)"

    types = [str(r["trial_type"]) for r in rows]
    delta_i = [float(r[chosen_key]) - float(r[unchosen_key]) for r in rows]
    delta_l = [float(r["chosen_len"]) - float(r["unchosen_len"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7.4, 6.6), dpi=160)
    fig.patch.set_facecolor("#f7f5f1")
    ax.set_facecolor("#fbfaf7")

    x_ext = max(abs(v) for v in delta_i) if delta_i else 1.0
    y_ext = max(abs(v) for v in delta_l) if delta_l else 1.0
    x_lim = (-x_ext * 1.2 - 0.05, x_ext * 1.2 + 0.05)
    y_lim = (-y_ext * 1.2 - 0.4, y_ext * 1.2 + 0.4)

    # Soft highlight for aligned-style (simpler+shorter) and opposite corner.
    ax.fill_between(
        [x_lim[0], 0],
        y_lim[0],
        0,
        color="#f0c48a",
        alpha=0.16,
        zorder=0,
    )
    ax.fill_between(
        [0, x_lim[1]],
        0,
        y_lim[1],
        color="#9bb7ff",
        alpha=0.12,
        zorder=0,
    )
    ax.axhline(0.0, color="#5c5c5c", linestyle=(0, (4, 3)), linewidth=1.15, zorder=1)
    ax.axvline(0.0, color="#5c5c5c", linestyle=(0, (4, 3)), linewidth=1.15, zorder=1)

    by_type: dict[str, list[int]] = {}
    for i, name in enumerate(types):
        by_type.setdefault(name, []).append(i)

    for name in sorted(by_type, key=_type_order):
        idxs = by_type[name]
        color, marker, label = _TYPE_STYLE.get(
            name, ("#555555", "D", name.capitalize())
        )
        xs = [delta_i[i] for i in idxs]
        ys = [delta_l[i] for i in idxs]
        plot_x, plot_y = _spread_overlaps(xs, ys, scale=0.06)
        ax.scatter(
            plot_x,
            plot_y,
            s=86,
            alpha=0.9,
            c=color,
            marker=marker,
            edgecolors="white",
            linewidths=0.9,
            zorder=3,
            label=f"{label} (n={len(idxs)})",
        )

    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(r"$\Delta$ length (moves)", fontsize=11)
    ax.set_title(
        rf"Complexity–length tradeoff · {tsn}",
        fontsize=13,
        pad=12,
    )
    ax.grid(True, color="#d9d4cb", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # Quadrants: +x = more complex, +y = longer.
    ax.text(
        0.97,
        0.97,
        "More complex\n& longer",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#1f4fd6",
        alpha=0.85,
    )
    ax.text(
        0.03,
        0.03,
        "Simpler\n& shorter",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        color="#9a5b00",
        alpha=0.85,
    )
    ax.text(
        0.03,
        0.97,
        "Simpler\n& longer",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="#555555",
        alpha=0.8,
    )
    ax.text(
        0.97,
        0.03,
        "More complex\n& shorter",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#555555",
        alpha=0.8,
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        framealpha=0.95,
        fancybox=False,
        edgecolor="#d0cbc2",
        title="Trial type",
        fontsize=9,
        title_fontsize=9,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def _binomial_ci(count: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval as percentages."""
    from scipy import stats

    if n <= 0:
        return 0.0, 0.0
    lo, hi = stats.binomtest(count, n).proportion_ci(confidence_level=1 - alpha)
    return 100.0 * float(lo), 100.0 * float(hi)


def plot_choice_rates(
    rows: Sequence[Mapping[str, object]],
    *,
    encoding: str,
    tsn: object,
    out: Path,
) -> None:
    """Overall % chose simpler / shorter (no conflict/aligned split)."""
    import numpy as np

    if encoding == "ego":
        chosen_key, unchosen_key = "chosen_ego_nats", "unchosen_ego_nats"
        simple_label = "Chose lower\ncomplexity"
        enc_note = "complexity = egocentric I(S;A)"
    else:
        chosen_key, unchosen_key = "chosen_allo_nats", "unchosen_allo_nats"
        simple_label = "Chose lower\ncomplexity"
        enc_note = "complexity = allocentric I(S;A)"

    n = len(rows)
    n_simple = sum(1 for r in rows if float(r[chosen_key]) < float(r[unchosen_key]))
    n_short = sum(1 for r in rows if float(r["chosen_len"]) < float(r["unchosen_len"]))
    n_simple_tie = sum(
        1 for r in rows if float(r[chosen_key]) == float(r[unchosen_key])
    )
    n_short_tie = sum(
        1 for r in rows if float(r["chosen_len"]) == float(r["unchosen_len"])
    )

    labels = [simple_label, "Chose\nshorter path"]
    counts = [n_simple, n_short]
    # Denominator excludes exact ties so chance is well-defined.
    denoms = [n - n_simple_tie, n - n_short_tie]
    heights = [100.0 * c / d if d else 0.0 for c, d in zip(counts, denoms)]
    cis = [_binomial_ci(c, d) for c, d in zip(counts, denoms)]
    yerr = np.array(
        [
            [h - lo for h, (lo, _hi) in zip(heights, cis)],
            [hi - h for h, (_lo, hi) in zip(heights, cis)],
        ]
    )
    colors = ("#1f4fd6", "#d97706")

    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axhline(
        50.0,
        color="#9ca3af",
        linestyle="--",
        linewidth=1.2,
        zorder=1,
        label="Chance (50%)",
    )

    x = np.arange(2)
    bars = ax.bar(
        x,
        heights,
        width=0.62,
        color=colors,
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
        yerr=yerr,
        error_kw={
            "ecolor": "#111111",
            "capsize": 6,
            "elinewidth": 1.3,
            "capthick": 1.3,
        },
    )
    for i, (bar, height, count, denom) in enumerate(zip(bars, heights, counts, denoms)):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + yerr[1][i] + 2.0,
            f"{height:.0f}%\n{count}/{denom}",
            ha="center",
            va="bottom",
            fontsize=11,
            color="#111111",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Percent of decisive trials", fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_title(
        f"Did they prefer simpler or shorter? · {tsn}", fontsize=13, pad=12
    )
    ax.grid(True, axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper right", frameon=True, fontsize=9, edgecolor="#dddddd")
    fig.text(
        0.5,
        0.01,
        f"{enc_note}  ·  error bars = 95% Wilson CI  ·  ties excluded",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_offered_pairs(
    rows: Sequence[Mapping[str, object]],
    *,
    encoding: str,
    tsn: object,
    out: Path,
) -> None:
    """Per-trial change in path length vs complexity of the chosen path.

    Y = ΔL = L_chosen − L_unchosen (negative = chose shorter).
    X = I(S;A) of the chosen path.
    """
    if encoding == "ego":
        xlabel = r"Chosen path $I(S;A)$ (egocentric, nats)"
        enc_note = "egocentric"
        chosen_i = [float(r["chosen_ego_nats"]) for r in rows]
    else:
        xlabel = r"Chosen path $I(S;A)$ (allocentric, nats)"
        enc_note = "allocentric"
        chosen_i = [float(r["chosen_allo_nats"]) for r in rows]

    delta_l = [float(r["chosen_len"]) - float(r["unchosen_len"]) for r in rows]
    n = len(rows)
    mean_x = sum(chosen_i) / n
    mean_y = sum(delta_l) / n

    fig, ax = plt.subplots(figsize=(7.2, 5.8), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax.axhline(0.0, color="#9ca3af", linestyle="--", linewidth=1.2, zorder=1)

    shorter_x = [x for x, d in zip(chosen_i, delta_l) if d < 0]
    shorter_y = [d for d in delta_l if d < 0]
    longer_x = [x for x, d in zip(chosen_i, delta_l) if d > 0]
    longer_y = [d for d in delta_l if d > 0]
    tie_x = [x for x, d in zip(chosen_i, delta_l) if d == 0]
    tie_y = [d for d in delta_l if d == 0]

    sx, sy = _spread_overlaps(shorter_x, shorter_y, scale=0.04)
    lx, ly = _spread_overlaps(longer_x, longer_y, scale=0.04)
    tx, ty = _spread_overlaps(tie_x, tie_y, scale=0.04)

    if sx:
        ax.scatter(
            sx,
            sy,
            s=78,
            c="#1f4fd6",
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
            label=f"Chose shorter (n={len(shorter_x)})",
        )
    if lx:
        ax.scatter(
            lx,
            ly,
            s=78,
            c="#d97706",
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
            label=f"Chose longer (n={len(longer_x)})",
        )
    if tx:
        ax.scatter(
            tx,
            ty,
            s=78,
            facecolors="white",
            edgecolors="#6b7280",
            linewidths=1.3,
            zorder=3,
            label=f"Tie (n={len(tie_x)})",
        )

    ax.scatter(
        [mean_x],
        [mean_y],
        s=160,
        marker="X",
        c="#111111",
        zorder=5,
        label=f"Mean (I={mean_x:.2f}, ΔL={mean_y:+.1f})",
    )

    x_lo = min(chosen_i) - 0.08
    x_hi = max(chosen_i) + 0.08
    ax.set_xlim(x_lo, x_hi)
    y_ext = max(abs(v) for v in delta_l) if delta_l else 1.0
    ax.set_ylim(-y_ext * 1.15 - 0.4, y_ext * 1.15 + 0.4)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(r"$\Delta$ path length (moves)", fontsize=11)
    ax.set_title(
        f"Change in path length by chosen complexity · {tsn}",
        fontsize=13,
        pad=12,
    )
    ax.text(
        0.98,
        0.97,
        "ΔL > 0: longer",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#d97706",
    )
    ax.text(
        0.98,
        0.03,
        "ΔL < 0: shorter",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#1f4fd6",
    )
    ax.legend(loc="best", frameon=True, fontsize=9, edgecolor="#dddddd")
    fig.text(
        0.5,
        0.01,
        f"Each point = one trial  ·  ΔL = L_chosen − L_unchosen  ·  I is {enc_note}",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_mean_complexity_bars(
    rows: Sequence[Mapping[str, object]],
    *,
    encoding: str,
    tsn: object,
    out: Path,
) -> None:
    """Bar chart of mean chosen vs mean unchosen policy complexity."""
    import numpy as np

    if encoding == "ego":
        chosen = [float(r["chosen_ego_nats"]) for r in rows]
        unchosen = [float(r["unchosen_ego_nats"]) for r in rows]
        ylabel = r"Mean policy complexity $I(S;A)$ (egocentric, nats)"
        enc_note = "egocentric"
    else:
        chosen = [float(r["chosen_allo_nats"]) for r in rows]
        unchosen = [float(r["unchosen_allo_nats"]) for r in rows]
        ylabel = r"Mean policy complexity $I(S;A)$ (allocentric, nats)"
        enc_note = "allocentric"

    means = []
    yerr = []
    for vals in (chosen, unchosen):
        mean, half, _ = _mean_ci(vals)
        means.append(mean)
        yerr.append(half)

    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=160)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    labels = ["Chosen", "Unchosen"]
    colors = ("#1f4fd6", "#9ca3af")
    x = np.arange(2)
    bars = ax.bar(
        x,
        means,
        width=0.58,
        color=colors,
        edgecolor="white",
        linewidth=1.0,
        yerr=yerr,
        error_kw={
            "ecolor": "#111111",
            "capsize": 6,
            "elinewidth": 1.3,
            "capthick": 1.3,
        },
        zorder=3,
    )
    for bar, mean, err, vals in zip(bars, means, yerr, (chosen, unchosen)):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            mean + err + 0.03,
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=12,
            color="#111111",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=11)
    ymax = max(m + e for m, e in zip(means, yerr))
    ax.set_ylim(0, ymax * 1.25 + 0.05)
    ax.set_title(
        f"Mean chosen vs unchosen complexity · {tsn}",
        fontsize=13,
        pad=12,
    )
    delta = means[0] - means[1]
    ax.text(
        0.98,
        0.97,
        f"Δ (chosen − unchosen) = {delta:+.3f} nats\nn = {len(rows)} trials",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color="#333333",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": "#dddddd",
            "alpha": 0.95,
        },
    )
    fig.text(
        0.5,
        0.01,
        f"{enc_note} $I(S;A)$  ·  error bars = 95% CI",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def plot_pick_rt(
    rows: Sequence[Mapping[str, object]],
    *,
    encoding: str,
    tsn: object,
    out: Path,
) -> None:
    """Pick RT against how large the length / complexity gap was."""
    import numpy as np

    if encoding == "ego":
        chosen_key, unchosen_key = "chosen_ego_nats", "unchosen_ego_nats"
        i_label = r"$|\Delta I(S;A)|$ ego (nats)"
    else:
        chosen_key, unchosen_key = "chosen_allo_nats", "unchosen_allo_nats"
        i_label = r"$|\Delta I(S;A)|$ allo (nats)"

    usable = [r for r in rows if r.get("pick_rt") is not None]
    if not usable:
        raise SystemExit("no pick_rt values to plot")

    types = [str(r["trial_type"]) for r in usable]
    abs_di = [abs(float(r[chosen_key]) - float(r[unchosen_key])) for r in usable]
    abs_dl = [abs(float(r["chosen_len"]) - float(r["unchosen_len"])) for r in usable]
    rts = [float(r["pick_rt"]) for r in usable]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.6), dpi=160)
    fig.patch.set_facecolor("white")
    panels = (
        (axes[0], abs_di, i_label),
        (axes[1], abs_dl, r"$|\Delta$ length$|$ (moves)"),
    )
    for ax, xs, xlabel in panels:
        ax.set_facecolor("white")
        ax.grid(True, color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for name in _group_order(types):
            idxs = [i for i, t in enumerate(types) if t == name]
            color, marker, label = _TYPE_STYLE.get(
                name, ("#555555", "D", name.capitalize())
            )
            ax.scatter(
                [xs[i] for i in idxs],
                [rts[i] for i in idxs],
                s=64,
                alpha=0.9,
                c=color,
                marker=marker,
                edgecolors="white",
                linewidths=0.8,
                label=f"{label} (n={len(idxs)})" if ax is axes[0] else None,
            )
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Pick RT (ms)", fontsize=10)

    # Light trend line on pooled data for each panel.
    for ax, xs, _xlabel in panels:
        if len(xs) >= 2:
            coef = np.polyfit(xs, rts, 1)
            grid = np.linspace(min(xs), max(xs), 50)
            ax.plot(
                grid,
                np.poly1d(coef)(grid),
                color="#444444",
                linestyle="--",
                linewidth=1.0,
                alpha=0.7,
                label="Linear fit" if ax is axes[0] else None,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(4, len(handles)),
        frameon=True,
        edgecolor="#dddddd",
        bbox_to_anchor=(0.5, 1.04),
        fontsize=9,
    )
    fig.suptitle(f"Decision time vs option gap · {tsn}", fontsize=13, y=1.10)
    fig.text(
        0.5,
        0.01,
        "Each point = one trial  ·  pick RT = time to first path selection",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Session JSON (default: newest completed path-choice export)",
    )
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
        help="Output directory for CSV and figures",
    )
    parser.add_argument(
        "--encoding",
        choices=("ego", "allo"),
        default="ego",
        help="Complexity encoding for the primary figures (default: ego)",
    )
    parser.add_argument(
        "--cohort",
        action="store_true",
        help="Pool all completed path-choice-v1 pilots (≥30 choice trials)",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Figure subtitle (default: Pilot · N players for --cohort, else participant id)",
    )
    parser.add_argument(
        "--all-figures",
        action="store_true",
        help="Also write exploratory scatters (complexity, length, deltas, …)",
    )
    args = parser.parse_args(argv)

    if args.cohort and args.log is not None:
        raise SystemExit("Use either --cohort or --log, not both")

    if args.cohort:
        rows, participants = cohort_path_choice_rows(args.data_dir)
        label = args.label or f"Pilot · {len(participants)} players"
        stem = "path-choice-complexity-pilot"
        print(f"cohort players={len(participants)}  n_choice_trials={len(rows)}")
        print("participants=" + ", ".join(participants))
    else:
        log_path = args.log or newest_path_choice_log(args.data_dir)
        session = json.loads(log_path.read_text(encoding="utf-8"))
        rows = trial_complexity_rows(session)
        if not rows:
            raise SystemExit(f"No choosable trials in {log_path}")
        participant = session.get("participant_index") or session.get("participantIndex")
        score = session.get("score")
        label = args.label or str(participant)
        stem = f"path-choice-complexity-{participant}"
        print(f"log={log_path.name}")
        print(f"participant={participant}  score={score}  n_choice_trials={len(rows)}")

    mean_chosen_allo = sum(float(r["chosen_allo_nats"]) for r in rows) / len(rows)
    mean_chosen_ego = sum(float(r["chosen_ego_nats"]) for r in rows) / len(rows)
    mean_unchosen_allo = sum(float(r["unchosen_allo_nats"]) for r in rows) / len(rows)
    mean_unchosen_ego = sum(float(r["unchosen_ego_nats"]) for r in rows) / len(rows)
    print(
        "mean Lai I(S;A) / C^π (nats): "
        f"chosen allo={mean_chosen_allo:.4f} ego={mean_chosen_ego:.4f}; "
        f"unchosen allo={mean_unchosen_allo:.4f} ego={mean_unchosen_ego:.4f}"
    )

    csv_path = args.out_dir / f"{stem}.csv"
    write_csv(rows, csv_path)
    print(f"wrote {csv_path}")

    rates_png = args.out_dir / f"{stem}-rates.png"
    plot_choice_rates(
        rows,
        encoding=args.encoding,
        tsn=label,
        out=rates_png,
    )
    print(f"wrote {rates_png}")

    mean_bars_png = args.out_dir / f"{stem}-mean-complexity.png"
    plot_mean_complexity_bars(
        rows,
        encoding=args.encoding,
        tsn=label,
        out=mean_bars_png,
    )
    print(f"wrote {mean_bars_png}")

    offered_png = args.out_dir / f"{stem}-offered.png"
    plot_offered_pairs(
        rows,
        encoding=args.encoding,
        tsn=label,
        out=offered_png,
    )
    print(f"wrote {offered_png}")

    if args.all_figures:
        trial_types = [str(r["trial_type"]) for r in rows]
        enc = "egocentric" if args.encoding == "ego" else "allocentric"
        if args.encoding == "ego":
            cx = [float(r["unchosen_ego_nats"]) for r in rows]
            cy = [float(r["chosen_ego_nats"]) for r in rows]
        else:
            cx = [float(r["unchosen_allo_nats"]) for r in rows]
            cy = [float(r["chosen_allo_nats"]) for r in rows]

        complexity_png = args.out_dir / f"{stem}-complexity.png"
        _scatter(
            cx,
            cy,
            xlabel=rf"Unchosen {enc} $I(S;A)$ (nats)",
            ylabel=rf"Chosen {enc} $I(S;A)$ (nats)",
            title=rf"Policy complexity $I(S;A)$ · {label}",
            out=complexity_png,
            trial_types=trial_types,
            above_label="Chose more complex",
            below_label="Chose simpler",
        )
        print(f"wrote {complexity_png}")

        length_png = args.out_dir / f"{stem}-length.png"
        _scatter(
            [float(r["unchosen_len"]) for r in rows],
            [float(r["chosen_len"]) for r in rows],
            xlabel="Unchosen path length (moves)",
            ylabel="Chosen path length (moves)",
            title=f"Path length · {label}",
            out=length_png,
            trial_types=trial_types,
            discrete=True,
            above_label="Chose longer",
            below_label="Chose shorter",
        )
        print(f"wrote {length_png}")

        deltas_png = args.out_dir / f"{stem}-deltas.png"
        plot_difference_scores(
            rows,
            encoding=args.encoding,
            tsn=label,
            out=deltas_png,
        )
        print(f"wrote {deltas_png}")

        tradeoff_png = args.out_dir / f"{stem}-tradeoff.png"
        plot_tradeoff_plane(
            rows,
            encoding=args.encoding,
            tsn=label,
            out=tradeoff_png,
        )
        print(f"wrote {tradeoff_png}")

        rt_png = args.out_dir / f"{stem}-pick-rt.png"
        plot_pick_rt(
            rows,
            encoding=args.encoding,
            tsn=label,
            out=rt_png,
        )
        print(f"wrote {rt_png}")

    if args.encoding == "ego":
        n_simple = sum(
            1
            for r in rows
            if float(r["chosen_ego_nats"]) < float(r["unchosen_ego_nats"])
        )
    else:
        n_simple = sum(
            1
            for r in rows
            if float(r["chosen_allo_nats"]) < float(r["unchosen_allo_nats"])
        )
    n_short = sum(1 for r in rows if float(r["chosen_len"]) < float(r["unchosen_len"]))
    n = len(rows)
    print(
        f"overall: simpler={100 * n_simple / n:.0f}%, "
        f"shorter={100 * n_short / n:.0f}% (n={n})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

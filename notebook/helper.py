"""Choice models from Lai & Gershman (2024).

Standard RL is softmax Q-learning. AdaptiveCapacity and Hybrid are the
capacity-limited actor-critic (their Adaptive: Capacity and Adaptive:
Capacity-Value models). RLWM is the Collins & Frank mixture they use as a
comparison. Equation numbers refer to that paper. The fixed smoothing rates
match the published code: cost and average reward both use 0.01.

``update`` applies the reward to the action drawn by the latest ``get_move``
on that same state. States and actions are 0-based indexes.

Session logs live in ``../Data`` relative to this file. Use ``load_session``
or ``load_sessions`` to read them. Those dicts are not ``Payload`` objects.
"""

from __future__ import annotations

import json
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

# Published fixed rates (actor_critic_lik_rt.m). Not free parameters.
_COST_LEARNING_RATE = 0.01
_REWARD_LEARNING_RATE = 0.01
_BETA_MIN = 0.1
_BETA_MAX = 30.0
_LOG_FLOOR = 1e-12

_NOTEBOOK_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _NOTEBOOK_DIR.parent
DATA_DIR = _PROJECT_ROOT / "Data"

_SESSION_META_KEYS = (
    "participantIndex",
    "participant_index",
    "seed",
    "phase",
    "completed",
    "clientSessionId",
)


def load_session(path: str | Path) -> dict[str, Any]:
    """Load one maze-pilot session JSON into a dict.

    Paths may be absolute, relative to the process cwd, or a bare filename
    under ``DATA_DIR`` (for example ``maze-pilot-log-42-999003.json``).

    Returns:
        Session fields such as ``participantIndex``, ``seed``, ``phase``,
        ``trials``, and ``moves``.
    """
    resolved = Path(path)
    if not resolved.is_file():
        candidate = DATA_DIR / resolved.name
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
    root = DATA_DIR if data_dir is None else Path(data_dir)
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
    for key in _SESSION_META_KEYS:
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


# First-choice coding for maze-pilot BIC / NLL comparison.
CHOICE_ACTIONS: tuple[str, ...] = ("learned", "shortcut", "other")
CHOICE_INDEX: dict[str, int] = {
    name: index for index, name in enumerate(CHOICE_ACTIONS)
}


def bic(nll_value: float, k: int, n_samples: int) -> float:
    """Bayesian Information Criterion: ``2 * NLL + k * log(n)``."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if k < 0:
        raise ValueError("k must be non-negative")
    return 2.0 * nll_value + k * math.log(n_samples)


def change_in_bic(bic_reference: float, bic_other: float) -> float:
    """``bic_other - bic_reference``. Positive means ``bic_other`` is worse."""
    return bic_other - bic_reference


def nll(probability: float) -> float:
    """Negative log probability of one observed action, floored at ``_LOG_FLOOR``."""
    return -math.log(max(probability, _LOG_FLOOR))


def choice_trials_from_sessions(
    sessions: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    state_key: str = "kind",
) -> tuple[list[tuple[int, int, float]], list[str]]:
    """Convert logged first choices into ``(state, action, reward)`` trials.

    Skips timeouts and unknown choices. ``state_key`` selects the trial field
    used as the discrete state (default ``kind``). Reward is ``1`` when the
    trial reached the goal, else ``0``.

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
            choice = trial.get("firstChoice")
            if choice not in CHOICE_INDEX:
                continue
            raw_state = trial.get(state_key)
            if raw_state is None:
                continue
            label = str(raw_state)
            if label not in label_index:
                label_index[label] = len(labels)
                labels.append(label)
            reward = 1.0 if trial.get("reachedGoal") else 0.0
            trials.append((label_index[label], CHOICE_INDEX[str(choice)], reward))
    return trials, labels


def _state_probs(
    trials: Sequence[tuple[int, int, float]],
    n_states: int,
) -> list[float]:
    """Empirical P(s) over a trial list."""
    counts = [0] * n_states
    for state, _action, _reward in trials:
        counts[state] += 1
    n = max(len(trials), 1)
    return [count / n for count in counts]


def score_nll(
    policy: Policy,
    trials: Sequence[tuple[int, int, float]],
    *,
    state_probs: Sequence[float] | None = None,
) -> float:
    """Sum ``-log pi(a | s)`` over observed trials, updating after each choice.

    ``trials`` are ``(state, action, reward)`` with 0-based indexes. The policy
    is reset before scoring. Pass ``state_probs`` to skip recomputing frequencies
    on every optimizer step.
    """
    if not trials:
        return 0.0
    n_states = policy.payload.n_states
    n_actions = policy.payload.n_actions
    probs_s = (
        list(state_probs) if state_probs is not None else _state_probs(trials, n_states)
    )
    policy.reset()
    # Reuse one Payload to avoid per-trial allocation in the optimizer hot path.
    payload = Payload(0, n_states, n_actions, probs_s[0])
    total = 0.0
    remember = policy._remember
    update = policy.update
    action_probabilities = policy.action_probabilities
    for state, action, reward in trials:
        payload.state = state
        payload.state_probability = probs_s[state]
        probabilities = action_probabilities(payload)
        total -= math.log(probabilities[action])
        remember(payload, Move(action, probabilities[action]))
        update(payload, reward)
    return total


def _clip_params(
    values: Sequence[float], bounds: Sequence[tuple[float, float]]
) -> list[float]:
    return [
        min(max(float(value), low), high) for value, (low, high) in zip(values, bounds)
    ]


def _fresh_payload(n_states: int, n_actions: int) -> Payload:
    return Payload(0, n_states, n_actions, 1.0 / max(n_states, 1))


def _set_params(policy: Policy, name: str, params: Sequence[float]) -> None:
    """Write free parameters onto an existing policy instance."""
    if name == "StandardRL":
        policy.beta, policy.learning_rate = params  # type: ignore[attr-defined]
    elif name == "AdaptiveCapacity":
        (
            policy.capacity,
            policy.beta,
            policy.learning_rate_policy,
            policy.learning_rate_value,
            policy.learning_rate_marginal,
            policy.learning_rate_beta,
        ) = params  # type: ignore[attr-defined]
        policy._beta_init = policy.beta  # type: ignore[attr-defined]
    elif name == "Hybrid":
        (
            policy.capacity,
            policy.aspiration,
            policy.beta,
            policy.learning_rate_policy,
            policy.learning_rate_value,
            policy.learning_rate_marginal,
            policy.learning_rate_beta,
        ) = params  # type: ignore[attr-defined]
        policy._beta_init = policy.beta  # type: ignore[attr-defined]
    elif name == "RLWM":
        (
            policy.capacity,
            policy.rho,
            policy.learning_rate,
            policy.decay,
            policy.negative_learning_scale,
        ) = params  # type: ignore[attr-defined]
    else:
        raise KeyError(f"unknown policy {name!r}")


_POLICY_SPEC_CACHE: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}


def _policy_specs(
    n_states: int,
    n_actions: int,
) -> dict[str, dict[str, Any]]:
    """Free-parameter layouts for the four choice models (choice likelihood only)."""
    key = (n_states, n_actions)
    cached = _POLICY_SPEC_CACHE.get(key)
    if cached is not None:
        return cached

    def standard(params: Sequence[float]) -> Policy:
        beta, alpha = params
        return StandardRL(
            _fresh_payload(n_states, n_actions), beta=beta, learning_rate=alpha
        )

    def capacity(params: Sequence[float]) -> Policy:
        capacity, beta, a_theta, a_v, a_p, a_beta = params
        return AdaptiveCapacity(
            _fresh_payload(n_states, n_actions),
            capacity=capacity,
            beta=beta,
            learning_rate_policy=a_theta,
            learning_rate_value=a_v,
            learning_rate_marginal=a_p,
            learning_rate_beta=a_beta,
        )

    def hybrid(params: Sequence[float]) -> Policy:
        capacity, aspiration, beta, a_theta, a_v, a_p, a_beta = params
        return Hybrid(
            _fresh_payload(n_states, n_actions),
            capacity=capacity,
            aspiration=aspiration,
            beta=beta,
            learning_rate_policy=a_theta,
            learning_rate_value=a_v,
            learning_rate_marginal=a_p,
            learning_rate_beta=a_beta,
        )

    def rlwm(params: Sequence[float]) -> Policy:
        capacity, rho, alpha, decay, gamma = params
        return RLWM(
            _fresh_payload(n_states, n_actions),
            capacity=capacity,
            rho=rho,
            beta_rl=50.0,
            beta_wm=50.0,
            learning_rate=alpha,
            decay=decay,
            negative_learning_scale=gamma,
        )

    specs = {
        "StandardRL": {
            "k": 2,
            "x0": [5.0, 0.3],
            "bounds": [(1.0, 30.0), (0.01, 0.99)],
            "build": standard,
        },
        "AdaptiveCapacity": {
            "k": 6,
            "x0": [1.0, 2.0, 0.3, 0.3, 0.1, 0.1],
            "bounds": [
                (0.01, 3.0),
                (1.0, 10.0),
                (0.01, 0.99),
                (0.01, 0.99),
                (0.01, 0.99),
                (0.01, 0.99),
            ],
            "build": capacity,
        },
        "Hybrid": {
            "k": 7,
            "x0": [1.0, 0.6, 2.0, 0.3, 0.3, 0.1, 0.1],
            "bounds": [
                (0.01, 3.0),
                (0.0, 1.0),
                (1.0, 10.0),
                (0.01, 0.99),
                (0.01, 0.99),
                (0.01, 0.99),
                (0.01, 0.99),
            ],
            "build": hybrid,
        },
        "RLWM": {
            "k": 5,
            "x0": [3.0, 0.5, 0.3, 0.1, 0.5],
            "bounds": [
                (2.0, 5.0),
                (0.01, 0.99),
                (0.01, 0.99),
                (0.01, 0.99),
                (0.01, 0.99),
            ],
            "build": rlwm,
        },
    }
    _POLICY_SPEC_CACHE[key] = specs
    return specs


def fit_policy(
    name: str,
    trials: Sequence[tuple[int, int, float]],
    *,
    n_states: int,
    n_actions: int = len(CHOICE_ACTIONS),
    restarts: int = 1,
    maxiter: int = 40,
) -> dict[str, Any]:
    """Maximum-likelihood fit of one named policy; return NLL, BIC, and params.

    Reuses one policy instance across optimizer steps, precomputes state
    frequencies, and caps L-BFGS-B iterations for speed.
    """
    from scipy.optimize import minimize

    specs = _policy_specs(n_states, n_actions)
    if name not in specs:
        raise KeyError(f"unknown policy {name!r}")
    if not trials:
        raise ValueError("trials is empty")

    spec = specs[name]
    bounds = spec["bounds"]
    probs_s = _state_probs(trials, n_states)
    policy = spec["build"](spec["x0"])
    rng = random.Random(0)

    def objective(raw: Sequence[float]) -> float:
        params = _clip_params(raw, bounds)
        _set_params(policy, name, params)
        return score_nll(policy, trials, state_probs=probs_s)

    starts = [list(spec["x0"])]
    for _ in range(max(0, restarts)):
        starts.append([rng.uniform(low, high) for low, high in bounds])

    best: dict[str, Any] | None = None
    options = {"maxiter": maxiter, "ftol": 1e-4}
    for start in starts:
        result = minimize(
            objective,
            x0=start,
            method="L-BFGS-B",
            bounds=bounds,
            options=options,
        )
        params = _clip_params(result.x, bounds)
        nll_value = float(result.fun)
        if best is None or nll_value < float(best["nll"]):
            n_samples = len(trials)
            k = int(spec["k"])
            best = {
                "model": name,
                "nll": nll_value,
                "k": k,
                "n": n_samples,
                "bic": bic(nll_value, k, n_samples),
                "params": params,
                "success": bool(result.success),
            }
    assert best is not None
    return best


def compare_policies(
    sessions: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    state_key: str = "kind",
    models: Sequence[str] | None = None,
    restarts: int = 1,
    maxiter: int = 40,
):
    """Fit the four policies to first-choice data and rank them by BIC.

    Fits run in parallel across models. Returns a ``pandas.DataFrame`` with
    ``nll``, ``k``, ``bic``, and ``delta_bic`` relative to the best BIC.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    trials, labels = choice_trials_from_sessions(sessions, state_key=state_key)
    if not trials:
        raise ValueError("no scored first-choice trials found")
    n_states = len(labels)
    n_actions = len(CHOICE_ACTIONS)
    names = (
        list(models) if models is not None else list(_policy_specs(n_states, n_actions))
    )

    def _fit(name: str) -> dict[str, Any]:
        return fit_policy(
            name,
            trials,
            n_states=n_states,
            n_actions=n_actions,
            restarts=restarts,
            maxiter=maxiter,
        )

    with ThreadPoolExecutor(max_workers=min(4, len(names))) as pool:
        rows = list(pool.map(_fit, names))
    frame = pd.DataFrame(rows).sort_values("bic").reset_index(drop=True)
    best = float(frame["bic"].iloc[0])
    frame["delta_bic"] = frame["bic"].map(
        lambda value: change_in_bic(best, float(value))
    )
    frame["states"] = ", ".join(labels)
    return frame


def empirical_reward_table(
    trials: Sequence[tuple[int, int, float]],
    *,
    n_states: int,
    n_actions: int = len(CHOICE_ACTIONS),
) -> list[list[float]]:
    """Laplace-smoothed P(r = 1 | s, a) from observed choice trials."""
    wins = [[0.0] * n_actions for _ in range(n_states)]
    counts = [[0] * n_actions for _ in range(n_states)]
    for state, action, reward in trials:
        wins[state][action] += float(reward)
        counts[state][action] += 1
    return [
        [
            (wins[state][action] + 1.0) / (counts[state][action] + 2.0)
            for action in range(n_actions)
        ]
        for state in range(n_states)
    ]


def simulate_trials(
    policy: Policy,
    state_sequence: Sequence[int],
    reward_table: Sequence[Sequence[float]],
    *,
    rng: random.Random | None = None,
    state_probs: Sequence[float] | None = None,
) -> list[tuple[int, int, float]]:
    """Roll out ``policy`` on a fixed state sequence; sample binary rewards.

    ``reward_table[s][a]`` is P(r = 1 | s, a). The policy is reset first.
    """
    sampler = rng if rng is not None else random.Random()
    n_states = policy.payload.n_states
    n_actions = policy.payload.n_actions
    if not state_sequence:
        return []
    if state_probs is None:
        counts = [0] * n_states
        for state in state_sequence:
            counts[state] += 1
        n = len(state_sequence)
        probs_s = [count / n for count in counts]
    else:
        probs_s = list(state_probs)
    policy.reset()
    payload = Payload(0, n_states, n_actions, probs_s[0])
    simulated: list[tuple[int, int, float]] = []
    for state in state_sequence:
        payload.state = state
        payload.state_probability = probs_s[state]
        move = policy.get_move(payload)
        probability = float(reward_table[state][move.action])
        reward = 1.0 if sampler.random() < probability else 0.0
        policy.update(payload, reward)
        simulated.append((state, move.action, reward))
    return simulated


def model_recovery(
    sessions: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    state_key: str = "kind",
    models: Sequence[str] | None = None,
    n_replicas: int = 5,
    restarts: int = 1,
    maxiter: int = 40,
    seed: int = 0,
):
    """Confusion matrix: true generating model vs BIC-winning recovered model.

    Uses one flat thread pool (no nested executors) so Jupyter does not hang.
    For each candidate model, fit on real first-choice data, simulate
    ``n_replicas`` datasets with the same state sequence, refit every model,
    and count BIC winners.

    Returns:
        A square ``pandas.DataFrame``. Rows are true models, columns are
        recovered models, values are recovery rates in ``[0, 1]``.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd

    trials, labels = choice_trials_from_sessions(sessions, state_key=state_key)
    if not trials:
        raise ValueError("no scored first-choice trials found")
    n_states = len(labels)
    n_actions = len(CHOICE_ACTIONS)
    specs = _policy_specs(n_states, n_actions)
    if models is None:
        names = list(specs)
    else:
        names = list(models)
        unknown = [name for name in names if name not in specs]
        if unknown:
            raise KeyError(f"unknown model(s) {unknown}; choose from {sorted(specs)}")
        if len(names) < 1:
            raise ValueError("models must contain at least one name")
    reward_table = empirical_reward_table(
        trials, n_states=n_states, n_actions=n_actions
    )
    state_sequence = [state for state, _action, _reward in trials]
    probs_s = _state_probs(trials, n_states)
    rng = random.Random(seed)

    def _fit(name: str, data: Sequence[tuple[int, int, float]]) -> dict[str, Any]:
        return fit_policy(
            name,
            data,
            n_states=n_states,
            n_actions=n_actions,
            restarts=restarts,
            maxiter=maxiter,
        )

    with ThreadPoolExecutor(max_workers=min(4, len(names))) as pool:
        fitted_rows = list(pool.map(lambda name: _fit(name, trials), names))
    fitted = {row["model"]: row for row in fitted_rows}

    # Build simulated datasets with a single RNG stream for reproducibility.
    simulated_jobs: list[tuple[int, str, list[tuple[int, int, float]]]] = []
    job_id = 0
    for true_name in names:
        params = fitted[true_name]["params"]
        for _ in range(n_replicas):
            policy = specs[true_name]["build"](params)
            simulated = simulate_trials(
                policy,
                state_sequence,
                reward_table,
                rng=rng,
                state_probs=probs_s,
            )
            simulated_jobs.append((job_id, true_name, simulated))
            job_id += 1

    # Flat fit tasks: (job_id, true_name, candidate, simulated).
    fit_tasks: list[tuple[int, str, str, list[tuple[int, int, float]]]] = [
        (job, true_name, candidate, simulated)
        for job, true_name, simulated in simulated_jobs
        for candidate in names
    ]

    def _fit_task(
        task: tuple[int, str, str, list[tuple[int, int, float]]],
    ) -> tuple[int, str, str, float]:
        job, true_name, candidate, simulated = task
        row = _fit(candidate, simulated)
        return job, true_name, candidate, float(row["bic"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        fit_rows = list(pool.map(_fit_task, fit_tasks))

    best_by_job: dict[int, tuple[str, str, float]] = {}
    for job, true_name, candidate, bic_value in fit_rows:
        current = best_by_job.get(job)
        if current is None or bic_value < current[2]:
            best_by_job[job] = (true_name, candidate, bic_value)

    counts = {true: {recovered: 0 for recovered in names} for true in names}
    for true_name, winner, _bic_value in best_by_job.values():
        counts[true_name][winner] += 1

    rates = {
        true: {recovered: counts[true][recovered] / n_replicas for recovered in names}
        for true in names
    }
    matrix = pd.DataFrame(rates).T
    return matrix.reindex(index=names, columns=names).astype(float)


def plot_model_recovery(
    recovery,
    ax=None,
    *,
    models: Sequence[str] | None = None,
    title: str = "Model recovery rate",
):
    """Plot a recovery confusion matrix from ``model_recovery``.

    Rows are true generating models; columns are BIC-winning recovered models.
    Pass ``models`` to plot a subset, for example
    ``models=["StandardRL", "Hybrid"]``. Cell text uses light/dark contrast
    from the underlying rate.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if recovery is None or getattr(recovery, "empty", False):
        raise ValueError("recovery matrix is empty")

    if models is None:
        names = [str(name) for name in recovery.index]
    else:
        names = [str(name) for name in models]
        if not names:
            raise ValueError("models must contain at least one name")
        missing = [
            name
            for name in names
            if name not in recovery.index or name not in recovery.columns
        ]
        if missing:
            raise KeyError(
                f"model(s) {missing} not in recovery matrix; "
                f"available={list(recovery.index)}"
            )
        recovery = recovery.loc[names, names]

    # Force a dense float array in index/column order (avoids pandas/imshow quirks).
    matrix = np.asarray(
        recovery.reindex(index=names, columns=names),
        dtype=float,
    )
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"expected square recovery matrix, got shape {matrix.shape}")

    owned = ax is None
    if owned:
        _, ax = plt.subplots(figsize=(7.0, 5.8))

    image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    ticks = range(len(names))
    ax.set_xticks(list(ticks))
    ax.set_yticks(list(ticks))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Recovered model (lowest BIC)")
    ax.set_ylabel("True generating model")
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            rate = float(matrix[i, j])
            color = "white" if rate >= 0.55 else "black"
            ax.text(
                j,
                i,
                f"{rate:.0%}",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    colorbar = ax.figure.colorbar(
        image, ax=ax, fraction=0.046, pad=0.04, label="P(recover)"
    )
    colorbar.ax.set_ylim(0.0, 1.0)
    ax.set_xlim(-0.5, matrix.shape[1] - 0.5)
    ax.set_ylim(matrix.shape[0] - 0.5, -0.5)

    if owned:
        ax.figure.tight_layout()
        plt.show()
    return ax, matrix


class Payload:
    """One trial's state, before the reward is observed.

    ``state`` is the current stimulus index. ``n_states`` is the block set
    size. ``n_actions`` is the number of actions in this state.
    ``state_probability`` is P(s), used for expected reward and for the
    marginal action distribution.
    """

    def __init__(
        self,
        state: int,
        n_states: int,
        n_actions: int,
        state_probability: float,
    ) -> None:
        self.state = state
        self.n_states = n_states
        self.n_actions = n_actions
        self.state_probability = state_probability


class Move:
    """Action drawn from a policy on one trial.

    ``probability`` is pi(a | s) for the chosen action. ``response_time`` is
    optional and only needed when the model also predicts RT.
    """

    def __init__(
        self,
        action: int,
        probability: float,
        response_time: float | None = None,
    ) -> None:
        self.action = action
        self.probability = probability
        self.response_time = response_time


def softmax(x: list[float]) -> list[float]:
    """Return a probability distribution from unnormalized scores.

    Subtract the max score before exponentiating so large values do not
    overflow. A row of non-finite or all-zero weights becomes uniform.
    Probabilities are floored at ``_LOG_FLOOR`` and renormalized so NLL
    never sees an exact zero.
    """
    if not x:
        return []
    finite = [score for score in x if math.isfinite(score)]
    peak = max(finite) if finite else 0.0
    weights = [math.exp(score - peak) if math.isfinite(score) else 0.0 for score in x]
    total = sum(weights)
    if total <= 0.0:
        share = 1.0 / len(x)
        return [share] * len(x)
    probabilities = [weight / total for weight in weights]
    floored = [max(probability, _LOG_FLOOR) for probability in probabilities]
    norm = sum(floored)
    return [probability / norm for probability in floored]


def _sample(probabilities: list[float]) -> int:
    """Draw an index from a discrete distribution."""
    if not probabilities:
        raise ValueError("cannot sample from an empty action set")
    threshold = random.random()
    cumulative = 0.0
    last = len(probabilities) - 1
    for action, probability in enumerate(probabilities):
        cumulative += probability
        if threshold <= cumulative or action == last:
            return action
    return last


def _ln(probability: float) -> float:
    """Natural log, floored so a zero probability cannot yield -inf."""
    return math.log(max(probability, _LOG_FLOOR))


def _clip_beta(beta: float) -> float:
    """Keep beta inside the range used by the published simulations."""
    return min(max(beta, _BETA_MIN), _BETA_MAX)


def _state_index(state: int, n_states: int) -> int:
    """Return ``state`` as an index, rejecting bools and out-of-range values."""
    if isinstance(state, bool):
        raise TypeError("state must be an integer index, not bool")
    try:
        index = state.__index__()
    except AttributeError as exc:
        raise TypeError("state must be an integer index") from exc
    if not 0 <= index < n_states:
        raise IndexError(f"state {index} is outside 0..{n_states - 1}")
    return index


class Policy(ABC):
    """Shared interface for a state-to-action policy that learns from reward."""

    def __init__(self, payload: Payload) -> None:
        self.payload = payload
        self._last_move: Move | None = None
        self._last_state: int | None = None
        self._p_s: list[float] = []

    def _prepare(self, n_states: int, n_actions: int) -> None:
        """Allocate per-state P(s) storage from the block dimensions."""
        if n_states < 1 or n_actions < 1:
            raise ValueError("n_states and n_actions must be positive")
        self._p_s = [0.0] * n_states
        self._last_move = None
        self._last_state = None
        self._observe(self.payload)

    def _observe(self, payload: Payload) -> int:
        """Record P(s) and return a validated state index.

        States that have not been passed in yet keep P(s) = 0, so they do
        not contribute to expected reward.
        """
        if (
            payload.n_states != len(self._p_s)
            or payload.n_actions != self.payload.n_actions
        ):
            raise ValueError("payload dimensions do not match this policy")
        state = _state_index(payload.state, payload.n_states)
        self._p_s[state] = payload.state_probability
        return state

    def _remember(self, payload: Payload, move: Move) -> Move:
        self._last_move = move
        self._last_state = payload.state
        return move

    def _consume_move(self, payload: Payload) -> Move:
        """Return the action just sampled for this state.

        ``update`` has no action argument, so the sample from ``get_move``
        is the action that receives the reward.
        """
        state = self._observe(payload)
        move = self._last_move
        if move is None or self._last_state != state:
            raise RuntimeError("call get_move for this state before update")
        if not 0 <= move.action < payload.n_actions:
            raise IndexError(
                f"action {move.action} is outside 0..{payload.n_actions - 1}"
            )
        self._last_move = None
        self._last_state = None
        return move

    @abstractmethod
    def get_move(self, payload: Payload) -> Move:
        """Sample one action from the current policy at ``payload.state``."""
        raise NotImplementedError

    @abstractmethod
    def expected_reward(self, payload: Payload) -> float:
        """Return the value of the current policy, weighting states by P(s).

        Unseen states contribute nothing until some call records their P(s).
        """
        raise NotImplementedError

    @abstractmethod
    def update(self, payload: Payload, reward: float) -> None:
        """Learn from the action last sampled for this state, and ``reward``."""
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Clear learned values so a new block starts from the prior."""
        raise NotImplementedError


class StandardRL(Policy):
    """Softmax over action values, with no marginal-action bias.

    This is the comparison model in Lai & Gershman Eq. 4 and Eqs. 26-28.
    Policy complexity is not penalized, and P(a) does not enter the policy.
    """

    def __init__(self, payload: Payload, *, beta: float, learning_rate: float) -> None:
        """Store inverse temperature ``beta`` and the value learning rate."""
        super().__init__(payload)
        self.beta = beta
        self.learning_rate = learning_rate
        self.q: list[list[float]] = []
        self.reset()

    def action_values(self, payload: Payload) -> list[float]:
        """Return Q(s, a) for every action in the current state."""
        state = self._observe(payload)
        return list(self.q[state])

    def action_probabilities(self, payload: Payload) -> list[float]:
        """Return softmax(beta * Q(s, a)). Do not add log P(a)."""
        values = self.action_values(payload)
        return softmax([self.beta * value for value in values])

    def get_move(self, payload: Payload) -> Move:
        """Sample an action from ``action_probabilities``."""
        probabilities = self.action_probabilities(payload)
        action = _sample(probabilities)
        return self._remember(payload, Move(action, probabilities[action]))

    def expected_reward(self, payload: Payload) -> float:
        """Return sum_s P(s) sum_a pi(a | s) Q(s, a) under the softmax policy."""
        self._observe(payload)
        total = 0.0
        n_actions = self.payload.n_actions
        for state, probability in enumerate(self._p_s):
            probe = Payload(state, payload.n_states, n_actions, probability)
            chosen = self.action_probabilities(probe)
            values = self.q[state]
            total += probability * sum(
                action_probability * value
                for action_probability, value in zip(chosen, values)
            )
        return total

    def update(self, payload: Payload, reward: float) -> None:
        """Move Q(s, a) toward ``reward`` by the reward prediction error.

        Only the sampled action is updated: Q <- Q + alpha * (r - Q).
        """
        move = self._consume_move(payload)
        state = _state_index(payload.state, payload.n_states)
        value = self.q[state][move.action]
        self.q[state][move.action] = value + self.learning_rate * (reward - value)

    def reset(self) -> None:
        """Reset action values to zero."""
        n_states = self.payload.n_states
        n_actions = self.payload.n_actions
        self.q = [[0.0] * n_actions for _ in range(n_states)]
        self._prepare(n_states, n_actions)


class _CompressedPolicy(Policy):
    """Actor-critic shared by the two capacity-limited policies.

    Scores ``theta`` play the role of Q in pi(a | s) ∝ exp(beta Q(s, a) + log P(a)).
    They are policy propensities, updated by the policy gradient (Eq. 17), not
    by a reward delta rule. The critic ``V`` is the baseline in the
    cost-sensitive prediction error (Eqs. 18-19).
    """

    def __init__(
        self,
        payload: Payload,
        *,
        capacity: float,
        beta: float,
        learning_rate_policy: float,
        learning_rate_value: float,
        learning_rate_marginal: float,
        learning_rate_beta: float,
    ) -> None:
        super().__init__(payload)
        self.capacity = capacity
        self._beta_init = beta
        self.beta = beta
        self.learning_rate_policy = learning_rate_policy
        self.learning_rate_value = learning_rate_value
        self.learning_rate_marginal = learning_rate_marginal
        self.learning_rate_beta = learning_rate_beta
        self.theta: list[list[float]] = []
        self.critic: list[float] = []
        self.marginal: list[float] = []
        self.estimated_cost = 0.0

    def action_values(self, payload: Payload) -> list[float]:
        """Return the learned score for each action in the current state."""
        state = self._observe(payload)
        return list(self.theta[state])

    def marginal_action_probabilities(self) -> list[float]:
        """Return P(a), the running marginal probability of each action."""
        return list(self.marginal)

    def action_probabilities(self, payload: Payload) -> list[float]:
        """Return softmax(beta * Q(s, a) + log P(a))."""
        values = self.action_values(payload)
        scores = [
            self.beta * value + _ln(probability)
            for value, probability in zip(values, self.marginal)
        ]
        return softmax(scores)

    def policy_cost(self, payload: Payload, move: Move) -> float:
        """Return the information cost of ``move``, log pi(a|s) - log P(a)."""
        probabilities = self.action_probabilities(payload)
        return _ln(probabilities[move.action]) - _ln(self.marginal[move.action])

    def get_move(self, payload: Payload) -> Move:
        """Sample an action from the compressed policy."""
        probabilities = self.action_probabilities(payload)
        action = _sample(probabilities)
        return self._remember(payload, Move(action, probabilities[action]))

    def expected_reward(self, payload: Payload) -> float:
        """Return sum_s P(s) V(s), the critic's estimate of policy value."""
        self._observe(payload)
        return sum(
            probability * value for probability, value in zip(self._p_s, self.critic)
        )

    def _apply_outcome(self, payload: Payload, reward: float) -> float:
        """Apply the actor, critic, cost, and marginal updates.

        Beta is left to the subclass. Returns the smoothed policy cost.
        The prediction error uses the beta, critic, and P(a) from before
        this trial's parameter updates (Eq. 18).
        """
        move = self._consume_move(payload)
        state = _state_index(payload.state, payload.n_states)
        probabilities = self.action_probabilities(
            Payload(state, payload.n_states, payload.n_actions, self._p_s[state])
        )
        cost = _ln(probabilities[move.action]) - _ln(self.marginal[move.action])
        delta = self.beta * reward - cost - self.critic[state]
        self.estimated_cost += _COST_LEARNING_RATE * (cost - self.estimated_cost)
        self._update_actor(state, probabilities, move.action, delta)
        self.critic[state] += self.learning_rate_value * delta
        self._update_marginal(probabilities)
        return self.estimated_cost

    def _update_actor(
        self,
        state: int,
        probabilities: list[float],
        action: int,
        delta: float,
    ) -> None:
        """Policy gradient on theta (Eq. 17), using the pre-update policy."""
        step = self.learning_rate_policy * delta * self.beta
        row = self.theta[state]
        for index, probability in enumerate(probabilities):
            advantage = (1.0 - probability) if index == action else -probability
            row[index] += step * advantage

    def _update_marginal(self, probabilities: list[float]) -> None:
        """P(a) <- P(a) + alpha_P (pi(a | s) - P(a)), then renormalize (Eq. 20)."""
        rate = self.learning_rate_marginal
        updated = [
            probability + rate * (target - probability)
            for probability, target in zip(self.marginal, probabilities)
        ]
        total = sum(updated)
        if total <= 0.0:
            share = 1.0 / len(updated)
            self.marginal = [share] * len(updated)
            return
        self.marginal = [probability / total for probability in updated]

    def _reset_tables(self) -> None:
        n_states = self.payload.n_states
        n_actions = self.payload.n_actions
        self.theta = [[0.0] * n_actions for _ in range(n_states)]
        self.critic = [0.0] * n_states
        share = 1.0 / n_actions
        self.marginal = [share] * n_actions
        self.estimated_cost = 0.0
        self.beta = self._beta_init
        self._prepare(n_states, n_actions)

    def reset(self) -> None:
        """Reset values, P(a), estimated cost, and beta for a new block."""
        self._reset_tables()


class AdaptiveCapacity(_CompressedPolicy):
    """Capacity-limited policy (Lai & Gershman, Adaptive: Capacity).

    The policy is a softmax of action values plus log P(a), so choices are
    biased toward actions that are frequent across states. Beta is adapted
    so estimated policy complexity stays near capacity C.
    """

    def __init__(
        self,
        payload: Payload,
        *,
        capacity: float,
        beta: float,
        learning_rate_policy: float,
        learning_rate_value: float,
        learning_rate_marginal: float,
        learning_rate_beta: float,
    ) -> None:
        """Store capacity C, the initial beta, and the four learning rates."""
        super().__init__(
            payload,
            capacity=capacity,
            beta=beta,
            learning_rate_policy=learning_rate_policy,
            learning_rate_value=learning_rate_value,
            learning_rate_marginal=learning_rate_marginal,
            learning_rate_beta=learning_rate_beta,
        )
        self.reset()

    def update_beta(self, policy_cost: float) -> None:
        """Step beta so estimated policy cost moves toward ``capacity``.

        ``policy_cost`` is the smoothed cost xi. Delta beta = alpha_beta (C - xi)
        (Eq. 21). Beta is then held in [0.1, 30].
        """
        self.beta = _clip_beta(
            self.beta + self.learning_rate_beta * (self.capacity - policy_cost)
        )

    def update(self, payload: Payload, reward: float) -> None:
        """Update action values, P(a), estimated cost, and beta.

        Beta uses the capacity error only. Do not use a reward aspiration.
        """
        cost = self._apply_outcome(payload, reward)
        self.update_beta(cost)

    def reset(self) -> None:
        """Reset values, P(a), estimated cost, and beta for a new block."""
        self._reset_tables()


class Hybrid(_CompressedPolicy):
    """Capacity-and-value policy (Lai & Gershman, Adaptive: Capacity-Value).

    Same compressed policy as ``AdaptiveCapacity``. Beta is adapted from both
    the capacity error and the gap between average reward and an aspiration.
    """

    def __init__(
        self,
        payload: Payload,
        *,
        capacity: float,
        aspiration: float,
        beta: float,
        learning_rate_policy: float,
        learning_rate_value: float,
        learning_rate_marginal: float,
        learning_rate_beta: float,
    ) -> None:
        """Store capacity, reward aspiration, initial beta, and learning rates."""
        self.aspiration = aspiration
        self.average_reward = 0.0
        super().__init__(
            payload,
            capacity=capacity,
            beta=beta,
            learning_rate_policy=learning_rate_policy,
            learning_rate_value=learning_rate_value,
            learning_rate_marginal=learning_rate_marginal,
            learning_rate_beta=learning_rate_beta,
        )
        self.reset()

    def update_beta(self, policy_cost: float, average_reward: float) -> None:
        """Step beta from the capacity error and ``aspiration - average_reward``.

        Delta beta = alpha_beta * ((C - xi) / (R - rho) - beta) (Eq. 25).
        ``policy_cost`` is xi and ``average_reward`` is rho. A near-zero
        reward gap is floored so the ratio stays finite. Beta stays in [0.1, 30].
        """
        gap = self.aspiration - average_reward
        if abs(gap) < 1e-8:
            gap = 1e-8 if gap >= 0.0 else -1e-8
        target = (self.capacity - policy_cost) / gap
        self.beta = _clip_beta(
            self.beta + self.learning_rate_beta * (target - self.beta)
        )

    def update(self, payload: Payload, reward: float) -> None:
        """Update action values, P(a), running reward, estimated cost, and beta.

        Beta must depend on both capacity and reward aspiration. The running
        reward is updated from this trial before the beta step (Eq. 24).
        """
        self._apply_outcome(payload, reward)
        self.average_reward += _REWARD_LEARNING_RATE * (reward - self.average_reward)
        self.update_beta(self.estimated_cost, self.average_reward)

    def reset(self) -> None:
        """Reset values, P(a), running reward, estimated cost, and beta."""
        self._reset_tables()
        self.average_reward = 0.0


class RLWM(Policy):
    """Mixture of a slow RL module and a fast, capacity-limited WM module.

    Collins & Frank RLWM, as used by Lai & Gershman. There is no P(a)
    compression term. The mixture weight is rho * min(1, capacity / set size).
    WM stores the latest outcome and decays; RL learns with a smaller rate.
    """

    def __init__(
        self,
        payload: Payload,
        *,
        capacity: float,
        rho: float,
        beta_rl: float,
        beta_wm: float,
        learning_rate: float,
        decay: float,
        negative_learning_scale: float,
    ) -> None:
        """Store WM capacity, WM reliance ``rho``, temperatures, and rates.

        ``decay`` pulls WM values toward a uniform prior. ``negative_learning_scale``
        scales the update on unrewarded outcomes.
        """
        super().__init__(payload)
        self.capacity = capacity
        self.rho = rho
        self.beta_rl = beta_rl
        self.beta_wm = beta_wm
        self.learning_rate = learning_rate
        self.decay = decay
        self.negative_learning_scale = negative_learning_scale
        self.rl_values: list[list[float]] = []
        self.wm_values: list[list[float]] = []
        self.reset()

    def _wm_prior(self) -> float:
        """Initial WM value W0 = 1 / n_A (Eq. 30)."""
        return 1.0 / self.payload.n_actions

    def rl_probabilities(self, payload: Payload) -> list[float]:
        """Return the RL module's softmax over its learned values."""
        state = self._observe(payload)
        return softmax([self.beta_rl * value for value in self.rl_values[state]])

    def wm_probabilities(self, payload: Payload) -> list[float]:
        """Return the WM module's softmax over its one-shot values."""
        state = self._observe(payload)
        return softmax([self.beta_wm * value for value in self.wm_values[state]])

    def mixture_weight(self, payload: Payload) -> float:
        """Return the WM weight: rho * min(1, capacity / n_states)."""
        if payload.n_states < 1:
            raise ValueError("n_states must be positive")
        weight = self.rho * min(1.0, self.capacity / payload.n_states)
        return min(max(weight, 0.0), 1.0)

    def action_probabilities(self, payload: Payload) -> list[float]:
        """Return the mixture (1 - w) * pi_RL + w * pi_WM."""
        weight = self.mixture_weight(payload)
        rl = self.rl_probabilities(payload)
        wm = self.wm_probabilities(payload)
        return [
            (1.0 - weight) * rl_probability + weight * wm_probability
            for rl_probability, wm_probability in zip(rl, wm)
        ]

    def get_move(self, payload: Payload) -> Move:
        """Sample an action from the mixture policy."""
        probabilities = self.action_probabilities(payload)
        action = _sample(probabilities)
        return self._remember(payload, Move(action, probabilities[action]))

    def expected_reward(self, payload: Payload) -> float:
        """Return sum_s P(s) sum_a pi(a | s) Q_RL(s, a) under the mixture."""
        self._observe(payload)
        total = 0.0
        n_actions = self.payload.n_actions
        for state, probability in enumerate(self._p_s):
            probe = Payload(state, payload.n_states, n_actions, probability)
            chosen = self.action_probabilities(probe)
            values = self.rl_values[state]
            total += probability * sum(
                action_probability * value
                for action_probability, value in zip(chosen, values)
            )
        return total

    def update(self, payload: Payload, reward: float) -> None:
        """Update RL with ``learning_rate`` and WM in one shot, then decay WM.

        Incorrect feedback (reward <= 0) scales both learning rates by
        ``negative_learning_scale``. WM's base rate is 1, so a rewarded
        outcome writes the reward in before decay. Decay then pulls every
        WM entry toward 1 / n_actions. There is no marginal update.
        """
        move = self._consume_move(payload)
        state = _state_index(payload.state, payload.n_states)
        scale = self.negative_learning_scale if reward <= 0.0 else 1.0
        action = move.action
        rl_value = self.rl_values[state][action]
        self.rl_values[state][action] = rl_value + scale * self.learning_rate * (
            reward - rl_value
        )
        wm_value = self.wm_values[state][action]
        self.wm_values[state][action] = wm_value + scale * (reward - wm_value)
        prior = self._wm_prior()
        for row in self.wm_values:
            for index, value in enumerate(row):
                row[index] = value + self.decay * (prior - value)

    def reset(self) -> None:
        """Reset RL to zero and WM to the uniform prior 1 / n_actions."""
        n_states = self.payload.n_states
        n_actions = self.payload.n_actions
        prior = 1.0 / n_actions
        self.rl_values = [[0.0] * n_actions for _ in range(n_states)]
        self.wm_values = [[prior] * n_actions for _ in range(n_states)]
        self._prepare(n_states, n_actions)

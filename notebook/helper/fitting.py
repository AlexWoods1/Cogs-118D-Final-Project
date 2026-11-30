"""Policy factory specs, likelihood scoring, fitting, and model recovery."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from notebook.helper.adaptive_capacity import AdaptiveCapacity
from notebook.helper.config import CHOICE_ACTIONS
from notebook.helper.hybrid import Hybrid
from notebook.helper.loading import choice_trials_from_sessions
from notebook.helper.payload import Move, Payload
from notebook.helper.policy import Policy
from notebook.helper.rlwm import RLWM
from notebook.helper.standard_rl import StandardRL
from notebook.helper.utils import _clip_params, bic, change_in_bic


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
    action_probabilities = policy.action_probabilities  # type: ignore[attr-defined]
    for state, action, reward in trials:
        payload.state = state
        payload.state_probability = probs_s[state]
        probabilities = action_probabilities(payload)
        total -= math.log(probabilities[action])
        remember(payload, Move(action, probabilities[action]))
        update(payload, reward)
    return total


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

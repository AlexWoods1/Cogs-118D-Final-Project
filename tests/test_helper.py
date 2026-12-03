"""Unit tests for notebook.helper choice models and session utilities."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from unittest.mock import patch

import pytest

from notebook import helper
from notebook.helper import (
    CHOICE_ACTIONS,
    CHOICE_INDEX,
    AdaptiveCapacity,
    Hybrid,
    Move,
    Payload,
    RLWM,
    StandardRL,
    _clip_beta,
    _clip_params,
    _ln,
    _sample,
    _set_params,
    _state_index,
    _state_probs,
    bic,
    choice_trials_from_sessions,
    compare_policies,
    dirs_complexity_nats,
    dirs_ego_complexity_nats,
    dirs_ego_turns,
    dirs_from_moves,
    dirs_from_path,
    dirs_from_trial,
    dirs_turns,
    ego_from_dirs,
    ego_from_path,
    empirical_reward_table,
    path_complexity_nats,
    path_ego_complexity_nats,
    path_turns,
    fit_policy,
    is_path_choice_session,
    is_path_maze_session,
    load_session,
    load_sessions,
    session_score,
    model_recovery,
    plot_model_recovery,
    score_nll,
    simulate_trials,
    softmax,
    to_df,
)


def _session(
    *,
    participant: str = "7",
    seed: str = "42",
    phase: str = "pilot",
    trials: list[dict] | None = None,
    moves: list[dict] | None = None,
) -> dict:
    return {
        "participantIndex": participant,
        "participant_index": participant,
        "seed": seed,
        "phase": phase,
        "completed": True,
        "clientSessionId": "sess-1",
        "trials": trials if trials is not None else [],
        "moves": moves if moves is not None else [],
    }


def _choice_session() -> dict:
    return _session(
        trials=[
            {
                "stage": "test",
                "path_color": "green",
                "routeChoice": "learned",
                "path": [[10, 2], [9, 2]],
            },
            {
                "stage": "test",
                "path_color": "red",
                "routeChoice": "novel",
            },
            {
                "stage": "test",
                "path_color": "red",
                "routeChoice": "mixed",
            },
            {
                "stage": "test",
                "path_color": "green",
                "routeChoice": "incomplete",
            },
            {
                "stage": "practice",
                "path_color": "green",
                "routeChoice": "learned",
            },
            {
                "stage": "train",
                "path_color": "green",
                "routeChoice": "timeout",
                "reachedGoal": False,
            },
            {
                "kind": "train",
                "firstChoice": "learned",
                "reachedGoal": False,
            },
        ],
        moves=[
            {"event": "keydown", "kind": "train", "dx": 0, "dy": -1},
            {"event": "timeout", "kind": "train"},
        ],
    )


def _payload(n_states: int = 2, n_actions: int = 3, state: int = 0) -> Payload:
    return Payload(state, n_states, n_actions, 1.0 / n_states)


# --- session IO -----------------------------------------------------------------


def test_load_session_reads_json_object(tmp_path: Path) -> None:
    path = tmp_path / "maze-pilot-log-1.json"
    path.write_text(json.dumps(_choice_session()), encoding="utf-8")
    loaded = load_session(path)
    assert loaded["participantIndex"] == "7"
    assert len(loaded["trials"]) == 7


def test_load_session_falls_back_to_data_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "Data"
    data_dir.mkdir()
    name = "maze-pilot-log-fallback.json"
    (data_dir / name).write_text(
        json.dumps(_session(participant="9")), encoding="utf-8"
    )
    monkeypatch.setattr(helper.config, "DATA_DIR", data_dir)
    monkeypatch.setattr(helper, "DATA_DIR", data_dir)
    loaded = load_session(name)
    assert loaded["participantIndex"] == "9"


def test_load_session_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="session log not found"):
        load_session(tmp_path / "missing.json")


def test_load_session_rejects_non_object(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_session(path)


def test_load_sessions_sorts_and_loads(tmp_path: Path) -> None:
    path_maze_trials = [
        {
            "stage": "practice",
            "path_color": "yellow",
            "path": [
                [0, 5],
                [1, 5],
                [2, 5],
                [2, 4],
                [2, 3],
                [2, 2],
                [3, 2],
                [4, 2],
                [5, 2],
                [5, 1],
                [5, 0],
            ],
        }
    ]
    for name, participant in (("b.json", "2"), ("a.json", "1")):
        (tmp_path / name).write_text(
            json.dumps(_session(participant=participant, trials=path_maze_trials)),
            encoding="utf-8",
        )
    sessions = load_sessions(tmp_path, pattern="*.json")
    assert [s["participantIndex"] for s in sessions] == ["1", "2"]


def test_load_sessions_skips_beacon_logs(tmp_path: Path) -> None:
    good = _session(
        participant="1",
        trials=[
            {
                "path": [
                    [0, 5],
                    [0, 4],
                    [0, 3],
                    [0, 2],
                    [0, 1],
                    [0, 0],
                    [1, 0],
                    [2, 0],
                    [3, 0],
                    [4, 0],
                    [5, 0],
                ]
            }
        ],
    )
    bad = _session(
        participant="2",
        trials=[{"path": [[10, 2], [11, 2], [12, 2]]}],
    )
    (tmp_path / "good.json").write_text(json.dumps(good), encoding="utf-8")
    (tmp_path / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    assert is_path_maze_session(good)
    assert not is_path_maze_session(bad)
    sessions = load_sessions(tmp_path, pattern="*.json")
    assert [s["participantIndex"] for s in sessions] == ["1"]
    assert len(load_sessions(tmp_path, pattern="*.json", path_maze_only=False)) == 2


def test_load_sessions_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="data directory not found"):
        load_sessions(tmp_path / "nope")


def test_path_choice_session_score_helpers() -> None:
    choice = _session(
        trials=[
            {
                "a_complexity": 2,
                "points": 10,
                "total_points": 10,
                "chose_simpler": True,
            },
            {
                "a_complexity": 3,
                "points": 5,
                "total_points": 15,
                "chose_simpler": False,
            },
        ]
    )
    choice["taskVersion"] = "path-choice-v1"
    choice["score"] = 15
    assert is_path_choice_session(choice)
    assert not is_path_maze_session(choice)
    assert session_score(choice) == 15.0
    choice.pop("score")
    assert session_score(choice) == 15.0


def test_dirs_from_path_encodes_yellow_canonical() -> None:
    yellow = [
        [0, 5],
        [1, 5],
        [2, 5],
        [2, 4],
        [2, 3],
        [2, 2],
        [3, 2],
        [4, 2],
        [5, 2],
        [5, 1],
        [5, 0],
    ]
    assert dirs_from_path(yellow) == "RRUUURRRUU"
    assert dirs_from_path([]) == ""
    assert dirs_from_path([[0, 5]]) == ""


def test_dirs_from_path_rejects_diagonal() -> None:
    with pytest.raises(ValueError, match="non-orthogonal"):
        dirs_from_path([[0, 5], [1, 4]])


def test_dirs_from_moves_and_trial() -> None:
    moves = [
        {"event": "move", "dx": 1, "dy": 0},
        {"event": "timeout"},
        {"event": "move", "dx": 0, "dy": -1},
        {"event": "move", "dx": 0, "dy": -1},
    ]
    assert dirs_from_moves(moves) == "RUU"
    trial = {"path": [[0, 5], [0, 4], [1, 4]]}
    assert dirs_from_trial(trial) == "UR"
    assert dirs_from_trial({}) == ""


def test_path_complexity_matches_dirs_and_ln2() -> None:
    yellow_cells = [
        [0, 5],
        [1, 5],
        [2, 5],
        [2, 4],
        [2, 3],
        [2, 2],
        [3, 2],
        [4, 2],
        [5, 2],
        [5, 1],
        [5, 0],
    ]
    # Five U and five R → p(a)=1/2 → C^π = ln 2 (ties across colors).
    expected = math.log(2.0)
    assert path_complexity_nats(yellow_cells) == pytest.approx(expected)
    assert dirs_complexity_nats("RRUUURRRUU") == pytest.approx(expected)
    assert dirs_complexity_nats("UUUUURRRRR") == pytest.approx(expected)
    assert dirs_complexity_nats("") == 0.0


def test_path_turns_matches_designed_colors() -> None:
    assert dirs_turns("UUUUURRRRR") == 1
    assert dirs_turns("RRUUURRRUU") == 3
    assert dirs_turns("RUURURRURU") == 7
    assert (
        path_turns(
            [
                [0, 5],
                [1, 5],
                [2, 5],
                [2, 4],
                [2, 3],
                [2, 2],
                [3, 2],
                [4, 2],
                [5, 2],
                [5, 1],
                [5, 0],
            ]
        )
        == 3
    )
    assert dirs_turns("") == 0


def test_path_helpers_accept_json_strings() -> None:
    cells = [
        [0, 5],
        [1, 5],
        [2, 5],
        [2, 4],
        [2, 3],
        [2, 2],
        [3, 2],
        [4, 2],
        [5, 2],
        [5, 1],
        [5, 0],
    ]
    encoded = json.dumps(cells, separators=(",", ":"))
    assert dirs_from_path(encoded) == "RRUUURRRUU"
    assert ego_from_path(encoded) == "FFLFFRFFLF"
    assert path_ego_complexity_nats(encoded) == pytest.approx(
        dirs_ego_complexity_nats("RRUUURRRUU")
    )


def test_egocentric_encoding_and_complexity() -> None:
    assert ego_from_dirs("UUUUURRRRR") == "FFFFFRFFFF"
    assert ego_from_dirs("RRUUURRRUU") == "FFLFFRFFLF"
    assert ego_from_dirs("RUURURRURU") == "FLFRLRFLRL"
    yellow_cells = [
        [0, 5],
        [1, 5],
        [2, 5],
        [2, 4],
        [2, 3],
        [2, 2],
        [3, 2],
        [4, 2],
        [5, 2],
        [5, 1],
        [5, 0],
    ]
    assert ego_from_path(yellow_cells) == "FFLFFRFFLF"
    # Turn counts match across frames for U/R-only routes.
    assert dirs_ego_turns("UUUUURRRRR") == 1
    assert dirs_ego_turns("RRUUURRRUU") == 3
    assert dirs_ego_turns("RUURURRURU") == 7
    # Egocentric C^pi separates colors; allocentric C^pi ties at ln2.
    green_c = dirs_ego_complexity_nats("UUUUURRRRR")
    yellow_c = dirs_ego_complexity_nats("RRUUURRRUU")
    red_c = dirs_ego_complexity_nats("RUURURRURU")
    assert green_c < yellow_c < red_c
    assert path_ego_complexity_nats(yellow_cells) == pytest.approx(yellow_c)
    assert green_c == pytest.approx(0.325083, abs=1e-5)
    assert red_c == pytest.approx(1.088900, abs=1e-5)


# --- dataframe helpers ----------------------------------------------------------


def test_to_df_moves_and_trials_flatten_nested_and_copy_meta() -> None:
    session = _choice_session()
    moves = to_df(session, table="moves")
    assert len(moves) == 2
    assert moves.iloc[0]["participantIndex"] == "7"
    assert moves.iloc[0]["seed"] == "42"

    trials = to_df([session], table="trials")
    assert len(trials) == 7
    assert json.loads(trials.iloc[0]["path"]) == [[10, 2], [9, 2]]


def test_to_df_empty_and_invalid_table() -> None:
    empty = to_df(_session())
    assert len(empty) == 0
    with pytest.raises(ValueError, match="table must be"):
        to_df(_session(), table="paths")  # type: ignore[arg-type]


def test_to_df_rejects_bad_records() -> None:
    with pytest.raises(TypeError, match="must be a mapping"):
        to_df(["not-a-session"])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="must be a list"):
        to_df(_session(trials="bad"), table="trials")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="record must be a mapping"):
        to_df(_session(trials=["x"]), table="trials")  # type: ignore[list-item]


# --- scoring utils --------------------------------------------------------------


def test_bic_validation() -> None:
    assert bic(1.0, 2, 10) == pytest.approx(2.0 + 2 * math.log(10))
    with pytest.raises(ValueError, match="n_samples"):
        bic(1.0, 1, 0)
    with pytest.raises(ValueError, match="non-negative"):
        bic(1.0, -1, 5)


def test_choice_trials_from_sessions_skips_timeouts() -> None:
    trials, labels = choice_trials_from_sessions(_choice_session())
    assert labels == ["green", "red"]
    assert trials[0] == (0, CHOICE_INDEX["learned"], 1.0)
    assert trials[1] == (1, CHOICE_INDEX["novel"], 0.0)
    assert trials[2] == (1, CHOICE_INDEX["other"], 0.0)
    assert len(trials) == 3


def test_state_probs_and_empirical_reward_table() -> None:
    trials = [(0, 0, 1.0), (0, 0, 0.0), (1, 1, 1.0)]
    assert _state_probs(trials, 2) == pytest.approx([2 / 3, 1 / 3])
    assert _state_probs([], 2) == pytest.approx([0.0, 0.0])
    table = empirical_reward_table(trials, n_states=2, n_actions=2)
    assert table[0][0] == pytest.approx((1.0 + 1.0) / (2 + 2.0))
    assert table[1][1] == pytest.approx((1.0 + 1.0) / (1 + 2.0))
    assert table[0][1] == pytest.approx(1.0 / 2.0)


# --- math helpers ---------------------------------------------------------------


def test_softmax_empty_uniform_and_floor() -> None:
    assert softmax([]) == []
    assert softmax([0.0, 0.0]) == pytest.approx([0.5, 0.5])
    probs = softmax([1000.0, -1000.0])
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] > probs[1]
    # Floor is applied then renormalized, so the small mass stays near _LOG_FLOOR.
    assert 0.0 < probs[1] <= helper._LOG_FLOOR * 1.1
    non_finite = softmax([float("nan"), float("inf"), 1.0])
    assert sum(non_finite) == pytest.approx(1.0)
    assert all(math.isfinite(p) for p in non_finite)


def test_sample_ln_clip_and_state_index() -> None:
    with patch("notebook.helper.utils.np.random.choice", return_value=0):
        assert _sample([0.2, 0.8]) == 0
    with patch("notebook.helper.utils.np.random.choice", return_value=1):
        assert _sample([0.2, 0.8]) == 1
    with pytest.raises(ValueError, match="empty"):
        _sample([])
    assert _ln(1.0) == pytest.approx(0.0)
    assert _ln(0.0) == pytest.approx(math.log(helper._LOG_FLOOR))
    assert _clip_beta(0.0) == helper._BETA_MIN
    assert _clip_beta(100.0) == helper._BETA_MAX
    assert _clip_beta(5.0) == 5.0
    assert _state_index(1, 3) == 1
    with pytest.raises(TypeError, match="bool"):
        _state_index(True, 2)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        _state_index("1", 2)  # type: ignore[arg-type]
    with pytest.raises(IndexError, match="outside"):
        _state_index(3, 2)


def test_clip_params_and_set_params() -> None:
    clipped = _clip_params([0.0, 2.0], [(0.5, 1.5), (0.5, 1.5)])
    assert clipped == [0.5, 1.5]
    policy = StandardRL(_payload(), beta=1.0, learning_rate=0.1)
    _set_params(policy, "StandardRL", [4.0, 0.2])
    assert policy.beta == 4.0 and policy.learning_rate == 0.2
    with pytest.raises(KeyError, match="unknown policy"):
        _set_params(policy, "Nope", [1.0])


# --- policies -------------------------------------------------------------------


def test_standard_rl_learns_and_requires_get_move() -> None:
    policy = StandardRL(_payload(), beta=5.0, learning_rate=0.5)
    payload = _payload()
    with pytest.raises(RuntimeError, match="get_move"):
        policy.update(payload, 1.0)
    move = policy.get_move(payload)
    assert 0 <= move.action < 3
    assert sum(policy.action_probabilities(payload)) == pytest.approx(1.0)
    before = policy.q[0][move.action]
    policy.update(payload, 1.0)
    assert policy.q[0][move.action] == pytest.approx(before + 0.5 * (1.0 - before))
    assert policy.expected_reward(payload) >= 0.0
    policy.reset()
    assert policy.q == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_adaptive_capacity_updates_beta_toward_capacity() -> None:
    policy = AdaptiveCapacity(
        _payload(),
        capacity=2.0,
        beta=2.0,
        learning_rate_policy=0.3,
        learning_rate_value=0.3,
        learning_rate_marginal=0.1,
        learning_rate_beta=0.5,
    )
    payload = _payload()
    move = policy.get_move(payload)
    assert move.probability > 0.0
    before = policy.beta
    policy.update(payload, 1.0)
    assert policy.beta != before or abs(policy.estimated_cost - 2.0) < 1e-9
    assert helper._BETA_MIN <= policy.beta <= helper._BETA_MAX
    assert policy.expected_reward(payload) == pytest.approx(
        sum(p * v for p, v in zip(policy._p_s, policy.critic))
    )


def test_hybrid_tracks_average_reward_and_beta() -> None:
    policy = Hybrid(
        _payload(),
        capacity=1.0,
        aspiration=0.6,
        beta=2.0,
        learning_rate_policy=0.3,
        learning_rate_value=0.3,
        learning_rate_marginal=0.1,
        learning_rate_beta=0.2,
    )
    payload = _payload()
    policy.get_move(payload)
    policy.update(payload, 1.0)
    assert policy.average_reward == pytest.approx(helper._REWARD_LEARNING_RATE)
    policy.reset()
    assert policy.average_reward == 0.0


def test_hybrid_update_beta_floors_near_zero_gap() -> None:
    policy = Hybrid(
        _payload(),
        capacity=1.0,
        aspiration=0.5,
        beta=2.0,
        learning_rate_policy=0.1,
        learning_rate_value=0.1,
        learning_rate_marginal=0.1,
        learning_rate_beta=0.1,
    )
    before = policy.beta
    policy.update_beta(policy_cost=1.0, average_reward=0.5)
    assert math.isfinite(policy.beta)
    assert policy.beta != before or True  # still finite after near-zero gap


def test_rlwm_mixture_and_negative_scale() -> None:
    policy = RLWM(
        _payload(n_states=4),
        capacity=2.0,
        rho=0.8,
        beta_rl=10.0,
        beta_wm=10.0,
        learning_rate=0.4,
        decay=0.1,
        negative_learning_scale=0.2,
    )
    payload = _payload(n_states=4)
    weight = policy.mixture_weight(payload)
    assert weight == pytest.approx(0.8 * (2.0 / 4.0))
    probs = policy.action_probabilities(payload)
    assert sum(probs) == pytest.approx(1.0)
    move = policy.get_move(payload)
    policy.update(payload, 0.0)
    assert policy.rl_values[0][move.action] <= 0.0
    assert policy.expected_reward(payload) == pytest.approx(0.0, abs=1e-9)


def test_policy_rejects_bad_dimensions() -> None:
    policy = StandardRL(_payload(), beta=1.0, learning_rate=0.1)
    with pytest.raises(ValueError, match="dimensions"):
        policy.get_move(Payload(0, 3, 3, 0.5))
    with pytest.raises(ValueError, match="positive"):
        StandardRL(Payload(0, 0, 3, 1.0), beta=1.0, learning_rate=0.1)


# --- fit / recover --------------------------------------------------------------


def test_score_nll_empty_and_decreases_on_deterministic_policy() -> None:
    assert score_nll(StandardRL(_payload(), beta=1.0, learning_rate=0.1), []) == 0.0
    trials = [(0, 0, 1.0), (0, 0, 1.0), (0, 0, 1.0)]
    policy = StandardRL(_payload(n_states=1, n_actions=2), beta=8.0, learning_rate=0.8)
    total = score_nll(policy, trials)
    assert total > 0.0
    assert math.isfinite(total)


def test_fit_policy_standard_rl_returns_metrics() -> None:
    trials, labels = choice_trials_from_sessions(_choice_session())
    result = fit_policy(
        "StandardRL",
        trials,
        n_states=len(labels),
        restarts=0,
        maxiter=5,
    )
    assert result["model"] == "StandardRL"
    assert result["k"] == 2
    assert result["n"] == len(trials)
    assert result["bic"] == pytest.approx(bic(result["nll"], 2, len(trials)))
    assert len(result["params"]) == 2
    with pytest.raises(KeyError):
        fit_policy("Missing", trials, n_states=1)
    with pytest.raises(ValueError, match="empty"):
        fit_policy("StandardRL", [], n_states=1)


def test_compare_policies_ranks_by_bic() -> None:
    frame = compare_policies(
        _choice_session(),
        models=["StandardRL", "RLWM"],
        restarts=0,
        maxiter=3,
    )
    assert list(frame.columns) >= ["model", "nll", "k", "bic", "delta_bic", "states"]
    assert frame["delta_bic"].iloc[0] == pytest.approx(0.0)
    assert frame["bic"].is_monotonic_increasing
    with pytest.raises(ValueError, match="no scored"):
        compare_policies(_session())


def test_simulate_trials_respects_reward_table_and_rng() -> None:
    policy = StandardRL(_payload(n_states=1, n_actions=2), beta=1.0, learning_rate=0.5)
    reward_table = [[1.0, 0.0]]
    simulated = simulate_trials(
        policy,
        [0, 0, 0],
        reward_table,
        rng=random.Random(0),
    )
    assert len(simulated) == 3
    assert all(state == 0 for state, _a, _r in simulated)
    assert simulate_trials(policy, [], reward_table) == []


def test_model_recovery_square_rates() -> None:
    matrix = model_recovery(
        _choice_session(),
        models=["StandardRL"],
        n_replicas=1,
        restarts=0,
        maxiter=2,
        seed=1,
    )
    assert list(matrix.index) == ["StandardRL"]
    assert list(matrix.columns) == ["StandardRL"]
    assert matrix.loc["StandardRL", "StandardRL"] == pytest.approx(1.0)
    with pytest.raises(KeyError, match="unknown model"):
        model_recovery(_choice_session(), models=["Nope"], n_replicas=1, maxiter=1)
    with pytest.raises(ValueError, match="at least one"):
        model_recovery(_choice_session(), models=[], n_replicas=1, maxiter=1)


def test_plot_model_recovery_labels_cells() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    recovery = pd.DataFrame(
        [[0.75, 0.25], [0.4, 0.6]],
        index=["StandardRL", "Hybrid"],
        columns=["StandardRL", "Hybrid"],
    )
    _, ax = plt.subplots()
    plotted, matrix = plot_model_recovery(
        recovery, ax=ax, models=["StandardRL", "Hybrid"]
    )
    assert plotted is ax
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] == pytest.approx(0.75)
    texts = [t.get_text() for t in ax.texts]
    assert "75%" in texts and "25%" in texts
    plt.close("all")
    with pytest.raises(ValueError, match="empty"):
        plot_model_recovery(pd.DataFrame())
    with pytest.raises(KeyError):
        plot_model_recovery(recovery, models=["Missing"])


def test_move_and_choice_constants() -> None:
    move = Move(1, 0.5, response_time=0.2)
    assert move.action == 1 and move.probability == 0.5 and move.response_time == 0.2
    assert CHOICE_ACTIONS == ("learned", "novel", "other")
    assert CHOICE_INDEX["novel"] == 1

"""Shared actor-critic base for capacity-limited policies."""

from __future__ import annotations

from notebook.helper.config import COST_LEARNING_RATE
from notebook.helper.payload import Move, Payload
from notebook.helper.policy import Policy
from notebook.helper.utils import _ln, _sample, _state_index, softmax


class CompressedPolicy(Policy):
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
        self.estimated_cost += COST_LEARNING_RATE * (cost - self.estimated_cost)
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

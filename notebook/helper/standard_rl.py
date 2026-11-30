"""Standard softmax Q-learning policy (Lai & Gershman comparison model)."""

from __future__ import annotations

from notebook.helper.payload import Move, Payload
from notebook.helper.policy import Policy
from notebook.helper.utils import _sample, _state_index, softmax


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

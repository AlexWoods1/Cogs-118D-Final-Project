"""Collins & Frank RLWM mixture policy."""

from __future__ import annotations

from notebook.helper.payload import Move, Payload
from notebook.helper.policy import Policy
from notebook.helper.utils import _sample, _state_index, softmax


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

"""Capacity-limited adaptive policy (Lai & Gershman Adaptive: Capacity)."""

from __future__ import annotations

from notebook.helper.compressed import CompressedPolicy
from notebook.helper.payload import Payload
from notebook.helper.utils import _clip_beta


class AdaptiveCapacity(CompressedPolicy):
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

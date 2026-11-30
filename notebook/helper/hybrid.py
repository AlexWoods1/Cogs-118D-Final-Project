"""Capacity-and-value hybrid policy (Lai & Gershman Adaptive: Capacity-Value)."""

from __future__ import annotations

from dataclasses import dataclass, field

from notebook.helper.compressed import CompressedPolicy
from notebook.helper.config import REWARD_LEARNING_RATE
from notebook.helper.payload import Payload
from notebook.helper.utils import _clip_beta


@dataclass(eq=False)
class Hybrid(CompressedPolicy):
    """Capacity-and-value policy (Lai & Gershman, Adaptive: Capacity-Value).

    Same compressed policy as ``AdaptiveCapacity``. Beta is adapted from both
    the capacity error and the gap between average reward and an aspiration.
    """

    aspiration: float
    average_reward: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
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
        self.average_reward += REWARD_LEARNING_RATE * (reward - self.average_reward)
        self.update_beta(self.estimated_cost, self.average_reward)

    def reset(self) -> None:
        """Reset values, P(a), running reward, estimated cost, and beta."""
        self._reset_tables()
        self.average_reward = 0.0

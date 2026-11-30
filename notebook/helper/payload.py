"""Trial payload and sampled move types."""

from __future__ import annotations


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

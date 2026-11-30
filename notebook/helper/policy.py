"""Abstract policy interface shared by all choice models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from notebook.helper.payload import Move, Payload
from notebook.helper.utils import _state_index


@dataclass(eq=False)
class Policy(ABC):
    """Shared interface for a state-to-action policy that learns from reward."""

    payload: Payload
    _last_move: Move | None = field(default=None, init=False, repr=False)
    _last_state: int | None = field(default=None, init=False, repr=False)
    _p_s: list[float] = field(default_factory=list, init=False, repr=False)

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

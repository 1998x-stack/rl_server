"""Typed messages exchanged between samplers and learners."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Transition:
    """A complete off-policy environment transition.

    ``terminated`` and ``truncated`` remain separate so algorithms can choose
    their bootstrap policy without relying on positional list fields.
    """

    state: Any
    action: Any
    reward: float
    terminated: bool
    truncated: bool
    next_state: Any
    model_version: int

    @property
    def done(self) -> bool:
        """Return whether the episode ended for either Gymnasium reason."""
        return self.terminated or self.truncated

    @property
    def bootstrap_terminal(self) -> bool:
        """Return whether value bootstrapping must stop.

        Gymnasium truncation (for example a time limit) ends the episode but
        does not make the underlying MDP state terminal.
        """
        return self.terminated

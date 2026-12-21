"""Abstract episodic steering interface with strict reset semantics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lucid_jepa.models.jepa import JEPAWorldModel


class LatentSteerer(ABC):
    """Base class for episodic weight adapters and activation steerers.

    All subclasses must implement ``reset()`` so fast-weight updates or hooks
    never leak across episode boundaries.
    """

    def __init__(self) -> None:
        self._is_applied = False

    @property
    def is_applied(self) -> bool:
        return self._is_applied

    @abstractmethod
    def apply(self, model: JEPAWorldModel) -> None:
        """Attach steering mechanism to ``model``."""

    @abstractmethod
    def reset(self) -> None:
        """Undo steering completely and restore exact base model state."""

    def __enter__(self) -> LatentSteerer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.reset()

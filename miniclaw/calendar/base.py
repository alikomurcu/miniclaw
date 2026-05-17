"""CalendarBackend ABC — every provider implements these four methods."""

from __future__ import annotations

from abc import ABC, abstractmethod

from .types import CalendarEvent


class CalendarBackend(ABC):
    @abstractmethod
    def create(self, event: CalendarEvent) -> CalendarEvent:
        ...

    @abstractmethod
    def update(self, event_id: str, patch: dict) -> CalendarEvent:
        ...

    @abstractmethod
    def delete(self, event_id: str) -> None:
        ...

    @abstractmethod
    def list(self, start: str, end: str, query: str | None = None) -> list[CalendarEvent]:
        ...

"""In-memory calendar backend for demos and tests — no credentials needed."""

from __future__ import annotations

import uuid
from datetime import datetime

from ..base import CalendarBackend
from ..types import CalendarEvent


def _parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


class TestCalendarBackend(CalendarBackend):
    def __init__(self) -> None:
        self._events: dict[str, CalendarEvent] = {}

    def create(self, event: CalendarEvent) -> CalendarEvent:
        eid = uuid.uuid4().hex[:12]
        stored: CalendarEvent = {**event, "id": eid}
        self._events[eid] = stored
        return stored

    def update(self, event_id: str, patch: dict) -> CalendarEvent:
        if event_id not in self._events:
            raise KeyError(event_id)
        current = dict(self._events[event_id])
        for k, v in patch.items():
            if v is not None:
                current[k] = v
        self._events[event_id] = current  # type: ignore[assignment]
        return self._events[event_id]

    def delete(self, event_id: str) -> None:
        if event_id not in self._events:
            raise KeyError(event_id)
        del self._events[event_id]

    def list(self, start: str, end: str, query: str | None = None) -> list[CalendarEvent]:
        lo, hi = _parse_iso(start), _parse_iso(end)
        q = query.lower() if query else None
        out: list[CalendarEvent] = []
        for ev in self._events.values():
            ev_start = _parse_iso(ev["start"])
            ev_end = _parse_iso(ev["end"])
            if ev_end < lo or ev_start > hi:
                continue
            if q:
                hay = f"{ev.get('title', '')} {ev.get('description', '')}".lower()
                if q not in hay:
                    continue
            out.append(ev)
        out.sort(key=lambda e: e["start"])
        return out

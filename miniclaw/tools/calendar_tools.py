"""LangChain @tool definitions for calendar CRUD.

The backend is provided by `configure(factory)` at startup (see main.py).
The first tool call lazily builds the backend; subsequent calls reuse it.
"""

from __future__ import annotations

import json
from typing import Callable

from langchain_core.tools import tool

from ..calendar import CalendarBackend, CalendarEvent
from ..calendar.rrule import build_rrule
from .registry import ToolError


def _validate_recurrence(rec: dict | None) -> None:
    if rec is None:
        return
    if not isinstance(rec, dict):
        raise ToolError("recurrence must be an object/dict")
    try:
        build_rrule(rec)  # type: ignore[arg-type]
    except ValueError as e:
        raise ToolError(f"invalid recurrence: {e}")


_factory: Callable[[], CalendarBackend] | None = None
_backend: CalendarBackend | None = None


def configure(factory: Callable[[], CalendarBackend]) -> None:
    """Install a backend factory; called once from main.py at startup."""
    global _factory, _backend
    _factory = factory
    _backend = None


def _get() -> CalendarBackend:
    global _backend
    if _backend is None:
        if _factory is None:
            raise ToolError("Calendar not configured — set [calendar] in miniclaw.toml")
        try:
            _backend = _factory()
        except ImportError as e:
            raise ToolError(str(e))
        except Exception as e:
            raise ToolError(f"calendar backend init failed: {e}")
    return _backend


def _fmt(ev: CalendarEvent) -> str:
    return f"{ev.get('id', '?')}: {ev.get('title', '')} ({ev.get('start', '')} -> {ev.get('end', '')})"


@tool
def calendar_create_event(
    title: str,
    start: str,
    end: str,
    description: str = "",
    attendees: list[str] | None = None,
    location: str = "",
    recurrence: dict | None = None,
) -> str:
    """Create a calendar event. start/end are ISO 8601 strings with timezone, e.g. 2026-05-20T09:00:00+00:00.
    Optional recurrence dict: {frequency: daily|weekly|monthly|yearly, interval?: int, count?: int, until?: ISO date, byday?: [MO,TU,WE,TH,FR,SA,SU]}. Use either count or until, not both."""
    try:
        _validate_recurrence(recurrence)
        ev: CalendarEvent = {"title": title, "start": start, "end": end}
        if description:
            ev["description"] = description
        if attendees:
            ev["attendees"] = list(attendees)
        if location:
            ev["location"] = location
        if recurrence:
            ev["recurrence"] = recurrence  # type: ignore[typeddict-item]
        created = _get().create(ev)
        return f"Created event {_fmt(created)}"
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"calendar_create_event failed: {e}")


@tool
def calendar_update_event(
    event_id: str,
    title: str | None = None,
    start: str | None = None,
    end: str | None = None,
    description: str | None = None,
    attendees: list[str] | None = None,
    location: str | None = None,
    recurrence: dict | None = None,
) -> str:
    """Update fields of an existing event. Only non-null arguments are changed.
    Pass `recurrence` to set or replace the recurrence rule (same shape as in calendar_create_event)."""
    try:
        _validate_recurrence(recurrence)
        patch = {
            "title": title,
            "start": start,
            "end": end,
            "description": description,
            "attendees": attendees,
            "location": location,
            "recurrence": recurrence,
        }
        updated = _get().update(event_id, patch)
        return f"Updated event {_fmt(updated)}"
    except KeyError as e:
        raise ToolError(f"calendar_update_event failed: event not found: {e.args[0]}")
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"calendar_update_event failed: {e}")


@tool
def calendar_delete_event(event_id: str) -> str:
    """Delete a calendar event by id."""
    try:
        _get().delete(event_id)
        return f"Deleted event {event_id}"
    except KeyError as e:
        raise ToolError(f"calendar_delete_event failed: event not found: {e.args[0]}")
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"calendar_delete_event failed: {e}")


@tool
def calendar_list_events(start: str, end: str, query: str | None = None) -> str:
    """List events between start and end (ISO 8601). Optional query filters by title/description text. Returns JSON."""
    try:
        events = _get().list(start, end, query)
        return json.dumps(events, ensure_ascii=False)
    except ToolError:
        raise
    except Exception as e:
        raise ToolError(f"calendar_list_events failed: {e}")

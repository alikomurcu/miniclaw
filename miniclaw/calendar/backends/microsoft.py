"""Microsoft Graph / Outlook calendar backend (via O365)."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

try:
    from O365 import Account, FileSystemTokenBackend
    from O365.utils import Query
except ImportError as e:
    raise ImportError(
        "Microsoft Graph backend requires the O365 package. "
        "Install with: pip install miniclaw[calendar-microsoft]"
    ) from e

from ..base import CalendarBackend
from ..config import CalendarConfig
from ..types import CalendarEvent


_O365_DAY_NAMES = {
    "MO": "monday", "TU": "tuesday", "WE": "wednesday", "TH": "thursday",
    "FR": "friday", "SA": "saturday", "SU": "sunday",
}


def _parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _apply_recurrence(ev_obj: Any, rec: dict) -> None:
    """Translate our Recurrence dict into the appropriate O365 set_* call."""
    freq = rec.get("frequency", "").lower()
    if freq not in ("daily", "weekly", "monthly", "yearly"):
        raise ValueError(f"unknown recurrence frequency: {rec.get('frequency')!r}")
    interval = int(rec.get("interval", 1))
    if rec.get("count") is not None and rec.get("until") is not None:
        raise ValueError("recurrence: specify either 'count' or 'until', not both")
    range_kwargs: dict[str, Any] = {}
    if rec.get("count") is not None:
        range_kwargs["occurrences"] = int(rec["count"])
    elif rec.get("until") is not None:
        range_kwargs["end"] = _parse_iso(rec["until"]).date()

    if freq == "daily":
        ev_obj.recurrence.set_daily(interval=interval, **range_kwargs)
    elif freq == "weekly":
        days = [_O365_DAY_NAMES[d.upper()] for d in (rec.get("byday") or [])]
        if not days:
            days = ["monday"]
        ev_obj.recurrence.set_weekly(interval=interval, days_of_week=days, **range_kwargs)
    elif freq == "monthly":
        ev_obj.recurrence.set_monthly(interval=interval, day_of_month=1, **range_kwargs)
    else:  # yearly
        ev_obj.recurrence.set_yearly(interval=interval, day_of_month=1, month=1, **range_kwargs)


def _to_event(item: Any) -> CalendarEvent:
    ev: CalendarEvent = {
        "id": item.object_id,
        "title": item.subject or "",
        "start": item.start.isoformat() if item.start else "",
        "end": item.end.isoformat() if item.end else "",
    }
    if item.body:
        ev["description"] = str(item.body)
    if item.location:
        loc_name = item.location.get("displayName") if isinstance(item.location, dict) else str(item.location)
        if loc_name:
            ev["location"] = loc_name
    attendees = [a.address for a in (item.attendees or []) if getattr(a, "address", None)]
    if attendees:
        ev["attendees"] = attendees
    return ev


class MicrosoftCalendarBackend(CalendarBackend):
    def __init__(self, cfg: CalendarConfig) -> None:
        if not cfg.client_id:
            raise ValueError("microsoft backend requires client_id")
        if not cfg.api_key_env:
            raise ValueError("microsoft backend requires api_key_env (env var holding client secret)")
        secret = os.environ.get(cfg.api_key_env)
        if not secret:
            raise RuntimeError(f"environment variable {cfg.api_key_env} is not set")

        token_backend = None
        if cfg.credentials_file:
            token_path = os.path.expanduser(cfg.credentials_file)
            token_backend = FileSystemTokenBackend(
                token_path=os.path.dirname(token_path) or ".",
                token_filename=os.path.basename(token_path),
            )

        credentials = (cfg.client_id, secret)
        kwargs: dict[str, Any] = {"auth_flow_type": "credentials"}
        if cfg.tenant_id:
            kwargs["tenant_id"] = cfg.tenant_id
        if token_backend is not None:
            kwargs["token_backend"] = token_backend

        account = Account(credentials, **kwargs)
        if not account.is_authenticated:
            if not account.authenticate():
                raise RuntimeError("Microsoft Graph authentication failed")
        self._account = account
        self._calendar = account.schedule().get_default_calendar()
        self._tz = cfg.timezone or "UTC"

    def _apply(self, ev_obj: Any, data: dict[str, Any]) -> None:
        if data.get("title") is not None:
            ev_obj.subject = data["title"]
        if data.get("start") is not None:
            ev_obj.start = _parse_iso(data["start"])
        if data.get("end") is not None:
            ev_obj.end = _parse_iso(data["end"])
        if data.get("description") is not None:
            ev_obj.body = data["description"]
        if data.get("location") is not None:
            ev_obj.location = data["location"]
        if data.get("attendees") is not None:
            ev_obj.attendees.clear()
            ev_obj.attendees.add(list(data["attendees"]))
        if data.get("recurrence") is not None:
            _apply_recurrence(ev_obj, data["recurrence"])

    def create(self, event: CalendarEvent) -> CalendarEvent:
        ev_obj = self._calendar.new_event()
        self._apply(ev_obj, dict(event))
        ev_obj.save()
        return _to_event(ev_obj)

    def update(self, event_id: str, patch: dict) -> CalendarEvent:
        ev_obj = self._calendar.get_event(event_id)
        if ev_obj is None:
            raise KeyError(event_id)
        self._apply(ev_obj, patch)
        ev_obj.save()
        return _to_event(ev_obj)

    def delete(self, event_id: str) -> None:
        ev_obj = self._calendar.get_event(event_id)
        if ev_obj is None:
            raise KeyError(event_id)
        ev_obj.delete()

    def list(self, start: str, end: str, query: str | None = None) -> list[CalendarEvent]:
        lo = _parse_iso(start)
        hi = _parse_iso(end)
        q = (
            Query()
            .on_attribute("start")
            .greater_equal(lo)
            .chain("and")
            .on_attribute("end")
            .less_equal(hi)
        )
        events = self._calendar.get_events(query=q, include_recurring=True, limit=100)
        out: list[CalendarEvent] = []
        needle = query.lower() if query else None
        for item in events:
            mapped = _to_event(item)
            if needle:
                hay = f"{mapped.get('title', '')} {mapped.get('description', '')}".lower()
                if needle not in hay:
                    continue
            out.append(mapped)
        return out

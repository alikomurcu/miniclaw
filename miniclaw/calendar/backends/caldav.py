"""CalDAV backend (works with iCloud, Fastmail, Nextcloud, Radicale, Baikal, ...)."""

from __future__ import annotations

import os
import uuid
from datetime import datetime
from typing import Any

try:
    import caldav
    from caldav.lib.error import NotFoundError
    from icalendar import Calendar as ICal, Event as IEvent, vText
except ImportError as e:
    raise ImportError(
        "CalDAV backend requires the caldav and icalendar packages. "
        "Install with: pip install miniclaw[calendar-caldav]"
    ) from e

from ..base import CalendarBackend
from ..config import CalendarConfig
from ..rrule import build_rrule, parse_rrule
from ..types import CalendarEvent


def _parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _vevent_to_event(vevent: Any, event_id: str) -> CalendarEvent:
    def _get(name: str) -> str:
        val = vevent.get(name)
        return str(val) if val is not None else ""

    def _get_dt(name: str) -> str:
        val = vevent.get(name)
        if val is None:
            return ""
        dt = val.dt
        if isinstance(dt, datetime):
            return dt.isoformat()
        return str(dt)

    ev: CalendarEvent = {
        "id": event_id,
        "title": _get("summary"),
        "start": _get_dt("dtstart"),
        "end": _get_dt("dtend"),
    }
    desc = _get("description")
    if desc:
        ev["description"] = desc
    loc = _get("location")
    if loc:
        ev["location"] = loc
    attendees = vevent.get("attendee") or []
    if not isinstance(attendees, list):
        attendees = [attendees]
    emails = []
    for a in attendees:
        s = str(a)
        emails.append(s[7:] if s.lower().startswith("mailto:") else s)
    if emails:
        ev["attendees"] = emails
    rrule_val = vevent.get("rrule")
    if rrule_val is not None:
        try:
            rrule_str = rrule_val.to_ical().decode() if hasattr(rrule_val, "to_ical") else str(rrule_val)
        except Exception:
            rrule_str = str(rrule_val)
        parsed = parse_rrule(rrule_str)
        if parsed:
            ev["recurrence"] = parsed
    return ev


def _build_ical(event: CalendarEvent, uid: str) -> bytes:
    cal = ICal()
    cal.add("prodid", "-//miniclaw//calendar//EN")
    cal.add("version", "2.0")
    ie = IEvent()
    ie.add("uid", uid)
    ie.add("summary", event.get("title", ""))
    ie.add("dtstart", _parse_iso(event["start"]))
    ie.add("dtend", _parse_iso(event["end"]))
    if event.get("description"):
        ie.add("description", event["description"])
    if event.get("location"):
        ie.add("location", vText(event["location"]))
    for a in event.get("attendees") or []:
        ie.add("attendee", f"mailto:{a}")
    rec = event.get("recurrence")
    if rec:
        ie.add("rrule", _rrule_to_dict(rec))
    cal.add_component(ie)
    return cal.to_ical()


def _rrule_to_dict(rec: dict) -> dict:
    """Parse our RRULE string back into the dict-of-lists format icalendar expects."""
    rrule_str = build_rrule(rec)  # type: ignore[arg-type]
    out: dict[str, Any] = {}
    for part in rrule_str.split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k in ("BYDAY",):
            out[k] = v.split(",")
        elif k in ("INTERVAL", "COUNT"):
            out[k] = int(v)
        else:
            out[k] = v
    return out


class CalDavCalendarBackend(CalendarBackend):
    def __init__(self, cfg: CalendarConfig) -> None:
        if not cfg.caldav_url:
            raise ValueError("caldav backend requires caldav_url")
        if not cfg.username:
            raise ValueError("caldav backend requires username")
        if not cfg.api_key_env:
            raise ValueError("caldav backend requires api_key_env (env var holding password)")
        password = os.environ.get(cfg.api_key_env)
        if not password:
            raise RuntimeError(f"environment variable {cfg.api_key_env} is not set")

        self._client = caldav.DAVClient(url=cfg.caldav_url, username=cfg.username, password=password)
        principal = self._client.principal()
        if cfg.calendar_id and cfg.calendar_id != "primary":
            self._calendar = principal.calendar(name=cfg.calendar_id)
        else:
            cals = principal.calendars()
            if not cals:
                raise RuntimeError("no calendars found on this CalDAV principal")
            self._calendar = cals[0]

    def _find(self, event_id: str) -> Any:
        try:
            return self._calendar.event_by_uid(event_id)
        except NotFoundError as e:
            raise KeyError(event_id) from e

    def create(self, event: CalendarEvent) -> CalendarEvent:
        uid = uuid.uuid4().hex
        ical_bytes = _build_ical(event, uid)
        self._calendar.save_event(ical_bytes.decode("utf-8"))
        return {**event, "id": uid}

    def update(self, event_id: str, patch: dict) -> CalendarEvent:
        obj = self._find(event_id)
        ical = obj.icalendar_instance
        vevent = next(c for c in ical.subcomponents if c.name == "VEVENT")
        if patch.get("title") is not None:
            vevent["summary"] = patch["title"]
        if patch.get("start") is not None:
            vevent.pop("dtstart", None)
            vevent.add("dtstart", _parse_iso(patch["start"]))
        if patch.get("end") is not None:
            vevent.pop("dtend", None)
            vevent.add("dtend", _parse_iso(patch["end"]))
        if patch.get("description") is not None:
            vevent["description"] = patch["description"]
        if patch.get("location") is not None:
            vevent["location"] = vText(patch["location"])
        if patch.get("attendees") is not None:
            vevent.pop("attendee", None)
            for a in patch["attendees"]:
                vevent.add("attendee", f"mailto:{a}")
        if patch.get("recurrence") is not None:
            vevent.pop("rrule", None)
            vevent.add("rrule", _rrule_to_dict(patch["recurrence"]))
        obj.data = ical.to_ical().decode("utf-8")
        obj.save()
        return _vevent_to_event(vevent, event_id)

    def delete(self, event_id: str) -> None:
        obj = self._find(event_id)
        obj.delete()

    def list(self, start: str, end: str, query: str | None = None) -> list[CalendarEvent]:
        lo = _parse_iso(start)
        hi = _parse_iso(end)
        objs = self._calendar.search(start=lo, end=hi, event=True, expand=True)
        out: list[CalendarEvent] = []
        needle = query.lower() if query else None
        for obj in objs:
            ical = obj.icalendar_instance
            for vevent in (c for c in ical.subcomponents if c.name == "VEVENT"):
                uid = str(vevent.get("uid", ""))
                mapped = _vevent_to_event(vevent, uid)
                if needle:
                    hay = f"{mapped.get('title', '')} {mapped.get('description', '')}".lower()
                    if needle not in hay:
                        continue
                out.append(mapped)
        out.sort(key=lambda e: e["start"])
        return out

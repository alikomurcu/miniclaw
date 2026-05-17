"""Google Calendar backend (via google-api-python-client)."""

from __future__ import annotations

import os
from typing import Any

try:
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
except ImportError as e:
    raise ImportError(
        "Google Calendar backend requires google-api-python-client and google-auth. "
        "Install with: pip install miniclaw[calendar-google]"
    ) from e

from ..base import CalendarBackend
from ..config import CalendarConfig
from ..rrule import build_rrule, parse_rrule
from ..types import CalendarEvent


def _to_event(item: dict[str, Any]) -> CalendarEvent:
    start = item.get("start", {})
    end = item.get("end", {})
    ev: CalendarEvent = {
        "id": item["id"],
        "title": item.get("summary", ""),
        "start": start.get("dateTime") or start.get("date") or "",
        "end": end.get("dateTime") or end.get("date") or "",
    }
    if "description" in item:
        ev["description"] = item["description"]
    if "location" in item:
        ev["location"] = item["location"]
    attendees = [a.get("email") for a in item.get("attendees", []) if a.get("email")]
    if attendees:
        ev["attendees"] = attendees
    rrules = [r for r in item.get("recurrence", []) if r.upper().startswith("RRULE:")]
    if rrules:
        parsed = parse_rrule(rrules[0])
        if parsed:
            ev["recurrence"] = parsed
    return ev


def _to_body(event: CalendarEvent, tz: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "summary": event.get("title"),
        "start": {"dateTime": event["start"], "timeZone": tz},
        "end": {"dateTime": event["end"], "timeZone": tz},
    }
    if event.get("description") is not None:
        body["description"] = event["description"]
    if event.get("location") is not None:
        body["location"] = event["location"]
    if event.get("attendees"):
        body["attendees"] = [{"email": e} for e in event["attendees"]]
    rec = event.get("recurrence")
    if rec:
        body["recurrence"] = [f"RRULE:{build_rrule(rec)}"]
    return body


class GoogleCalendarBackend(CalendarBackend):
    def __init__(self, cfg: CalendarConfig) -> None:
        if not cfg.credentials_file:
            raise ValueError("google backend requires credentials_file (OAuth token JSON path)")
        token_path = os.path.expanduser(cfg.credentials_file)
        creds = Credentials.from_authorized_user_file(token_path)
        self._service = build("calendar", "v3", credentials=creds, cache_discovery=False)
        self._cal_id = cfg.calendar_id or "primary"
        self._tz = cfg.timezone or "UTC"

    def create(self, event: CalendarEvent) -> CalendarEvent:
        body = _to_body(event, self._tz)
        created = self._service.events().insert(calendarId=self._cal_id, body=body).execute()
        return _to_event(created)

    def update(self, event_id: str, patch: dict) -> CalendarEvent:
        body: dict[str, Any] = {}
        if patch.get("title") is not None:
            body["summary"] = patch["title"]
        if patch.get("start") is not None:
            body["start"] = {"dateTime": patch["start"], "timeZone": self._tz}
        if patch.get("end") is not None:
            body["end"] = {"dateTime": patch["end"], "timeZone": self._tz}
        if patch.get("description") is not None:
            body["description"] = patch["description"]
        if patch.get("location") is not None:
            body["location"] = patch["location"]
        if patch.get("attendees") is not None:
            body["attendees"] = [{"email": e} for e in patch["attendees"]]
        if patch.get("recurrence") is not None:
            body["recurrence"] = [f"RRULE:{build_rrule(patch['recurrence'])}"]
        try:
            updated = self._service.events().patch(
                calendarId=self._cal_id, eventId=event_id, body=body
            ).execute()
        except HttpError as e:
            if e.resp.status == 404:
                raise KeyError(event_id) from e
            raise
        return _to_event(updated)

    def delete(self, event_id: str) -> None:
        try:
            self._service.events().delete(calendarId=self._cal_id, eventId=event_id).execute()
        except HttpError as e:
            if e.resp.status == 404:
                raise KeyError(event_id) from e
            raise

    def list(self, start: str, end: str, query: str | None = None) -> list[CalendarEvent]:
        kwargs: dict[str, Any] = {
            "calendarId": self._cal_id,
            "timeMin": start,
            "timeMax": end,
            "singleEvents": True,
            "orderBy": "startTime",
            "maxResults": 100,
        }
        if query:
            kwargs["q"] = query
        resp = self._service.events().list(**kwargs).execute()
        return [_to_event(item) for item in resp.get("items", [])]

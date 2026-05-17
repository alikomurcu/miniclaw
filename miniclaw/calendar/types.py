"""CalendarEvent and Recurrence — canonical shapes used across all backends."""

from __future__ import annotations

from typing import NotRequired, TypedDict


class Recurrence(TypedDict):
    frequency: str                       # daily | weekly | monthly | yearly
    interval: NotRequired[int]           # every N units (default 1)
    count: NotRequired[int]              # number of occurrences (xor with `until`)
    until: NotRequired[str]              # ISO 8601 end date/datetime (xor with `count`)
    byday: NotRequired[list[str]]        # ["MO","TU","WE","TH","FR","SA","SU"]


class CalendarEvent(TypedDict):
    id: NotRequired[str]
    title: str
    start: str
    end: str
    description: NotRequired[str]
    attendees: NotRequired[list[str]]
    location: NotRequired[str]
    recurrence: NotRequired[Recurrence]

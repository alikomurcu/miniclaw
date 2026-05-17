"""Factory: dispatch CalendarConfig to the matching backend, lazy-importing SDKs."""

from __future__ import annotations

from .base import CalendarBackend
from .config import CalendarConfig


def make_calendar_backend(cfg: CalendarConfig) -> CalendarBackend:
    p = (cfg.provider or "test").lower()

    if p == "test":
        from .backends.test_backend import TestCalendarBackend
        return TestCalendarBackend()

    if p == "google":
        from .backends.google import GoogleCalendarBackend
        return GoogleCalendarBackend(cfg)

    if p == "microsoft":
        from .backends.microsoft import MicrosoftCalendarBackend
        return MicrosoftCalendarBackend(cfg)

    if p == "caldav":
        from .backends.caldav import CalDavCalendarBackend
        return CalDavCalendarBackend(cfg)

    raise ValueError(f"unknown calendar provider: {cfg.provider!r}")

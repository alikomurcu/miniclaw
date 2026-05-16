"""CalendarConfig — TOML-driven configuration mirroring LLMConfig."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CalendarConfig:
    provider: str = "test"
    credentials_file: str | None = None
    api_key_env: str | None = None
    calendar_id: str = "primary"
    client_id: str | None = None
    tenant_id: str | None = None
    caldav_url: str | None = None
    username: str | None = None
    timezone: str = "UTC"

"""Helpers to convert between a structured Recurrence dict and an iCal RRULE string."""

from __future__ import annotations

from datetime import datetime

from .types import Recurrence


_FREQ_TO_RFC = {"daily": "DAILY", "weekly": "WEEKLY", "monthly": "MONTHLY", "yearly": "YEARLY"}
_FREQ_FROM_RFC = {v: k for k, v in _FREQ_TO_RFC.items()}
_VALID_DAYS = {"MO", "TU", "WE", "TH", "FR", "SA", "SU"}


def _to_rfc_until(s: str) -> str:
    if "T" not in s:
        return datetime.fromisoformat(s).strftime("%Y%m%d")
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is not None:
        from datetime import timezone
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.strftime("%Y%m%dT%H%M%SZ")


def build_rrule(rec: Recurrence) -> str:
    """Serialise a Recurrence dict to an iCal RRULE string (without the 'RRULE:' prefix)."""
    freq = _FREQ_TO_RFC.get(rec.get("frequency", "").lower())
    if not freq:
        raise ValueError(f"unknown recurrence frequency: {rec.get('frequency')!r}")
    parts = [f"FREQ={freq}"]
    if rec.get("interval") is not None:
        parts.append(f"INTERVAL={int(rec['interval'])}")
    if rec.get("count") is not None and rec.get("until") is not None:
        raise ValueError("recurrence: specify either 'count' or 'until', not both")
    if rec.get("count") is not None:
        parts.append(f"COUNT={int(rec['count'])}")
    if rec.get("until") is not None:
        parts.append(f"UNTIL={_to_rfc_until(rec['until'])}")
    days = rec.get("byday")
    if days:
        normalised = []
        for d in days:
            u = d.upper()
            if u not in _VALID_DAYS:
                raise ValueError(f"recurrence: invalid weekday {d!r}")
            normalised.append(u)
        parts.append("BYDAY=" + ",".join(normalised))
    return ";".join(parts)


def parse_rrule(rrule: str) -> Recurrence | None:
    """Best-effort RRULE → Recurrence. Returns None on parse failure or unsupported parts."""
    if not rrule:
        return None
    s = rrule.strip()
    if s.upper().startswith("RRULE:"):
        s = s[6:]
    rec: dict = {}
    try:
        for raw in s.split(";"):
            if not raw or "=" not in raw:
                continue
            k, v = raw.split("=", 1)
            k = k.upper().strip()
            v = v.strip()
            if k == "FREQ":
                rec["frequency"] = _FREQ_FROM_RFC.get(v.upper(), v.lower())
            elif k == "INTERVAL":
                rec["interval"] = int(v)
            elif k == "COUNT":
                rec["count"] = int(v)
            elif k == "UNTIL":
                rec["until"] = _from_rfc_until(v)
            elif k == "BYDAY":
                rec["byday"] = [d.strip().upper() for d in v.split(",") if d.strip()]
    except Exception:
        return None
    return rec or None  # type: ignore[return-value]


def _from_rfc_until(v: str) -> str:
    if v.endswith("Z") and "T" in v:
        return datetime.strptime(v, "%Y%m%dT%H%M%SZ").isoformat() + "+00:00"
    if "T" in v:
        return datetime.strptime(v, "%Y%m%dT%H%M%S").isoformat()
    return datetime.strptime(v, "%Y%m%d").date().isoformat()

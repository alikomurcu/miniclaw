"""Human-in-the-loop permission gate.

The Engine calls `gate.request(...)` between Reason and Act. The gate
renders the proposed tool call and blocks on stdin until the user
approves or denies.

PoC policy: every tool call is gated (per Task 03). The `side_effect`
flag from SKILL.md is surfaced in the prompt so the user can tell
mutating calls from read-only ones at a glance. A future config can
auto-allow read-only tools.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, TextIO


class Decision(Enum):
    ALLOW_ONCE = "allow_once"
    ALLOW_SESSION = "allow_session"
    DENY = "deny"


@dataclass
class PermissionGate:
    """Blocking, stdin-driven permission prompt.

    Options:
        auto_yes: approve every request without prompting (eval / CI mode).
        input_stream / output_stream: injectable for tests.
    """

    auto_yes: bool = False
    input_stream: TextIO = field(default_factory=lambda: sys.stdin)
    output_stream: TextIO = field(default_factory=lambda: sys.stdout)
    _session_allowed: set[str] = field(default_factory=set)

    def request(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        side_effect: bool = True,
    ) -> Decision:
        if self.auto_yes:
            return Decision.ALLOW_ONCE

        if tool_name in self._session_allowed:
            self._write(f"[permission] auto-allowing '{tool_name}' (session).\n")
            return Decision.ALLOW_SESSION

        self._render(tool_name, tool_input, side_effect)
        answer = self._read_line()

        if answer in ("a", "all", "always", "s", "session"):
            self._session_allowed.add(tool_name)
            return Decision.ALLOW_SESSION
        if answer in ("", "y", "yes"):
            return Decision.ALLOW_ONCE
        return Decision.DENY

    # ------------------------------------------------------------------

    def _render(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        side_effect: bool,
    ) -> None:
        tag = "WRITE" if side_effect else "READ"
        banner = "=" * 60
        pretty = json.dumps(tool_input, indent=2, ensure_ascii=False)
        self._write(
            f"\n{banner}\n"
            f"[permission] tool={tool_name}  type={tag}\n"
            f"input:\n{pretty}\n"
            f"{banner}\n"
            f"Approve? [y]es / [a]ll-this-session / [n]o: "
        )

    def _write(self, text: str) -> None:
        self.output_stream.write(text)
        self.output_stream.flush()

    def _read_line(self) -> str:
        line = self.input_stream.readline()
        return line.strip().lower()

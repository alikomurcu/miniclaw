"""Thin adapter over MCPRouter.

Keeps the `.specs() / .call()` interface the Engine depends on, so the
Engine never imports the router directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..llm import ToolSpec
from .mcp_router import MCPRouter, ToolError

__all__ = ["ToolError", "ToolRegistry", "default_registry"]


DEFAULT_SKILLS_DIR = Path(".claude/skills")


class ToolRegistry:
    def __init__(self, router: MCPRouter) -> None:
        self._router = router

    def specs(self) -> list[ToolSpec]:
        return self._router.specs()

    def call(self, name: str, tool_input: dict[str, Any]) -> str:
        return self._router.call(name, tool_input)

    def names(self) -> list[str]:
        return [s.name for s in self._router.specs()]

    def side_effect(self, name: str) -> bool:
        """Whether calling `name` mutates external state. Defaults to True
        (safe default: treat unknown tools as mutating)."""
        try:
            return self._router.skill(name).side_effect
        except Exception:
            return True


def default_registry(
    skills_dir: Path | str = DEFAULT_SKILLS_DIR,
) -> ToolRegistry:
    router = MCPRouter(skills_dir).discover()
    return ToolRegistry(router)

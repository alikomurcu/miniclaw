"""Native LangChain Tool Registry.

Provides native Python `@tool` functions for the engine.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Optional

from langchain_core.tools import BaseTool, tool

from .. import skills as _skills
from ..memory import long_term


class ToolError(Exception):
    pass


@tool
def read_file(path: str) -> str:
    """Reads a file from the local filesystem. Use for inspecting file contents."""
    try:
        return Path(path).read_text(encoding="utf-8")
    except Exception as e:
        raise ToolError(f"Error reading file {path}: {e}")


@tool
def run_shell(command: str, cwd: Optional[str] = None) -> str:
    """Execute a shell command and return its combined stdout/stderr. Use for filesystem listings, git commands, running tests, etc."""
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            raise ToolError(f"exit {proc.returncode}" + (f": {stderr}" if stderr else ""))
        return proc.stdout
    except subprocess.TimeoutExpired as e:
        raise ToolError(f"timed out after {e.timeout}s")
    except Exception as e:
        raise ToolError(f"Error executing command: {e}")


@tool
def internet_search(query: str) -> str:
    """Search the internet for information using DuckDuckGo. Use this for general knowledge, news, or looking up documentation."""
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
            if not results:
                return f"No results found for '{query}'"
            
            output = [f"Search results for '{query}':\n"]
            for r in results:
                output.append(f"Title: {r.get('title', 'N/A')}")
                output.append(f"Snippet: {r.get('body', 'N/A')}")
                output.append(f"Link: {r.get('href', 'N/A')}\n")
            return "\n".join(output)
    except Exception as e:
        raise ToolError(f"Search failed: {e}")


@tool
def think(thought: str) -> str:
    """A scratchpad for complex reasoning. Use this to plan, analyze, or verify your steps before acting. The content you provide will be echoed back to you."""
    return thought


@tool
def remember(note: str, section: str = "Facts") -> str:
    """Persist a short note to AGENTS.md so future sessions can read it.

    Use for: durable facts about the project, user identity/preferences,
    decisions, and open questions. Do NOT use for ephemeral state from
    the current task. Valid sections: "Facts" (default), "Open Questions".
    Avoid writing to "Preferences" — that's human-curated.
    """
    try:
        return long_term.append_note(note=note, section=section)
    except Exception as e:
        raise ToolError(f"remember failed: {e}")


@tool
def load_skill(name: str) -> str:
    """Fetch the full body of a skill/playbook by name.

    The system prompt lists available skills with a one-line description.
    Call this when a task matches one of those descriptions and you need
    the full procedure. The returned text is authoritative guidance for
    how to proceed.
    """
    try:
        return _skills.load_body(name)
    except KeyError as e:
        raise ToolError(str(e))
    except Exception as e:
        raise ToolError(f"load_skill failed: {e}")


@tool
def forget(pattern: str, section: str = "") -> str:
    """Remove lines from AGENTS.md whose text contains `pattern` (case-insensitive).

    Limit to a specific section by passing its name; leave empty to search
    all sections. Use when a stored fact becomes wrong or obsolete.
    """
    try:
        return long_term.forget_matching(
            pattern=pattern,
            section=section or None,
        )
    except Exception as e:
        raise ToolError(f"forget failed: {e}")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: list[BaseTool] = [
            read_file, run_shell, internet_search, think,
            remember, forget, load_skill,
        ]
        self._side_effects: dict[str, bool] = {
            "read_file": False,
            "run_shell": True,
            "internet_search": False,
            "think": False,
            "remember": True,
            "forget": True,
            "load_skill": False,
        }

    def get_tools(self) -> list[BaseTool]:
        """Returns LangChain tools."""
        return self._tools

    def call(self, name: str, tool_input: dict[str, Any]) -> str:
        for t in self._tools:
            if t.name == name:
                try:
                    return str(t.invoke(tool_input))
                except Exception as e:
                    raise ToolError(str(e))
        raise ToolError(f"unknown tool: {name}")

    def side_effect(self, name: str) -> bool:
        """Whether calling `name` mutates external state. Defaults to True."""
        return self._side_effects.get(name, True)


def default_registry() -> ToolRegistry:
    return ToolRegistry()

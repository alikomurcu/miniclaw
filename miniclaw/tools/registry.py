"""Native LangChain Tool Registry.

Provides native Python `@tool` functions for the engine.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Optional

from langchain_core.tools import BaseTool, tool
from langchain_core.language_models.chat_models import BaseChatModel

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from miniclaw.trace import TraceWriter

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
def notify_user(message: str) -> str:
    """Push a message to the user via Telegram.

    Use to proactively surface information outside the current turn — e.g.
    when a long-running task finishes, or when an alert is worth pushing
    even if the user isn't actively chatting. Requires the [telegram]
    section configured in miniclaw.toml.
    """
    from miniclaw.telegram_bot import load_telegram_config, send_notification

    cfg = load_telegram_config()
    if not cfg.enabled:
        raise ToolError(
            "telegram is not configured — set [telegram] in miniclaw.toml"
        )
    rc = send_notification(message, cfg)
    if rc != 0:
        raise ToolError("telegram send failed (see server logs)")
    return "notified"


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


def _make_deep_research_tool(llm: BaseChatModel, trace_writer: 'TraceWriter | None' = None) -> BaseTool:
    """Create a deep_research tool backed by the research subagent graph."""
    from miniclaw.research import build_research_graph, run_research

    research_graph = build_research_graph(llm)

    @tool
    def deep_research(query: str) -> str:
        """Delegate a complex research task to a specialist research sub-agent.
        The sub-agent will perform multi-hop web searches, inspect relevant
        webpages in detail, and return a comprehensive research summary.
        Use this when a question requires gathering and synthesising information
        from multiple web sources."""
        return run_research(research_graph, query, trace_writer)

    return deep_research


class ToolRegistry:
    def __init__(self, llm: BaseChatModel | None = None, trace_writer: 'TraceWriter | None' = None) -> None:
        from .calendar_tools import (
            calendar_create_event,
            calendar_update_event,
            calendar_delete_event,
            calendar_list_events,
        )

        self._tools: list[BaseTool] = [
            read_file,
            run_shell,
            internet_search,
            think,
            remember,
            forget,
            load_skill,
            notify_user,
            calendar_create_event,
            calendar_update_event,
            calendar_delete_event,
            calendar_list_events,
        ]
        self._side_effects: dict[str, bool] = {
            "read_file": False,
            "run_shell": True,
            "internet_search": False,
            "think": False,
            "remember": True,
            "forget": True,
            "load_skill": False,
            "notify_user": True,
            "calendar_create_event": True,
            "calendar_update_event": True,
            "calendar_delete_event": True,
            "calendar_list_events": False,
            "deep_research": False,
        }
        if llm is not None:
            self._tools.append(_make_deep_research_tool(llm, trace_writer))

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


def default_registry(llm: BaseChatModel | None = None, trace_writer: 'TraceWriter | None' = None) -> ToolRegistry:
    return ToolRegistry(llm=llm, trace_writer=trace_writer)

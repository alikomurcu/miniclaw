"""Interactive REPL chrome: welcome banner + slash-command palette.

Uses prompt_toolkit so the user gets live slash-command completion (typing
`/` immediately surfaces a menu with descriptions, similar to Claude
Code). The agent loop itself stays in main.py — this module owns
presentation only.
"""

from __future__ import annotations

from dataclasses import dataclass

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.styles import Style


PANDA = r"""
   ▄▀▀▀▀▄    ▄▀▀▀▀▄
   █ ▀▀ █    █ ▀▀ █
   ▀▄▄▄▄▀▀▀▀▀▀▄▄▄▄▀
     ▄▀▀▀▀▀▀▀▀▀▀▄
    █  ●      ●  █
    █     ╷╷     █
    █     ◡◡     █
     ▀▄▄▄▄▄▄▄▄▄▄▀
"""


@dataclass(frozen=True)
class SlashCommand:
    name: str
    description: str


COMMANDS: list[SlashCommand] = [
    SlashCommand("/help",    "show this command list"),
    SlashCommand("/new",     "start a new session (clears history)"),
    SlashCommand("/session", "show detailed session info (context, lifecycle, memory)"),
    SlashCommand("/resume",  "pick a saved session to switch to"),
    SlashCommand("/mem",     "show memory subsystem stats"),
    SlashCommand("/compact", "summarize older turns now (ignores threshold)"),
    SlashCommand("/delete",  "delete a saved session (picker if no id given)"),
    SlashCommand("/prune",   "/prune <days> — delete sessions inactive longer than DAYS"),
    SlashCommand("/exit",    "leave the REPL"),
    SlashCommand("/quit",    "leave the REPL"),
]


class SlashCompleter(Completer):
    """Pops a completion menu the moment the user types `/`."""

    def __init__(self, commands: list[SlashCommand]) -> None:
        self.commands = commands

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/"):
            return
        for cmd in self.commands:
            if cmd.name.startswith(text):
                yield Completion(
                    cmd.name,
                    start_position=-len(text),
                    display=cmd.name,
                    display_meta=cmd.description,
                )


_STYLE = Style.from_dict({
    "prompt":                              "ansicyan bold",
    "completion-menu":                     "bg:#1c1c1c",
    "completion-menu.completion":          "bg:#1c1c1c #d7d7d7",
    "completion-menu.completion.current":  "bg:#5f87af #ffffff bold",
    "completion-menu.meta.completion":     "bg:#1c1c1c #6c6c6c",
    "completion-menu.meta.completion.current": "bg:#5f87af #eeeeee",
    "bottom-toolbar":                      "bg:#1c1c1c #d7d7d7",
    "bottom-toolbar.bar.full":             "bg:#1c1c1c #5fafff",
    "bottom-toolbar.bar.empty":            "bg:#1c1c1c #444444",
    "bottom-toolbar.label":                "bg:#1c1c1c #888888",
    "bottom-toolbar.value":                "bg:#1c1c1c #ffffff bold",
    "bottom-toolbar.warn":                 "bg:#1c1c1c #ffaa00 bold",
})


_BAR_WIDTH = 14


def _format_bar(used: int, total: int) -> tuple[str, str]:
    """Return (filled_blocks, empty_blocks) of length _BAR_WIDTH total."""
    if total <= 0:
        return "", "▱" * _BAR_WIDTH
    ratio = min(used / total, 1.0)
    filled = int(round(ratio * _BAR_WIDTH))
    return "▰" * filled, "▱" * (_BAR_WIDTH - filled)


def format_toolbar(stats: dict) -> list[tuple[str, str]]:
    """Render the prompt_toolkit bottom toolbar from an engine stats dict."""
    used = stats.get("tokens_est", 0)
    total = stats.get("compact_threshold", 0) or 1
    pct = int(round(100 * min(used / total, 1.0)))
    filled, empty = _format_bar(used, total)
    bar_class = "class:bottom-toolbar.warn" if pct >= 90 else "class:bottom-toolbar.value"

    return [
        ("class:bottom-toolbar.label", " session "),
        ("class:bottom-toolbar.value", stats.get("thread_id", "?")),
        ("class:bottom-toolbar.label", "  │  ctx "),
        ("class:bottom-toolbar.bar.full", filled),
        ("class:bottom-toolbar.bar.empty", empty),
        (bar_class, f" {pct:>3}% "),
        ("class:bottom-toolbar.label", f"({used}/{total})"),
        ("class:bottom-toolbar.label", "  │  msgs "),
        ("class:bottom-toolbar.value", str(stats.get("messages", 0))),
        ("class:bottom-toolbar.label", "  │  steps "),
        ("class:bottom-toolbar.value", str(stats.get("steps", 0))),
        ("class:bottom-toolbar.label", "  │  compactions "),
        ("class:bottom-toolbar.value", str(stats.get("compactions", 0))),
    ]


def make_session(bottom_toolbar=None) -> PromptSession:
    return PromptSession(
        completer=SlashCompleter(COMMANDS),
        complete_while_typing=True,
        style=_STYLE,
        bottom_toolbar=bottom_toolbar,
        refresh_interval=0.5,
    )


def read_input(session: PromptSession) -> str:
    return session.prompt(HTML("<prompt>❯ </prompt>"))


def help_text() -> str:
    width = max(len(c.name) for c in COMMANDS)
    return "\n".join(f"  {c.name.ljust(width)}  {c.description}" for c in COMMANDS)


# ANSI helpers — no extra deps.
_BOLD = "\033[1m"
_DIM  = "\033[2m"
_RESET = "\033[0m"
_CYAN = "\033[96m"
_MAGENTA = "\033[95m"
_GREEN = "\033[92m"
_WHITE = "\033[97m"


def _humanize_age(seconds: float) -> str:
    if seconds <= 0:
        return "never"
    if seconds < 60:
        return f"{int(seconds)}s ago"
    if seconds < 3600:
        return f"{int(seconds / 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds / 3600)}h ago"
    return f"{int(seconds / 86400)}d ago"


def _trunc(text: str | None, n: int = 70) -> str:
    if not text:
        return "—"
    s = str(text).strip().replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def print_session_panel(details: dict, provider: str, model: str | None) -> None:
    """Detailed panel: identity, lifecycle, context usage with bar, memory state."""
    import time as _time
    now = _time.time()
    width = 70
    bar = "─" * (width - 2)

    used = details.get("tokens_est", 0)
    total = details.get("compact_threshold", 0) or 1
    pct = int(round(100 * min(used / total, 1.0)))
    filled, empty = _format_bar(used, total)
    pct_color = _MAGENTA if pct >= 90 else _CYAN

    created = details.get("created_at")
    last_active = details.get("last_active")

    def row(label: str, value: str) -> None:
        print(f"  {_DIM}{label:<14}{_RESET} {value}")

    print()
    print(f"  {_CYAN}╭{bar}╮{_RESET}")
    title = "  Session details"
    pad = (width - 2) - len(title)
    print(f"  {_CYAN}│{_RESET}{_BOLD}{_WHITE}{title}{_RESET}{' ' * pad}{_CYAN}│{_RESET}")
    print(f"  {_CYAN}╰{bar}╯{_RESET}")
    row("session",   f"{_GREEN}{details.get('thread_id', '?')}{_RESET}")
    row("provider",  f"{_CYAN}{provider}{_RESET}  {_DIM}model:{_RESET} {_CYAN}{model or '<default>'}{_RESET}")
    row("created",   _humanize_age(now - created) if created else "never")
    row("last seen", _humanize_age(now - last_active) if last_active else "never")
    row("first task", _trunc(details.get("first_task")))
    row("last input", _trunc(details.get("last_user_msg")))
    print()
    row("context",
        f"{pct_color}{filled}{_RESET}{_DIM}{empty}{_RESET}  "
        f"{_BOLD}{pct_color}{pct}%{_RESET}  "
        f"{_DIM}({used} / {total} tokens){_RESET}")
    row("messages",  f"{_BOLD}{details.get('messages', 0)}{_RESET}")
    row("steps",     f"{_BOLD}{details.get('steps', 0)}{_RESET}  "
                     f"{_DIM}(max {details.get('max_steps', 0)}){_RESET}")
    row("compactions", f"{_BOLD}{details.get('compactions', 0)}{_RESET}")
    row("AGENTS.md", f"{details.get('agents_md_bytes', 0)} B")
    row("skills",    f"{details.get('skills', 0)} loaded")
    print()


def print_welcome(session_id: str, provider: str, model: str | None) -> None:
    print()
    for line in PANDA.strip("\n").splitlines():
        print(f"  {_WHITE}{line}{_RESET}")
    print()
    print(f"  {_BOLD}{_MAGENTA}Welcome to MiniClaw{_RESET}  "
          f"{_DIM}— your friendly local agent{_RESET}")
    print()
    print(f"  {_DIM}provider:{_RESET} {_CYAN}{provider}{_RESET}"
          f"   {_DIM}model:{_RESET} {_CYAN}{model or '<default>'}{_RESET}")
    print(f"  {_DIM}session:{_RESET}  {_GREEN}{session_id}{_RESET}")
    print()
    print(f"  {_DIM}tip:{_RESET} type {_BOLD}/{_RESET} to see commands, "
          f"{_BOLD}/help{_RESET} for the full list, "
          f"{_BOLD}/exit{_RESET} to leave")
    print()

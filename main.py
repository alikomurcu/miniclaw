"""Entrypoint.

Examples:
    python main.py                                  # mock provider
    python main.py --provider anthropic --model claude-opus-4-7
    python main.py --provider openai    --model gpt-4o-mini
    python main.py --provider ollama    --model llama3.1
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from miniclaw.calendar import CalendarConfig, make_calendar_backend
from miniclaw.engine import Engine
from miniclaw.llm import LLMConfig, get_llm
from miniclaw.repl_ui import (
    format_toolbar,
    help_text,
    make_session,
    print_session_panel,
    print_welcome,
    read_input,
)
from miniclaw.sessions import (
    delete_session,
    list_session_infos,
    list_sessions,
    open_checkpointer,
    prune_sessions,
    vacuum,
)
from miniclaw.telegram_bot import (
    TelegramConfig,
    load_telegram_config,
    run_telegram_bot,
    send_notification,
)
from miniclaw.tools import calendar_tools
from miniclaw.tools.registry import default_registry
from miniclaw.trace import TraceWriter

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore


CONFIG_PATH = Path("miniclaw.toml")


def load_config(cli_args: argparse.Namespace) -> LLMConfig:
    """CLI > env > miniclaw.toml > defaults."""
    defaults: dict = {}

    if CONFIG_PATH.exists() and tomllib is not None:
        with CONFIG_PATH.open("rb") as f:
            defaults = tomllib.load(f).get("llm", {})

    provider = (
        cli_args.provider
        or os.environ.get("MINICLAW_PROVIDER")
        or defaults.get("provider")
        or "mock"
    )
    model = (
        cli_args.model
        or os.environ.get("MINICLAW_MODEL")
        or defaults.get("model")
    )
    base_url = (
        cli_args.base_url
        or os.environ.get("MINICLAW_BASE_URL")
        or defaults.get("base_url")
    )

    return LLMConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key_env=defaults.get("api_key_env"),
        temperature=float(defaults.get("temperature", 0.0)),
        max_tokens=int(defaults.get("max_tokens", 1024)),
        json_fallback=bool(defaults.get("json_fallback", False)),
    )


def load_calendar_config() -> CalendarConfig:
    """[calendar] config: env > miniclaw.toml > defaults (in-memory test backend).

    The MINICLAW_CALENDAR_* env overrides mirror the LLM MINICLAW_* pattern so the
    Docker start scripts can wire a calendar backend without editing miniclaw.toml.
    """
    section: dict = {}
    if CONFIG_PATH.exists() and tomllib is not None:
        with CONFIG_PATH.open("rb") as f:
            section = tomllib.load(f).get("calendar") or {}

    env_overrides = {
        "provider": os.environ.get("MINICLAW_CALENDAR_PROVIDER"),
        "caldav_url": os.environ.get("MINICLAW_CALENDAR_URL"),
        "username": os.environ.get("MINICLAW_CALENDAR_USERNAME"),
        "calendar_id": os.environ.get("MINICLAW_CALENDAR_ID"),
        "timezone": os.environ.get("MINICLAW_CALENDAR_TIMEZONE"),
    }
    merged = dict(section)
    merged.update({k: v for k, v in env_overrides.items() if v})

    # The CalDAV backend reads its password from the env var named by api_key_env.
    # Default it to CALENDAR_SECRET (already forwarded by compose) so -localCalendar
    # connects with no extra config.
    if str(merged.get("provider", "")).lower() == "caldav" and not merged.get("api_key_env"):
        merged["api_key_env"] = "CALENDAR_SECRET"

    known = {f for f in CalendarConfig.__dataclass_fields__}  # type: ignore[attr-defined]
    filtered = {k: v for k, v in merged.items() if k in known}
    return CalendarConfig(**filtered) if filtered else CalendarConfig()


def main() -> int:
    p = argparse.ArgumentParser(prog="miniclaw")
    p.add_argument("--provider", help="mock | anthropic | openai | openai_compat | gemini | google | ollama")
    p.add_argument("--model", help="model id (provider-specific)")
    p.add_argument("--base-url", dest="base_url", help="override endpoint (openai_compat/ollama)")
    p.add_argument(
        "--task",
        default=None,
        help="one-shot task; omit to enter interactive chat",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="auto-approve every tool call (eval/CI mode — skips the gate)",
    )
    p.add_argument(
        "--resume",
        nargs="?",
        const="__pick__",
        default=None,
        metavar="ID",
        help="resume a session: --resume picks interactively, --resume <id> resumes that id",
    )
    p.add_argument("--list-sessions", action="store_true", help="list known session ids and exit")
    p.add_argument("--delete-session", metavar="ID", help="delete one session and exit")
    p.add_argument(
        "--prune-older-than",
        type=float,
        metavar="DAYS",
        help="delete sessions inactive for more than DAYS, then exit",
    )
    p.add_argument("--graph", action="store_true", help="print the Mermaid graph of the architecture and exit")
    p.add_argument("--telegram", action="store_true", help="run as a Telegram bot (see [telegram] in miniclaw.toml)")
    p.add_argument("--notify", metavar="TEXT", help="send TEXT to allowed_user_id via Telegram and exit")
    args = p.parse_args()

    if args.list_sessions:
        infos = list_session_infos()
        if not infos:
            print("(no sessions yet)")
        else:
            now = time.time()
            for info in infos:
                age = (
                    "never"
                    if info.last_active == 0
                    else _humanize_age(now - info.last_active)
                )
                print(f"{info.thread_id}  last_active={age}")
        return 0

    if args.delete_session:
        removed = delete_session(args.delete_session)
        print(
            f"[deleted: {args.delete_session}]" if removed
            else f"[no such session: {args.delete_session}]"
        )
        return 0 if removed else 1

    if args.notify is not None:
        return send_notification(args.notify)

    if args.prune_older_than is not None:
        removed = prune_sessions(args.prune_older_than)
        if not removed:
            print(f"[nothing to prune older than {args.prune_older_than} day(s)]")
        else:
            for tid in removed:
                print(f"[pruned: {tid}]")
            vacuum()
        return 0

    config = load_config(args)
    print(f"[miniclaw] provider={config.provider} model={config.model or '<default>'}")

    try:
        llm = get_llm(config)
    except (ImportError, RuntimeError, ValueError) as e:
        print(f"[miniclaw] failed to init LLM: {e}", file=sys.stderr)
        return 2

    cal_cfg = load_calendar_config()
    calendar_tools.configure(lambda: make_calendar_backend(cal_cfg))
    print(f"[miniclaw] calendar={cal_cfg.provider}")

    workspace = os.environ.get("MINICLAW_WORKSPACE")
    if workspace:
        print(f"[miniclaw] workspace mounted at {workspace} (read-write)")

    checkpointer = open_checkpointer()
    engine = Engine(llm=llm, checkpointer=checkpointer)

    # Wire a TraceWriter so the research subagent and other tools can log.
    trace_writer = TraceWriter(session_id=engine.thread_id)
    engine.trace_writer = trace_writer
    engine.tools = default_registry(llm=engine.llm, trace_writer=trace_writer)

    if args.graph:
        print(engine.get_mermaid(xray=True))
        return 0

    if args.telegram:
        tg_cfg = load_telegram_config()
        if not tg_cfg.enabled:
            print(
                "[telegram] missing bot_token or allowed_user_id in the "
                "[telegram] section of miniclaw.toml",
                file=sys.stderr,
            )
            return 2
        return run_telegram_bot(engine, tg_cfg)

    session_id: str | None = None
    if args.resume == "__pick__":
        session_id = pick_session(engine)
        if session_id is None:
            return 0
    elif args.resume:
        session_id = args.resume

    if session_id:
        had_state = engine.resume_session(session_id)
        print(f"[{'resumed' if had_state else 'new session id'}: {session_id}]")

    if args.task is not None:
        if session_id:
            result = engine.chat(args.task, auto_yes=args.yes)
        else:
            result = engine.run(args.task, auto_yes=args.yes)
        print("\n=== RESULT ===")
        print(result.final_answer)
        print(f"({len(result.trace)} steps)")
        print(f"[session: {engine.thread_id}]")
        return 0

    return run_repl(
        engine,
        auto_yes=args.yes,
        provider=config.provider,
        model=config.model,
    )


def _humanize_age(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)}s ago"
    if seconds < 3600:
        return f"{int(seconds / 60)}m ago"
    if seconds < 86400:
        return f"{int(seconds / 3600)}h ago"
    return f"{int(seconds / 86400)}d ago"


def _session_preview(engine: Engine, thread_id: str) -> str:
    cfg = {"configurable": {"thread_id": thread_id}}
    try:
        st = engine.graph.get_state(cfg)
        msgs = st.values.get("messages", []) if st.values else []
    except Exception:
        return ""
    first_human = next((m for m in msgs if isinstance(m, HumanMessage)), None)
    if not first_human:
        return ""
    text = str(first_human.content).strip().replace("\n", " ")
    return text[:60] + ("…" if len(text) > 60 else "")


def pick_session(
    engine: Engine,
    purpose: str = "resume",
    exclude: set[str] | None = None,
) -> str | None:
    """Numbered picker. `purpose` shows in the empty-state and prompt."""
    exclude = exclude or set()
    sessions = [s for s in list_sessions() if s not in exclude]
    if not sessions:
        print(f"(no sessions to {purpose})")
        return None
    print("Sessions:")
    for i, sid in enumerate(sessions, 1):
        preview = _session_preview(engine, sid)
        marker = " (current)" if sid == engine.thread_id else ""
        suffix = f"  — {preview}" if preview else ""
        print(f"  [{i}] {sid}{marker}{suffix}")
    while True:
        try:
            raw = input(
                f"{purpose.capitalize()} which? [1-{len(sessions)}] (q to cancel): "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if raw in ("", "q", "quit", "cancel"):
            return None
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(sessions):
                return sessions[idx - 1]
        print("invalid selection")


def run_repl(
    engine: Engine,
    auto_yes: bool,
    provider: str = "",
    model: str | None = None,
) -> int:
    print_welcome(engine.thread_id, provider=provider, model=model)

    def _toolbar():
        try:
            return format_toolbar({**engine.memory_stats(),
                                   "steps": len(engine.get_trace())})
        except Exception:
            return [("class:bottom-toolbar.label", " (stats unavailable) ")]

    session = make_session(bottom_toolbar=_toolbar)
    while True:
        try:
            user_input = read_input(session).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            return 0
        if user_input == "/help":
            print(help_text())
            continue
        if user_input == "/new":
            tid = engine.reset_session()
            print(f"[new session: {tid}]")
            continue
        if user_input == "/session":
            print_session_panel(
                engine.session_details(),
                provider=provider,
                model=model,
            )
            continue
        if user_input == "/mem":
            s = engine.memory_stats()
            steps = len(engine.get_trace())
            print(
                f"[mem]"
                f"  ~{s['tokens_est']} tokens"
                f"  msgs={s['messages']}"
                f"  steps={steps}"
                f"  compactions={s['compactions']}"
                f"  (threshold >{s['compact_threshold']})\n"
                f"      AGENTS.md={s['agents_md_bytes']}B"
                f"  skills={s['skills']}"
            )
            continue
        if user_input == "/compact":
            report = engine.force_compact()
            if report.get("removed"):
                print(
                    f"[compact] {report['removed']} messages dropped, "
                    f"summary={report['summary_chars']}B, "
                    f"~{report['tokens_before']} -> ~{report['tokens_after']} tokens"
                )
            else:
                reason = report.get("reason", "no change")
                print(f"[compact] {reason}")
            continue
        if user_input.startswith("/delete"):
            parts = user_input.split(maxsplit=1)
            target = parts[1].strip() if len(parts) == 2 else None
            if target is None:
                target = pick_session(
                    engine, purpose="delete", exclude={engine.thread_id}
                )
                if target is None:
                    print("[delete cancelled]")
                    continue
            if target == engine.thread_id:
                print("[refusing to delete the active session — switch first]")
                continue
            try:
                confirm = input(f"Delete '{target}'? [y/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\n[delete cancelled]")
                continue
            if confirm not in ("y", "yes"):
                print("[delete cancelled]")
                continue
            print(
                f"[deleted: {target}]" if delete_session(target)
                else f"[no such session: {target}]"
            )
            continue
        if user_input.startswith("/prune"):
            parts = user_input.split(maxsplit=1)
            if len(parts) != 2:
                print("[usage: /prune <days>]")
                continue
            try:
                days = float(parts[1])
            except ValueError:
                print("[usage: /prune <days>]")
                continue
            removed = prune_sessions(days)
            if not removed:
                print(f"[nothing to prune older than {days} day(s)]")
            else:
                for tid in removed:
                    print(f"[pruned: {tid}]")
                vacuum()
            continue
        if user_input == "/graph":
            print(engine.get_mermaid(xray=True))
            continue
        if user_input == "/resume":
            chosen = pick_session(engine)
            if chosen is None:
                print("[resume cancelled]")
            else:
                had_state = engine.resume_session(chosen)
                print(f"[{'resumed' if had_state else 'switched to new id'}: {chosen}]")
            continue
        if user_input.startswith("/"):
            print(f"[unknown command: {user_input} — try /help]")
            continue

        try:
            result = engine.chat(user_input, auto_yes=auto_yes)
        except Exception as e:
            print(f"[error] {e}", file=sys.stderr)
            continue

        print(f"\n=== ASSISTANT ===\n{result.final_answer}")


if __name__ == "__main__":
    raise SystemExit(main())

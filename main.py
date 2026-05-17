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
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

from miniclaw.calendar import CalendarConfig, make_calendar_backend
from miniclaw.engine import Engine
from miniclaw.llm import LLMConfig, get_llm
from miniclaw.sessions import open_checkpointer, list_sessions
from miniclaw.tools import calendar_tools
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
    """Read [calendar] from miniclaw.toml; defaults to the in-memory test backend."""
    if not (CONFIG_PATH.exists() and tomllib is not None):
        return CalendarConfig()
    with CONFIG_PATH.open("rb") as f:
        section = tomllib.load(f).get("calendar") or {}
    if not section:
        return CalendarConfig()
    known = {f for f in CalendarConfig.__dataclass_fields__}  # type: ignore[attr-defined]
    filtered = {k: v for k, v in section.items() if k in known}
    return CalendarConfig(**filtered)


def render_prompt(tool_name: str, tool_input: dict, side_effect: bool) -> str:
    import json
    tag = "WRITE" if side_effect else "READ"
    banner = "=" * 60
    pretty = json.dumps(tool_input, indent=2, ensure_ascii=False)
    return (
        f"\n{banner}\n"
        f"[permission] tool={tool_name}  type={tag}\n"
        f"input:\n{pretty}\n"
        f"{banner}\n"
        f"Approve? [y]es / [a]ll-this-session / [n]o: "
    )


def run_interaction(engine: Engine, task: str | None, auto_yes: bool, session_allowed: set) -> str:
    from langgraph.types import Command
    config = {"configurable": {"thread_id": engine.thread_id}}
    
    if task is not None:
        if not engine._initialized:
            state = {
                "messages": [
                    SystemMessage(content=engine.system_prompt_compiled),
                    HumanMessage(content=task),
                ],
                "step_count": 0,
            }
            engine._initialized = True
            stream = engine.graph.stream(state, config, stream_mode="updates")
        else:
            stream = engine.graph.stream({"messages": [HumanMessage(content=task)]}, config, stream_mode="updates")
    else:
        stream = engine.graph.stream(None, config, stream_mode="updates")

    while True:
        try:
            for event in stream:
                if "__interrupt__" in event:
                    interrupt_data = event["__interrupt__"][0].value
                    tc_name = interrupt_data["tool"]
                    tc_args = interrupt_data["args"]
                    
                    if auto_yes or tc_name in session_allowed:
                        decision = "y"
                        if engine.trace_writer:
                            engine.trace_writer.log_step(
                                agent_name="main",
                                step=engine.graph.get_state(config).values.get("step_count", 0) - 1,
                                tool_name=tc_name,
                                permission_decision="allow (auto)"
                            )
                    else:
                        side_effect = engine.tools.side_effect(tc_name)
                        prompt = render_prompt(tc_name, tc_args, side_effect)
                        sys.stdout.write(prompt)
                        sys.stdout.flush()
                        decision = sys.stdin.readline().strip().lower()
                        if decision in ("a", "all", "always", "s", "session"):
                            session_allowed.add(tc_name)
                            decision = "y"
                        
                        if engine.trace_writer:
                            engine.trace_writer.log_step(
                                agent_name="main",
                                step=engine.graph.get_state(config).values.get("step_count", 0) - 1,
                                tool_name=tc_name,
                                permission_decision="allow" if decision == "y" else "deny"
                            )
                    
                    stream = engine.graph.stream(Command(resume=decision), config, stream_mode="updates")
                    break 
                
                elif "reason" in event:
                    msg = event["reason"]["messages"][0]
                    step = event["reason"].get("step_count", 0) - 1
                    
                    if engine.trace_writer and msg.content:
                        engine.trace_writer.log_step(agent_name="main", step=step, thought=str(msg.content))
                        
                    if msg.content:
                        print(f"\n[step {step}] THOUGHT: {msg.content}")
                    
                    if getattr(msg, "tool_calls", None):
                        for tc in msg.tool_calls:
                            print(f"[step {step}] PROPOSE: {tc['name']}({tc['args']})")
                            if engine.trace_writer:
                                engine.trace_writer.log_step(
                                    agent_name="main",
                                    step=step,
                                    tool_name=tc["name"],
                                    tool_input=tc["args"]
                                )
                    else:
                        print(f"[step {step}] FINAL: {msg.content}")
                        if engine.trace_writer:
                            engine.trace_writer.log_step(agent_name="main", step=step, final_answer=str(msg.content))
                        
                elif "act" in event:
                    msg = event["act"]["messages"][0]
                    state = engine.graph.get_state(config).values
                    step = state.get("step_count", 0) - 1
                    
                    if msg.status == "error":
                        print(f"[step {step}] DECISION: deny")
                    else:
                        print(f"[step {step}] DECISION: allow")
                    print(f"[step {step}] OBSERVE: {msg.content!r}")
                    
                    if engine.trace_writer:
                        engine.trace_writer.log_step(
                            agent_name="main",
                            step=step,
                            observation=str(msg.content)
                        )
                        
                elif "compact" in event:
                    print("\n[compacting history...]")
            else:
                break
        except Exception as e:
            print(f"[error] {e}")
            break
            
    state = engine.graph.get_state(config).values
    messages = state.get("messages", [])
    if messages and isinstance(messages[-1], AIMessage) and not getattr(messages[-1], "tool_calls", None):
        return str(messages[-1].content)
    return "(halted)"


def main() -> int:
    p = argparse.ArgumentParser(prog="miniclaw")
    p.add_argument("--provider", help="mock | anthropic | openai | openai_compat | ollama")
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
    p.add_argument("--graph", action="store_true", help="print the Mermaid graph of the architecture and exit")
    args = p.parse_args()

    if args.list_sessions:
        sessions = list_sessions()
        if not sessions:
            print("(no sessions yet)")
        else:
            for s in sessions:
                print(s)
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

    checkpointer = open_checkpointer()
    engine = Engine(llm=llm, checkpointer=checkpointer)
    
    # Instantiate TraceWriter and wire it up
    trace_writer = TraceWriter(session_id=engine.thread_id)
    engine.trace_writer = trace_writer
    from miniclaw.tools.registry import default_registry
    engine.tools = default_registry(llm=engine.llm, trace_writer=trace_writer)

    if args.graph:
        print(engine.get_mermaid(xray=True))
        return 0

    session_allowed: set[str] = set()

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
        
        # In case we resume inside an interrupt, we can just run without task
        if had_state:
            state = engine.graph.get_state({"configurable": {"thread_id": engine.thread_id}})
            if state.next:
                run_interaction(engine, None, args.yes, session_allowed)

    if args.task is not None:
        if not session_id:
            engine.reset_session()
            trace_writer = TraceWriter(session_id=engine.thread_id)
            engine.trace_writer = trace_writer
            engine.tools = default_registry(llm=engine.llm, trace_writer=trace_writer)
        
        final_answer = run_interaction(engine, args.task, args.yes, session_allowed)
        
        # trace steps by inspecting history
        state = engine.graph.get_state({"configurable": {"thread_id": engine.thread_id}})
        steps = state.values.get("step_count", 0)
        
        print("\n=== RESULT ===")
        print(final_answer)
        print(f"({steps} steps)")
        print(f"[session: {engine.thread_id}]")
        return 0

    return run_repl(engine, auto_yes=args.yes, session_allowed=session_allowed)


HELP_TEXT = (
    "/help            — this message\n"
    "/new             — start a new session (clears history)\n"
    "/session         — show current session id\n"
    "/resume          — pick a saved session to switch to\n"
    "/graph           — print the Mermaid architecture diagram\n"
    "/exit, /quit     — leave"
)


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


def pick_session(engine: Engine) -> str | None:
    sessions = list_sessions()
    if not sessions:
        print("(no sessions to resume)")
        return None
    print("Sessions:")
    for i, sid in enumerate(sessions, 1):
        preview = _session_preview(engine, sid)
        suffix = f"  — {preview}" if preview else ""
        print(f"  [{i}] {sid}{suffix}")
    while True:
        try:
            raw = input(f"Select [1-{len(sessions)}] (q to cancel): ").strip().lower()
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


def run_repl(engine: Engine, auto_yes: bool, session_allowed: set) -> int:
    print(f"[miniclaw chat] session={engine.thread_id}  (/help for commands)")
    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            return 0
        if user_input == "/help":
            print(HELP_TEXT)
            continue
        if user_input == "/new":
            tid = engine.reset_session()
            session_allowed.clear()
            print(f"[new session: {tid}]")
            continue
        if user_input == "/session":
            print(f"[session: {engine.thread_id}]")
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
                session_allowed.clear()
                print(f"[{'resumed' if had_state else 'switched to new id'}: {chosen}]")
                if had_state:
                    state = engine.graph.get_state({"configurable": {"thread_id": engine.thread_id}})
                    if state.next:
                        run_interaction(engine, None, auto_yes, session_allowed)
            continue
        if user_input.startswith("/"):
            print(f"[unknown command: {user_input} — try /help]")
            continue

        try:
            final_answer = run_interaction(engine, user_input, auto_yes, session_allowed)
        except Exception as e:
            print(f"[error] {e}", file=sys.stderr)
            continue

        print(f"\n=== ASSISTANT ===\n{final_answer}")


if __name__ == "__main__":
    raise SystemExit(main())

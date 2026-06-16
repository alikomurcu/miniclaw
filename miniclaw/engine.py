"""ReAct engine: Reason -> Act -> Observe, with conditional compaction.

State holds only the canonical LangChain message list (plus a step counter).
The per-step trace is derived from messages on demand — see
`miniclaw.memory.trace.derive_trace`.
"""

from dataclasses import dataclass, field
import datetime
import json
import pathlib
import sys
import uuid
from typing import Any, Annotated, TYPE_CHECKING, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.language_models.chat_models import BaseChatModel

from . import sessions as _sessions
from . import skills as _skills
from .llm import MockLLM
from .memory import long_term
from .memory.short_term import SUMMARY_TAG, compact_messages, needs_compaction, token_estimate
from .memory.trace import TraceStep, derive_trace
from .tools.registry import ToolError, ToolRegistry, default_registry

if TYPE_CHECKING:
    from miniclaw.trace import TraceWriter


DENIED_OBSERVATION = "[denied by user — the human did not approve this tool call]"


def _content_to_text(content: Any) -> str:
    """Flatten a message's `content` to plain text.

    Some providers (e.g. Gemini) return `content` as a list of blocks —
    dicts carrying `text` plus metadata like a thinking `signature`. Stringify
    those into just their text; drop non-text (thinking) blocks.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in (None, "text"):
                text = block.get("text")
                if text:
                    parts.append(str(text))
        return "".join(parts)
    return str(content)


@dataclass
class RunResult:
    final_answer: str
    trace: list[TraceStep] = field(default_factory=list)


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int


class Engine:
    def __init__(
        self,
        llm: BaseChatModel | None = None,
        tools: ToolRegistry | None = None,
        max_steps: int = 30,
        system_prompt: str | None = None,
        checkpointer: Any = None,
        compact_threshold_tokens: int = 8000,
        compact_keep_last: int = 6,
        trace_writer: "TraceWriter | None" = None,
    ) -> None:
        self.llm = llm or MockLLM()
        self.trace_writer = trace_writer
        self.tools = tools or default_registry(
            llm=self.llm, trace_writer=self.trace_writer
        )
        self.max_steps = max_steps
        self.system_prompt = system_prompt or (
            "You are Mini Open-Claw, a careful agent. Reason step-by-step, "
            "call tools when you need information, and stop as soon as you "
            "can answer the user. Some tool calls may be denied by the "
            "human; if that happens, adapt — do not retry the same call."
        )
        self.checkpointer = checkpointer or MemorySaver()
        self.compact_threshold_tokens = compact_threshold_tokens
        self.compact_keep_last = compact_keep_last
        self.system_prompt_compiled = self._build_system_content()
        self.graph = self._build_graph()
        self.thread_id = self._new_thread_id()
        self._initialized = False
        self._session_allowed: set[str] = set()

    @staticmethod
    def _new_thread_id() -> str:
        return f"session-{uuid.uuid4().hex[:8]}"

    def get_mermaid(self, xray: bool = True) -> str:
        """Return the Mermaid diagram source for the full graph architecture."""
        main_graph = self.graph.get_graph(xray=xray).draw_mermaid()
        try:
            from miniclaw.research import build_research_graph
            research_graph = build_research_graph(self.llm).get_graph(xray=xray).draw_mermaid()
            return (
                "### Main Agent Graph\n\n"
                f"{main_graph}\n\n"
                "### Deep Research Subagent Graph (Called via `deep_research` tool)\n\n"
                f"{research_graph}"
            )
        except Exception:
            return "### Main Agent Graph\n\n" + main_graph

    def reset_session(self) -> str:
        self.thread_id = self._new_thread_id()
        self._initialized = False
        self._session_allowed = set()
        return self.thread_id

    def resume_session(self, thread_id: str) -> bool:
        """Switch to an existing thread_id. Returns True if prior state exists."""
        self.thread_id = thread_id
        self._session_allowed = set()
        config = {"configurable": {"thread_id": thread_id}}
        state = self.graph.get_state(config)
        self._initialized = bool(state.values)
        return self._initialized

    def _build_system_content(self) -> str:
        content = self.system_prompt
        try:
            now = datetime.datetime.now()
            content += (
                "\n\n--- Current date and time ---\n"
                f"Today is {now.strftime('%A, %B %d, %Y')} "
                f"({now.strftime('%Y-%m-%d %H:%M')}). "
                "Use this as the reference point whenever the user asks about "
                "relative dates like 'today', 'this week', or 'tomorrow'."
            )
        except Exception:
            pass
        agents_md = long_term.load()
        if agents_md.strip():
            content += (
                "\n\n--- Long-term memory (AGENTS.md) ---\n"
                "This is persistent cross-session knowledge. Treat `## Facts` "
                "and `## Preferences` as authoritative for the user/project. "
                "When you learn something durable, append it via the "
                "`remember` tool; when something becomes wrong, use `forget`.\n\n"
                f"{agents_md}"
            )
        cards = _skills.discover()
        if cards:
            index = _skills.format_index(cards)
            content += (
                "\n\n--- Available skills (progressive disclosure) ---\n"
                "Each entry is `name: description`. The body is NOT loaded "
                "by default — call `load_skill(name)` when a task matches "
                "one of these descriptions and you need the full procedure.\n\n"
                f"{index}"
            )
        return content

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("reason", self.reason_node)
        workflow.add_node("act", self.act_node)
        workflow.add_node("compact", self.compact_node)

        workflow.set_conditional_entry_point(
            self._route_pre_reason,
            {"compact": "compact", "reason": "reason"},
        )
        workflow.add_conditional_edges("reason", self.route_after_reason)
        workflow.add_conditional_edges(
            "act",
            self._route_pre_reason,
            {"compact": "compact", "reason": "reason"},
        )
        workflow.add_edge("compact", "reason")

        return workflow.compile(checkpointer=self.checkpointer, interrupt_before=["act"])

    def _route_pre_reason(self, state: AgentState) -> str:
        if needs_compaction(state["messages"], self.compact_threshold_tokens):
            return "compact"
        return "reason"

    def compact_node(self, state: AgentState) -> dict:
        messages = state["messages"]
        before = token_estimate(messages)
        removals, summary = compact_messages(
            messages, self.llm, keep_last=self.compact_keep_last
        )
        if not removals or summary is None:
            return {}
        print(
            f"[compact] {len(removals)} messages dropped; "
            f"~{before} tokens -> summary added"
        )
        return {"messages": [*removals, summary]}

    def reason_node(self, state: AgentState) -> dict:
        i = state.get("step_count", 0)

        llm_with_tools = self.llm.bind_tools(self.tools.get_tools())
        resp = llm_with_tools.invoke(state["messages"])

        print(f"\n[step {i}] THOUGHT: {resp.content}")

        if not resp.tool_calls:
            print(f"[step {i}] FINAL: {resp.content}")
        else:
            for tc in resp.tool_calls:
                print(f"[step {i}] PROPOSE: {tc['name']}({tc['args']})")

        return {
            "messages": [resp],
            "step_count": i + 1,
        }

    def route_after_reason(self, state: AgentState) -> str:
        last_message = state["messages"][-1]

        # Enforce the step ceiling first — otherwise a model that keeps emitting
        # tool calls (e.g. re-querying the calendar) never reaches END and the
        # driver loop spins forever.
        if state.get("step_count", 0) >= self.max_steps:
            return END

        if getattr(last_message, "tool_calls", None):
            return "act"

        return END

    def act_node(self, state: AgentState) -> dict:
        ai_message = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        i = state.get("step_count", 0) - 1

        tool_messages = []
        answered_ids = {m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)}

        for tc in ai_message.tool_calls:
            if tc["id"] in answered_ids:
                continue

            print(f"[step {i}] ACT: {tc['name']}({tc['args']})")
            try:
                observation = self.tools.call(tc["name"], tc["args"])
            except ToolError as e:
                observation = f"ERROR: {e}"

            print(f"[step {i}] OBSERVE: {observation!r}")

            tool_messages.append(ToolMessage(
                content=observation,
                tool_call_id=tc["id"]
            ))

        return {"messages": tool_messages}

    def _render_prompt(self, tool_name: str, tool_input: dict, side_effect: bool) -> str:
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

    def chat(self, user_input: str, auto_yes: bool = False) -> RunResult:
        """One conversational turn. Reuses checkpointed state across calls
        until reset_session() is invoked."""
        config = {"configurable": {"thread_id": self.thread_id}}
        try:
            _sessions.touch_session(self.thread_id)
        except Exception:
            pass

        if not self._initialized:
            initial_state = {
                "messages": [
                    SystemMessage(content=self._build_system_content()),
                    HumanMessage(content=user_input),
                ],
                "step_count": 0,
            }
            self.graph.invoke(initial_state, config)
            self._initialized = True
        else:
            self.graph.invoke({"messages": [HumanMessage(content=user_input)]}, config)

        return self._drive_until_done(config, auto_yes)

    def run(self, user_task: str, auto_yes: bool = False) -> RunResult:
        """One-shot mode — fresh session per call."""
        self.reset_session()
        return self.chat(user_task, auto_yes)

    def get_trace(self) -> list[TraceStep]:
        """Project the current session's messages into a trace view."""
        config = {"configurable": {"thread_id": self.thread_id}}
        state = self.graph.get_state(config)
        if not state.values:
            return []
        return derive_trace(state.values.get("messages", []))

    def token_count(self) -> int:
        config = {"configurable": {"thread_id": self.thread_id}}
        state = self.graph.get_state(config)
        if not state.values:
            return 0
        return token_estimate(state.values.get("messages", []))

    def force_compact(self) -> dict:
        """Run compaction on demand, ignoring the token threshold. Returns
        a small report dict ({removed, summary_chars, tokens_before, tokens_after})."""
        config = {"configurable": {"thread_id": self.thread_id}}
        state = self.graph.get_state(config)
        if not state.values:
            return {"removed": 0, "reason": "no active session state"}
        messages = state.values.get("messages", [])
        before = token_estimate(messages)
        removals, summary = compact_messages(
            messages, self.llm, keep_last=self.compact_keep_last
        )
        if not removals or summary is None:
            return {"removed": 0, "tokens_before": before, "reason": "nothing to compact"}
        self.graph.update_state(
            config, {"messages": [*removals, summary]}, as_node="compact"
        )
        after_state = self.graph.get_state(config)
        after = token_estimate(after_state.values.get("messages", []))
        return {
            "removed": len(removals),
            "summary_chars": len(summary.content),
            "tokens_before": before,
            "tokens_after": after,
        }

    def session_details(self) -> dict:
        """Rich snapshot for the /session panel: identity, lifecycle, and
        memory state. Safe to call when there's no active state."""
        config = {"configurable": {"thread_id": self.thread_id}}
        state = self.graph.get_state(config)
        messages = state.values.get("messages", []) if state.values else []
        first_human = next(
            (m for m in messages if isinstance(m, HumanMessage)), None
        )
        last_human = next(
            (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
        )
        info = _sessions.get_session_info(self.thread_id)
        stats = self.memory_stats()
        stats.update({
            "created_at": info.created_at if info else None,
            "last_active": info.last_active if info else None,
            "first_task": str(first_human.content) if first_human else None,
            "last_user_msg": str(last_human.content) if last_human else None,
            "steps": len(derive_trace(messages)),
            "max_steps": self.max_steps,
        })
        return stats

    def memory_stats(self) -> dict:
        """Snapshot of memory-subsystem state for the current session."""
        config = {"configurable": {"thread_id": self.thread_id}}
        state = self.graph.get_state(config)
        messages = state.values.get("messages", []) if state.values else []
        summaries = sum(
            1
            for m in messages
            if isinstance(m, SystemMessage) and SUMMARY_TAG in str(m.content)
        )
        agents_md = long_term.load()
        return {
            "thread_id": self.thread_id,
            "messages": len(messages),
            "tokens_est": token_estimate(messages),
            "compact_threshold": self.compact_threshold_tokens,
            "compactions": summaries,
            "agents_md_bytes": len(agents_md),
            "skills": len(_skills.discover()),
        }

    def _drive_until_done(self, config: dict, auto_yes: bool) -> RunResult:
        while True:
            state = self.graph.get_state(config)
            if not state.next:
                break
            if state.next[0] != "act":
                self.graph.invoke(None, config)
                continue

            ai_message = next((m for m in reversed(state.values["messages"]) if isinstance(m, AIMessage)), None)
            if not ai_message:
                self.graph.invoke(None, config)
                continue

            i = state.values.get("step_count", 0) - 1
            denied_messages = []

            for tc in ai_message.tool_calls:
                if auto_yes or tc["name"] in self._session_allowed:
                    decision = "y"
                else:
                    side_effect = self.tools.side_effect(tc["name"])
                    prompt = self._render_prompt(tc["name"], tc["args"], side_effect)
                    sys.stdout.write(prompt)
                    sys.stdout.flush()
                    decision = sys.stdin.readline().strip().lower()
                    if decision in ("a", "all", "always", "s", "session"):
                        self._session_allowed.add(tc["name"])
                        decision = "y"

                if decision not in ("y", "yes", ""):
                    print(f"[step {i}] DECISION: deny")
                    print(f"[step {i}] OBSERVE: {DENIED_OBSERVATION!r}")
                    denied_messages.append(ToolMessage(
                        content=DENIED_OBSERVATION,
                        tool_call_id=tc["id"],
                        status="error",
                    ))
                else:
                    print(f"[step {i}] DECISION: allow")

            if denied_messages:
                self.graph.update_state(config, {"messages": denied_messages}, as_node="act")

            self.graph.invoke(None, config)

        final_state = self.graph.get_state(config)
        messages = final_state.values["messages"]
        last_message = messages[-1] if messages else None
        trace = derive_trace(messages)

        if isinstance(last_message, AIMessage) and not getattr(last_message, "tool_calls", None):
            return RunResult(final_answer=_content_to_text(last_message.content), trace=trace)

        return RunResult(final_answer="(halted: max_steps reached)", trace=trace)

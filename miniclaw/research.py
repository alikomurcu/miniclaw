"""Research subagent: a self-contained LangGraph subgraph for multi-hop web research.

The main agent delegates complex research tasks here via the `deep_research` tool.
This subagent has access to `internet_search` (DDGS) and `inspect_webpage` (Tavily extract)
and loops autonomously until it can produce a research summary.
"""

from __future__ import annotations

import os
from typing import Any, Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import (
    BaseMessage, AIMessage, HumanMessage, SystemMessage, ToolMessage,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool, tool

# ---------------------------------------------------------------------------
# Research-only tools
# ---------------------------------------------------------------------------

# Re-use the shared internet_search from the main registry
from .tools.registry import internet_search, ToolError


@tool
def inspect_webpage(url: str, query: str | None = None) -> str:
    """Fetch and extract the main content of a webpage URL.
    Optionally provide a query to retrieve only the most relevant content chunks."""
    api_key = os.environ.get("TAVILY_API_KEY", "")
    if not api_key:
        return (
            "ERROR: TAVILY_API_KEY not set. Cannot inspect webpage. "
            "Fall back to internet_search for snippets instead."
        )
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)
        kwargs: dict[str, Any] = {"urls": [url]}
        if query:
            kwargs["query"] = query
        response = client.extract(**kwargs)
        results = response.get("results", [])
        if not results:
            return f"No content extracted from {url}"

        parts: list[str] = []
        for r in results:
            parts.append(f"URL: {r.get('url', url)}")
            content = r.get("raw_content", "") or r.get("content", "")
            # Truncate very long pages to avoid blowing up context
            if len(content) > 8000:
                content = content[:8000] + "\n\n[...truncated]"
            parts.append(content)
        return "\n\n".join(parts)
    except Exception as e:
        return f"ERROR extracting {url}: {e}"


# The tools available to the research subagent
RESEARCH_TOOLS: list[BaseTool] = [internet_search, inspect_webpage]


# ---------------------------------------------------------------------------
# Research subagent graph
# ---------------------------------------------------------------------------

RESEARCH_SYSTEM_PROMPT = (
    "You are a research assistant. Your job is to answer the user's research "
    "question thoroughly by searching the web and inspecting relevant pages. "
    "Use internet_search to find sources, then use inspect_webpage to read "
    "promising URLs in detail. Perform multi-hop searches if needed — follow "
    "leads from one search to the next. When you have enough information, "
    "provide a comprehensive research summary as your final message. "
    "Do NOT call any tools in your final response."
)

MAX_RESEARCH_STEPS = 10


class ResearchState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int


def _research_reason(llm: BaseChatModel):
    """Return a reason node closure bound to the given LLM."""

    def reason_node(state: ResearchState) -> dict:
        i = state.get("step_count", 0)
        llm_with_tools = llm.bind_tools(RESEARCH_TOOLS)
        resp = llm_with_tools.invoke(state["messages"])
        return {"messages": [resp], "step_count": i + 1}

    return reason_node


def _research_route(state: ResearchState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        if state.get("step_count", 0) >= MAX_RESEARCH_STEPS:
            return END
        return "research_act"
    return END


def _research_act(state: ResearchState) -> dict:
    """Execute all tool calls from the last AI message (no HITL gate — read-only tools)."""
    ai_msg = next(
        (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None
    )
    if not ai_msg or not ai_msg.tool_calls:
        return {}

    tool_map = {t.name: t for t in RESEARCH_TOOLS}
    tool_messages: list[ToolMessage] = []

    for tc in ai_msg.tool_calls:
        t = tool_map.get(tc["name"])
        if t is None:
            tool_messages.append(
                ToolMessage(content=f"Unknown tool: {tc['name']}", tool_call_id=tc["id"])
            )
            continue
        try:
            result = str(t.invoke(tc["args"]))
        except Exception as e:
            result = f"ERROR: {e}"
        tool_messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))

    return {"messages": tool_messages}


def build_research_graph(llm: BaseChatModel):
    """Build and compile the research subagent graph (stateless — no checkpointer)."""
    workflow = StateGraph(ResearchState)

    workflow.add_node("research_reason", _research_reason(llm))
    workflow.add_node("research_act", _research_act)

    workflow.add_edge(START, "research_reason")
    workflow.add_conditional_edges("research_reason", _research_route)
    workflow.add_edge("research_act", "research_reason")

    return workflow.compile()  # stateless: no checkpointer


from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from miniclaw.trace import TraceWriter

def run_research(graph, query: str, trace_writer: 'TraceWriter | None' = None) -> str:
    """Invoke the research subgraph and return the final answer string."""
    initial_state: ResearchState = {
        "messages": [
            SystemMessage(content=RESEARCH_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ],
        "step_count": 0,
    }
    
    if not trace_writer:
        result = graph.invoke(initial_state)
        messages = result.get("messages", [])
        for m in reversed(messages):
            if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
                return str(m.content)
        return "(research subagent did not produce a final answer)"

    # With trace_writer, use stream to intercept intermediate steps
    stream = graph.stream(initial_state, stream_mode="updates")
    final_answer = "(research subagent did not produce a final answer)"
    current_step = 0
    
    for event in stream:
        if "research_reason" in event:
            msg = event["research_reason"]["messages"][0]
            current_step = event["research_reason"].get("step_count", 0) - 1
            if msg.content:
                trace_writer.log_step(
                    agent_name="research",
                    step=current_step,
                    thought=str(msg.content)
                )
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    trace_writer.log_step(
                        agent_name="research",
                        step=current_step,
                        tool_name=tc["name"],
                        tool_input=tc["args"],
                        permission_decision="allow"  # subagent tools are read-only
                    )
            else:
                final_answer = str(msg.content)
                trace_writer.log_step(
                    agent_name="research",
                    step=current_step,
                    final_answer=final_answer
                )
                
        elif "research_act" in event:
            msgs = event["research_act"]["messages"]
            for m in msgs:
                trace_writer.log_step(
                    agent_name="research",
                    step=current_step,
                    observation=str(m.content)
                )
                
    return final_answer

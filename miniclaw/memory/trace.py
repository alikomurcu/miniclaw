"""Derive a per-step trace view from the canonical message history.

Trace used to be stored inside AgentState alongside `messages`, duplicating
every thought, tool call, and observation. Now it's a pure projection over
`state["messages"]` — single source of truth, smaller checkpoints, no
accumulation bug across resumes.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage


DENIED_OBSERVATION_PREFIX = "[denied by user"


class TraceStep(TypedDict):
    i: int
    thought: str
    tool: str | None
    tool_input: dict[str, Any] | None
    observation: str | None
    final_answer: str | None
    permission: str | None


def derive_trace(messages: list[BaseMessage]) -> list[TraceStep]:
    trace: list[TraceStep] = []
    step = 0
    tool_results: dict[str, ToolMessage] = {
        m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)
    }

    for m in messages:
        if not isinstance(m, AIMessage):
            continue
        thought = str(m.content or "")
        tool_calls = getattr(m, "tool_calls", None) or []

        if tool_calls:
            for tc in tool_calls:
                obs_msg = tool_results.get(tc["id"])
                observation = str(obs_msg.content) if obs_msg else None
                permission = (
                    "deny"
                    if observation and observation.startswith(DENIED_OBSERVATION_PREFIX)
                    else "allow"
                )
                trace.append(
                    TraceStep(
                        i=step,
                        thought=thought,
                        tool=tc["name"],
                        tool_input=tc["args"],
                        observation=observation,
                        final_answer=None,
                        permission=permission,
                    )
                )
        else:
            trace.append(
                TraceStep(
                    i=step,
                    thought=thought,
                    tool=None,
                    tool_input=None,
                    observation=None,
                    final_answer=thought,
                    permission=None,
                )
            )
        step += 1

    return trace

"""Short-term memory: token estimation and message-history compaction.

Compaction strategy:
    - Keep all leading SystemMessages verbatim (system prompt, prior summaries).
    - Keep the first HumanMessage verbatim (original task).
    - Keep the last `keep_last` messages verbatim (recent context).
    - Replace everything in between with one LLM-written SystemMessage summary.

Old messages are dropped via LangGraph's `RemoveMessage` reducer op, so the
window actually shrinks rather than growing further.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)


CHARS_PER_TOKEN = 4
SUMMARY_TAG = "[compacted-summary]"


def token_estimate(messages: list[BaseMessage]) -> int:
    """Cheap char/4 heuristic — accurate enough for budgeting."""
    total = 0
    for m in messages:
        total += len(str(m.content or ""))
        for tc in getattr(m, "tool_calls", []) or []:
            total += len(str(tc.get("name", ""))) + len(str(tc.get("args", "")))
    return total // CHARS_PER_TOKEN


def needs_compaction(
    messages: list[BaseMessage],
    threshold_tokens: int,
    min_messages: int = 8,
) -> bool:
    if len(messages) < min_messages:
        return False
    return token_estimate(messages) > threshold_tokens


def _system_prefix_end(messages: list[BaseMessage]) -> int:
    i = 0
    while i < len(messages) and isinstance(messages[i], SystemMessage):
        i += 1
    return i


def _expand_tail_to_safe_boundary(
    messages: list[BaseMessage], tail_start: int
) -> int:
    """Don't split an AIMessage(tool_calls) from its ToolMessage replies."""
    n = len(messages)
    if tail_start <= 0 or tail_start >= n:
        return max(tail_start, 0)
    while tail_start < n and isinstance(messages[tail_start], ToolMessage):
        tail_start += 1
    return tail_start


def compact_messages(
    messages: list[BaseMessage],
    llm: BaseChatModel,
    keep_last: int = 6,
) -> tuple[list[Any], SystemMessage | None]:
    """Return (removal_ops, summary_message). Empty list if nothing to compact."""
    n = len(messages)
    if n == 0:
        return [], None

    prefix_end = _system_prefix_end(messages)
    first_human_idx = next(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        None,
    )

    tail_start = _expand_tail_to_safe_boundary(messages, max(n - keep_last, 0))

    keep_idxs: set[int] = set(range(0, prefix_end)) | set(range(tail_start, n))
    if first_human_idx is not None:
        keep_idxs.add(first_human_idx)

    middle = [(i, m) for i, m in enumerate(messages) if i not in keep_idxs]
    if len(middle) < 2:
        return [], None

    excerpt_lines = []
    for _, m in middle:
        kind = m.type
        body = str(m.content or "").strip()
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            calls = ", ".join(f"{tc['name']}({tc['args']})" for tc in m.tool_calls)
            body = f"{body}\n  tool_calls: {calls}" if body else f"tool_calls: {calls}"
        excerpt_lines.append(f"[{kind}] {body}")
    excerpt = "\n\n".join(excerpt_lines)

    prompt = [
        SystemMessage(
            content=(
                "You compact an agent conversation. Summarize the excerpt "
                "below in under 200 words. Preserve: facts learned, files "
                "read and their key contents, decisions taken, tool errors, "
                "and any open threads. Drop pleasantries and chain-of-"
                "thought. Output plain text only — no headings, no JSON."
            )
        ),
        HumanMessage(content=excerpt),
    ]
    resp = llm.invoke(prompt)
    summary_text = str(getattr(resp, "content", resp)).strip()
    if not summary_text:
        return [], None

    removal_ops: list[Any] = []
    for _, m in middle:
        mid = getattr(m, "id", None)
        if mid is not None:
            removal_ops.append(RemoveMessage(id=mid))

    if not removal_ops:
        return [], None

    summary_msg = SystemMessage(
        content=f"{SUMMARY_TAG} Earlier in this session:\n{summary_text}"
    )
    return removal_ops, summary_msg

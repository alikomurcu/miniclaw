"""LLM client. Ships with a scripted mock so the ReAct loop is runnable
before any API keys or MCP servers exist."""

from dataclasses import dataclass
from typing import Any


@dataclass
class LLMResponse:
    thought: str
    # Either (tool_name, tool_input) for an Act step, or final_answer for halt.
    tool: str | None = None
    tool_input: dict[str, Any] | None = None
    final_answer: str | None = None

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None


class MockLLM:
    """Returns a hard-coded script of ReAct steps.

    Replace with an Anthropic client that parses structured output in Task 2.
    The script below simulates: 'read notes.txt, then summarize it'.
    """

    def __init__(self) -> None:
        self._script: list[LLMResponse] = [
            LLMResponse(
                thought="User wants the contents of notes.txt summarized. First I need to read the file.",
                tool="read_file",
                tool_input={"path": "notes.txt"},
            ),
            LLMResponse(
                thought="I have the file contents in my context. I can now produce a summary.",
                final_answer="notes.txt contains a TODO list with 3 items: buy milk, write thesis, call mom.",
            ),
        ]
        self._step = 0

    def complete(self, messages: list[dict[str, Any]]) -> LLMResponse:
        # A real client would send `messages` + tool schemas; the mock ignores them.
        if self._step >= len(self._script):
            return LLMResponse(
                thought="Script exhausted.",
                final_answer="(mock: no more scripted steps)",
            )
        resp = self._script[self._step]
        self._step += 1
        return resp

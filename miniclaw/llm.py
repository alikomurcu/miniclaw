"""Provider-agnostic LLM boundary.

Everything in this module is neutral — no vendor SDK is imported here.
Concrete adapters live in `miniclaw.llm_providers.*` and are loaded
lazily by `get_llm(...)` so users only need the SDKs they actually use.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    """A tool invocation requested by the model."""
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    """Neutral chat message. Adapters translate this to their vendor format."""
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None  # only for role="tool"


@dataclass
class ToolSpec:
    """Neutral tool schema. `input_schema` is a JSON Schema dict."""
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class LLMResponse:
    """One step of model output: either a tool call or a final answer."""
    thought: str
    tool_call_id: str | None = None
    tool: str | None = None
    tool_input: dict[str, Any] | None = None
    final_answer: str | None = None

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None


class LLM(Protocol):
    """The only interface the Engine knows about."""

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> LLMResponse: ...


# ---------------------------------------------------------------------------
# MockLLM — scripted, no network, no SDK. Default provider.
# ---------------------------------------------------------------------------


class MockLLM:
    """Scripted LLM for development and the default demo run."""

    def __init__(self, script: list[LLMResponse] | None = None) -> None:
        self._script: list[LLMResponse] = script or [
            LLMResponse(
                thought=(
                    "User wants notes.txt summarized. First I need to read "
                    "the file."
                ),
                tool_call_id=f"mock_{uuid.uuid4().hex[:8]}",
                tool="read_file",
                tool_input={"path": "notes.txt"},
            ),
            LLMResponse(
                thought="I have the contents. I can produce a summary now.",
                final_answer=(
                    "notes.txt contains a TODO list with 3 items: "
                    "buy milk, write thesis, call mom."
                ),
            ),
        ]
        self._step = 0

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> LLMResponse:
        if self._step >= len(self._script):
            return LLMResponse(
                thought="Script exhausted.",
                final_answer="(mock: no more scripted steps)",
            )
        resp = self._script[self._step]
        self._step += 1
        return resp


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


@dataclass
class LLMConfig:
    provider: str = "mock"
    model: str | None = None
    base_url: str | None = None      # for openai_compat / ollama
    api_key_env: str | None = None   # env var name, never the key itself
    temperature: float = 0.0
    max_tokens: int = 1024
    # If set and the provider supports it, use text/JSON fallback instead
    # of native tool-use (for models that don't have tool-calling).
    json_fallback: bool = False


def get_llm(config: LLMConfig) -> LLM:
    """Return an LLM instance for the requested provider.

    Adapters are imported lazily so missing SDKs only error for the
    providers the user actually selects.
    """
    p = config.provider.lower()

    if p == "mock":
        return MockLLM()

    if p == "anthropic":
        from .llm_providers.anthropic_llm import AnthropicLLM
        return AnthropicLLM(config)

    if p in ("openai", "openai_compat", "ollama", "openrouter"):
        from .llm_providers.openai_compat import OpenAICompatLLM
        return OpenAICompatLLM(config)

    raise ValueError(
        f"unknown provider: {config.provider!r}. "
        "Known: mock, anthropic, openai, openai_compat, ollama, openrouter."
    )

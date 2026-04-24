"""Anthropic Messages API adapter.

Translates neutral Message/ToolSpec <-> Anthropic native tool_use blocks.
"""

from __future__ import annotations

import os

from ..llm import LLMConfig, LLMResponse, Message, ToolSpec


class AnthropicLLM:
    supports_native_tools = True

    def __init__(self, config: LLMConfig) -> None:
        try:
            from anthropic import Anthropic  # lazy import
        except ImportError as e:
            raise ImportError(
                "anthropic SDK not installed. Install with: "
                "pip install 'miniclaw[anthropic]' or `pip install anthropic`"
            ) from e

        key_env = config.api_key_env or "ANTHROPIC_API_KEY"
        api_key = os.environ.get(key_env)
        if not api_key:
            raise RuntimeError(
                f"provider=anthropic requires env var {key_env} to be set."
            )

        self.client = Anthropic(api_key=api_key)
        self.model = config.model or "claude-opus-4-7"
        self.temperature = config.temperature
        self.max_tokens = config.max_tokens

    # ------------------------------------------------------------------
    # neutral -> anthropic
    # ------------------------------------------------------------------

    @staticmethod
    def _to_anthropic_messages(
        messages: list[Message],
    ) -> tuple[str | None, list[dict]]:
        system: str | None = None
        out: list[dict] = []

        for m in messages:
            if m.role == "system":
                system = (system + "\n\n" + m.content) if system else m.content
                continue

            if m.role == "user":
                out.append({"role": "user", "content": m.content})
                continue

            if m.role == "assistant":
                blocks: list[dict] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    })
                out.append({"role": "assistant", "content": blocks})
                continue

            if m.role == "tool":
                # Anthropic expects tool_result blocks wrapped in a user turn.
                out.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id or "",
                        "content": m.content,
                    }],
                })
                continue

        return system, out

    @staticmethod
    def _to_anthropic_tools(tools: list[ToolSpec]) -> list[dict]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in tools
        ]

    # ------------------------------------------------------------------
    # call
    # ------------------------------------------------------------------

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> LLMResponse:
        system, anth_messages = self._to_anthropic_messages(messages)
        anth_tools = self._to_anthropic_tools(tools)

        kwargs: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": anth_messages,
        }
        if system:
            kwargs["system"] = system
        if anth_tools:
            kwargs["tools"] = anth_tools

        resp = self.client.messages.create(**kwargs)

        thought_parts: list[str] = []
        tool_use = None
        for block in resp.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                thought_parts.append(block.text)
            elif btype == "tool_use":
                tool_use = block

        thought = "\n".join(thought_parts).strip()

        if tool_use is not None:
            return LLMResponse(
                thought=thought or "(no thought)",
                tool_call_id=tool_use.id,
                tool=tool_use.name,
                tool_input=dict(tool_use.input or {}),
            )

        return LLMResponse(
            thought=thought or "(no thought)",
            final_answer=thought or "",
        )

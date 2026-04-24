"""OpenAI-compatible adapter.

Covers OpenAI proper, Ollama (via its /v1 endpoint), vLLM, LM Studio,
llama.cpp server, Together, Groq, OpenRouter — anything speaking the
OpenAI Chat Completions API.
"""

from __future__ import annotations

import json
import os

from ..llm import LLMConfig, LLMResponse, Message, ToolSpec


# Base URLs for common local servers. Only used when the user picks
# `provider=ollama` without supplying a base_url.
_DEFAULT_BASE_URLS = {
    "ollama": "http://localhost:11434/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}

# Preferred env var per provider when the user hasn't overridden api_key_env.
_DEFAULT_KEY_ENVS = {
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


class OpenAICompatLLM:
    supports_native_tools = True

    def __init__(self, config: LLMConfig) -> None:
        try:
            from openai import OpenAI  # lazy import
        except ImportError as e:
            raise ImportError(
                "openai SDK not installed. Install with: "
                "pip install 'miniclaw[openai]' or `pip install openai`"
            ) from e

        provider = config.provider.lower()
        base_url = config.base_url or _DEFAULT_BASE_URLS.get(provider)

        # Local servers don't need real keys but the SDK requires a value.
        key_env = config.api_key_env or _DEFAULT_KEY_ENVS.get(provider, "")
        api_key = os.environ.get(key_env) if key_env else None
        if provider in ("openai", "openrouter") and not api_key:
            raise RuntimeError(
                f"provider={provider} requires env var {key_env} to be set."
            )
        if not api_key:
            api_key = "not-needed"  # local server placeholder

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = config.model or ("gpt-4o-mini" if provider == "openai" else "")
        if not self.model:
            raise RuntimeError(
                f"provider={provider} requires a --model (no default)."
            )
        self.temperature = config.temperature
        self.max_tokens = config.max_tokens
        self.json_fallback = config.json_fallback

    # ------------------------------------------------------------------
    # neutral -> openai
    # ------------------------------------------------------------------

    @staticmethod
    def _to_openai_messages(messages: list[Message]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m.role == "tool":
                out.append({
                    "role": "tool",
                    "tool_call_id": m.tool_call_id or "",
                    "content": m.content,
                })
                continue

            if m.role == "assistant" and m.tool_calls:
                out.append({
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in m.tool_calls
                    ],
                })
                continue

            out.append({"role": m.role, "content": m.content})
        return out

    @staticmethod
    def _to_openai_tools(tools: list[ToolSpec]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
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
        if self.json_fallback:
            # Hook for models without native tool-calling (small local LLMs).
            # Implemented as a follow-up; left as a clear stub for now.
            raise NotImplementedError(
                "json_fallback not yet implemented. Use a tool-capable model "
                "or a provider that supports native tool-calling."
            )

        oa_messages = self._to_openai_messages(messages)
        oa_tools = self._to_openai_tools(tools)

        kwargs: dict = {
            "model": self.model,
            "messages": oa_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if oa_tools:
            kwargs["tools"] = oa_tools

        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message
        thought = (choice.content or "").strip()

        tool_calls = choice.tool_calls or []
        if tool_calls:
            tc = tool_calls[0]
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            return LLMResponse(
                thought=thought or "(no thought)",
                tool_call_id=tc.id,
                tool=tc.function.name,
                tool_input=args,
            )

        return LLMResponse(
            thought=thought or "(no thought)",
            final_answer=thought,
        )

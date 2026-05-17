"""LangChain LLM Boundary.

Provides a factory to instantiate LangChain BaseChatModels.
"""

import os
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolCall


@dataclass
class LLMConfig:
    provider: str = "mock"
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024
    json_fallback: bool = False


class MockLLM(BaseChatModel):
    """A minimal mock chat model that scripts specific responses for the demo."""

    @property
    def _llm_type(self) -> str:
        return "mock"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager=None, **kwargs: Any):
        from langchain_core.outputs import ChatResult, ChatGeneration
        
        has_tool_message = any(m.type == "tool" for m in messages)
        
        if not has_tool_message:
            ai_message = AIMessage(
                content="User wants notes.txt summarized. First I need to read the file.",
                tool_calls=[ToolCall(
                    name="read_file",
                    args={"path": "notes.txt"},
                    id="call_mock123"
                )]
            )
        else:
            ai_message = AIMessage(
                content="notes.txt contains a TODO list with 3 items: buy milk, write thesis, call mom."
            )
            
        return ChatResult(generations=[ChatGeneration(message=ai_message)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self


def get_llm(config: LLMConfig) -> BaseChatModel:
    p = config.provider.lower()
    api_key = os.environ.get(config.api_key_env) if config.api_key_env else None

    if p == "mock":
        return MockLLM()

    if p == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            raise ImportError("Please install langchain-anthropic to use the anthropic provider.")
        return ChatAnthropic(
            model_name=config.model or "claude-3-haiku-20240307",
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            api_key=api_key,
        )

    if p == "google":
        try:
            from langchain_google_vertexai import ChatVertexAI
        except ImportError:
            raise ImportError("Please install langchain-google-vertexai to use the google provider.")
        return ChatVertexAI(
            model_name=config.model or "gemini-3.1-pro",
            temperature=config.temperature,
            max_output_tokens=config.max_tokens,
        )

    if p == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            raise ImportError(
                "Please install langchain-google-genai to use the gemini provider "
                "(uses a plain Gemini API key from aistudio.google.com)."
            )
        if not api_key:
            raise RuntimeError(
                f"gemini provider needs an API key; set api_key_env in "
                f"miniclaw.toml (e.g. GOOGLE_API_KEY) and export it"
            )
        return ChatGoogleGenerativeAI(
            model=config.model or "gemini-2.5-flash",
            temperature=config.temperature,
            max_output_tokens=config.max_tokens,
            google_api_key=api_key,
        )

    if p == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise ImportError("Please install langchain-ollama to use the ollama provider.")
        return ChatOllama(
            model=config.model or "llama3",
            base_url=config.base_url,
            temperature=config.temperature,
        )

    if p in ("openai", "openai_compat", "openrouter"):
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise ImportError("Please install langchain-openai to use the openai provider.")
        return ChatOpenAI(
            model=config.model or "gpt-4o-mini",
            base_url=config.base_url,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            api_key=api_key or "not-needed",
        )

    raise ValueError(f"unknown provider: {config.provider!r}")

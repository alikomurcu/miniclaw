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
    
    bound_tools: Any = None

    @property
    def _llm_type(self) -> str:
        return "mock"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, run_manager=None, **kwargs: Any):
        from langchain_core.outputs import ChatResult, ChatGeneration
        
        has_tool_message = any(m.type == "tool" for m in messages)
        
        # Detect if we're inside the research subagent by checking the system prompt
        is_research = any(
            m.type == "system" and "research assistant" in str(m.content).lower()
            for m in messages
        )
        
        if is_research:
            ai_message = self._generate_research(messages, has_tool_message)
        else:
            ai_message = self._generate_main(messages, has_tool_message)
            
        return ChatResult(generations=[ChatGeneration(message=ai_message)])

    def _generate_main(self, messages: list[BaseMessage], has_tool_message: bool) -> AIMessage:
        """Mock responses for the main agent."""
        # Check if the user query looks like a research request
        user_text = ""
        for m in messages:
            if m.type == "human":
                user_text = str(m.content).lower()
        
        is_research_query = any(
            kw in user_text for kw in ("research", "search", "find out", "look up", "what is")
        )

        if not has_tool_message and is_research_query:
            # Delegate to deep_research
            return AIMessage(
                content="This requires web research. Let me delegate to the research sub-agent.",
                tool_calls=[ToolCall(
                    name="deep_research",
                    args={"query": user_text},
                    id="call_mock_research"
                )]
            )
        elif not has_tool_message:
            return AIMessage(
                content="User wants notes.txt summarized. First I need to read the file.",
                tool_calls=[ToolCall(
                    name="read_file",
                    args={"path": "notes.txt"},
                    id="call_mock123"
                )]
            )
        else:
            # After receiving tool results, produce final answer
            last_tool = next(
                (m for m in reversed(messages) if m.type == "tool"), None
            )
            tool_content = str(last_tool.content) if last_tool else ""
            if len(tool_content) > 200:
                tool_content = tool_content[:200] + "..."
            return AIMessage(
                content=f"Based on the information gathered: {tool_content}"
            )

    def _generate_research(self, messages: list[BaseMessage], has_tool_message: bool) -> AIMessage:
        """Mock responses for the research subagent."""
        if not has_tool_message:
            # First step: search the web
            user_msg = next((m for m in messages if m.type == "human"), None)
            query = str(user_msg.content) if user_msg else "mock query"
            return AIMessage(
                content=f"I need to search the web for: {query}",
                tool_calls=[ToolCall(
                    name="internet_search",
                    args={"query": query},
                    id="call_research_search1"
                )]
            )
        else:
            # After getting search results, produce summary
            tool_msgs = [m for m in messages if m.type == "tool"]
            snippets = "\n".join(str(m.content)[:100] for m in tool_msgs)
            return AIMessage(
                content=(
                    f"Research Summary:\n\n"
                    f"Based on web search results, here are the key findings:\n"
                    f"{snippets}\n\n"
                    f"This concludes the research."
                )
            )

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self.bound_tools = tools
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

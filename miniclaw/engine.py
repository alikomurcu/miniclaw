"""ReAct engine: Reason -> Act -> Observe.

Refactored to use LangChain and LangGraph across the board,
including native Human-in-the-Loop execution.
"""

import pathlib
import uuid
from typing import Any, Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage, ToolMessage, RemoveMessage
from langchain_core.language_models.chat_models import BaseChatModel

from .llm import MockLLM
from .tools.registry import ToolError, ToolRegistry, default_registry

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from miniclaw.trace import TraceWriter

DENIED_OBSERVATION = "[denied by user — the human did not approve this tool call]"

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
        trace_writer: 'TraceWriter | None' = None,
    ) -> None:
        self.llm = llm or MockLLM()
        self.trace_writer = trace_writer
        self.tools = tools or default_registry(llm=self.llm, trace_writer=self.trace_writer)
        self.max_steps = max_steps
        self.system_prompt = system_prompt or (
            "You are Mini Open-Claw, a careful agent. Reason step-by-step, "
            "call tools when you need information, and stop as soon as you "
            "can answer the user. Some tool calls may be denied by the "
            "human; if that happens, adapt — do not retry the same call."
        )
        if checkpointer is None:
            from miniclaw.sessions import open_checkpointer
            self.checkpointer = open_checkpointer()
        else:
            self.checkpointer = checkpointer
            
        self.system_prompt_compiled = self._build_system_content()
        self.graph = self._build_graph()
        self.thread_id = self._new_thread_id()
        self._initialized = False

    @staticmethod
    def _new_thread_id() -> str:
        return f"session-{uuid.uuid4().hex[:8]}"

    def get_mermaid(self, xray: bool = True) -> str:
        """Return the Mermaid diagram source for the full graph architecture."""
        main_graph = self.graph.get_graph(xray=xray).draw_mermaid()
        
        # Since the research subagent is wrapped as a tool rather than a native node,
        # xray=True doesn't automatically discover it. We'll render it separately.
        from miniclaw.research import build_research_graph
        research_graph = build_research_graph(self.llm).get_graph(xray=xray).draw_mermaid()
        
        return (
            "### Main Agent Graph\n\n"
            f"{main_graph}\n\n"
            "### Deep Research Subagent Graph (Called via `deep_research` tool)\n\n"
            f"{research_graph}"
        )

    def reset_session(self) -> str:
        self.thread_id = self._new_thread_id()
        self._initialized = False
        return self.thread_id

    def resume_session(self, thread_id: str) -> bool:
        """Switch to an existing thread_id. Returns True if prior state exists."""
        self.thread_id = thread_id
        config = {"configurable": {"thread_id": thread_id}}
        state = self.graph.get_state(config)
        self._initialized = bool(state.values)
        return self._initialized

    def _build_system_content(self) -> str:
        content = self.system_prompt
        skills_dir = pathlib.Path(".claude/skills")
        if skills_dir.exists():
            for skill_file in sorted(skills_dir.glob("*.md")):
                body = skill_file.read_text(encoding="utf-8")
                content += f"\n\n--- Skill/Playbook: {skill_file.name} ---\n{body}"
        return content

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        
        workflow.add_node("reason", self.reason_node)
        workflow.add_node("act", self.act_node)
        workflow.add_node("compact", self.compact_node)
        
        workflow.add_edge(START, "reason")
        workflow.add_conditional_edges(
            "reason", self.route_after_reason, {"act": "act", END: END}
        )
        workflow.add_conditional_edges(
            "act", self.route_after_act, {"act": "act", "compact": "compact", "reason": "reason"}
        )
        workflow.add_edge("compact", "reason")
        
        return workflow.compile(checkpointer=self.checkpointer)

    def reason_node(self, state: AgentState) -> dict:
        i = state.get("step_count", 0)
        
        llm_with_tools = self.llm.bind_tools(self.tools.get_tools())
        resp = llm_with_tools.invoke(state["messages"])
        
        return {
            "messages": [resp],
            "step_count": i + 1,
        }

    def route_after_reason(self, state: AgentState) -> str:
        last_message = state["messages"][-1]
        
        if getattr(last_message, "tool_calls", None):
            return "act"
            
        if state.get("step_count", 0) >= self.max_steps:
            return END
            
        return END

    def route_after_act(self, state: AgentState) -> str:
        ai_message = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        if ai_message and getattr(ai_message, "tool_calls", None):
            answered_ids = {m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)}
            if len(answered_ids) < len(ai_message.tool_calls):
                return "act"
                
        total_chars = sum(len(str(m.content)) for m in state["messages"] if m.content)
        if total_chars > 5000:
            return "compact"
        return "reason"

    def compact_node(self, state: AgentState) -> dict:
        messages = state["messages"]
        system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
        recent = messages[-4:] if len(messages) > 4 else messages
        
        to_summarize = [m for m in messages if m not in system_msgs and m not in recent]
        if not to_summarize:
            return {}
            
        summary_prompt = [
            SystemMessage(content="Summarize the following conversation history briefly. Focus on key facts and tool observations."),
            HumanMessage(content="\n".join(str(m.content) for m in to_summarize))
        ]
        
        summary = self.llm.invoke(summary_prompt)
        new_system_msg = SystemMessage(content=f"Previous history summary: {summary.content}")
        
        remove_cmds = [RemoveMessage(id=m.id) for m in to_summarize if m.id]
        
        return {"messages": remove_cmds + [new_system_msg]}

    def act_node(self, state: AgentState) -> dict:
        ai_message = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        answered_ids = {m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)}
        
        for tc in ai_message.tool_calls:
            if tc["id"] not in answered_ids:
                decision = interrupt({"tool": tc["name"], "args": tc["args"]})
                
                if decision == "y":
                    try:
                        observation = self.tools.call(tc["name"], tc["args"])
                    except ToolError as e:
                        observation = f"ERROR: {e}"
                else:
                    observation = DENIED_OBSERVATION
                    
                return {
                    "messages": [ToolMessage(
                        content=observation,
                        tool_call_id=tc["id"],
                        status="error" if decision != "y" else "success",
                    )]
                }
        return {}

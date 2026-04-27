"""ReAct engine: Reason -> Act -> Observe.

Refactored to use LangChain and LangGraph across the board,
including native Human-in-the-Loop execution.
"""

from dataclasses import dataclass, field
import json
from typing import Any, Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.language_models.chat_models import BaseChatModel

from .llm import MockLLM
from .tools.registry import ToolError, ToolRegistry, default_registry


DENIED_OBSERVATION = "[denied by user — the human did not approve this tool call]"


class TraceStep(TypedDict):
    i: int
    thought: str
    tool: str | None
    tool_input: dict[str, Any] | None
    observation: str | None
    final_answer: str | None
    permission: str | None


@dataclass
class RunResult:
    final_answer: str
    trace: list[TraceStep] = field(default_factory=list)


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    trace: list[TraceStep]
    step_count: int


class Engine:
    def __init__(
        self,
        llm: BaseChatModel | None = None,
        tools: ToolRegistry | None = None,
        max_steps: int = 10,
        system_prompt: str | None = None,
    ) -> None:
        self.llm = llm or MockLLM()
        self.tools = tools or default_registry()
        self.max_steps = max_steps
        self.system_prompt = system_prompt or (
            "You are Mini Open-Claw, a careful agent. Reason step-by-step, "
            "call tools when you need information, and stop as soon as you "
            "can answer the user. Some tool calls may be denied by the "
            "human; if that happens, adapt — do not retry the same call."
        )
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        
        workflow.add_node("reason", self.reason_node)
        workflow.add_node("act", self.act_node)
        
        workflow.add_edge(START, "reason")
        workflow.add_conditional_edges("reason", self.route_after_reason)
        workflow.add_edge("act", "reason")
        
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory, interrupt_before=["act"])

    def reason_node(self, state: AgentState) -> dict:
        i = state.get("step_count", 0)
        
        llm_with_tools = self.llm.bind_tools(self.tools.get_tools())
        resp = llm_with_tools.invoke(state["messages"])
        
        print(f"\n[step {i}] THOUGHT: {resp.content}")
        
        trace = list(state.get("trace", []))
        
        if not resp.tool_calls:
            print(f"[step {i}] FINAL: {resp.content}")
            trace.append(
                TraceStep(
                    i=i,
                    thought=str(resp.content),
                    tool=None,
                    tool_input=None,
                    observation=None,
                    final_answer=str(resp.content),
                    permission=None,
                )
            )
        else:
            for tc in resp.tool_calls:
                print(f"[step {i}] PROPOSE: {tc['name']}({tc['args']})")
                
        return {
            "messages": [resp],
            "trace": trace,
            "step_count": i + 1,
        }

    def route_after_reason(self, state: AgentState) -> str:
        last_message = state["messages"][-1]
        
        if getattr(last_message, "tool_calls", None):
            return "act"
            
        if state.get("step_count", 0) >= self.max_steps:
            return END
            
        return END

    def act_node(self, state: AgentState) -> dict:
        ai_message = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        i = state.get("step_count", 0) - 1
        
        trace = list(state.get("trace", []))
        tool_messages = []
        
        answered_ids = {m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)}
        
        for tc in ai_message.tool_calls:
            if tc["id"] in answered_ids:
                continue
            
            print(f"[step {i}] ACT: {tc['name']}({tc['args']})")
            try:
                observation = self.tools.call(tc["name"], tc["args"])
            except ToolError as e:
                observation = f"ERROR: {e}"
                
            print(f"[step {i}] OBSERVE: {observation!r}")
            
            tool_messages.append(ToolMessage(
                content=observation,
                tool_call_id=tc["id"]
            ))
            
            trace.append(
                TraceStep(
                    i=i,
                    thought=str(ai_message.content),
                    tool=tc["name"],
                    tool_input=tc["args"],
                    observation=observation,
                    final_answer=None,
                    permission="allow",
                )
            )
            
        return {
            "messages": tool_messages,
            "trace": trace
        }

    def _render_prompt(self, tool_name: str, tool_input: dict, side_effect: bool) -> str:
        tag = "WRITE" if side_effect else "READ"
        banner = "=" * 60
        pretty = json.dumps(tool_input, indent=2, ensure_ascii=False)
        return (
            f"\n{banner}\n"
            f"[permission] tool={tool_name}  type={tag}\n"
            f"input:\n{pretty}\n"
            f"{banner}\n"
            f"Approve? [y]es / [a]ll-this-session / [n]o: "
        )

    def run(self, user_task: str, auto_yes: bool = False) -> RunResult:
        import pathlib
        import sys
        
        system_content = self.system_prompt
        
        skills_dir = pathlib.Path(".claude/skills")
        if skills_dir.exists():
            for skill_file in sorted(skills_dir.glob("*.md")):
                content = skill_file.read_text(encoding="utf-8")
                system_content += f"\n\n--- Skill/Playbook: {skill_file.name} ---\n{content}"

        initial_state = {
            "messages": [
                SystemMessage(content=system_content),
                HumanMessage(content=user_task),
            ],
            "trace": [],
            "step_count": 0,
        }
        
        config = {"configurable": {"thread_id": "main-run"}}
        
        self.graph.invoke(initial_state, config)
        
        session_allowed = set()
        
        while True:
            state = self.graph.get_state(config)
            
            if not state.next:
                break
                
            if state.next[0] == "act":
                ai_message = next((m for m in reversed(state.values["messages"]) if isinstance(m, AIMessage)), None)
                if not ai_message:
                    self.graph.invoke(None, config)
                    continue
                    
                i = state.values.get("step_count", 0) - 1
                trace = list(state.values.get("trace", []))
                
                denied_messages = []
                
                for tc in ai_message.tool_calls:
                    if auto_yes or tc["name"] in session_allowed:
                        decision = "y"
                    else:
                        side_effect = self.tools.side_effect(tc["name"])
                        prompt = self._render_prompt(tc["name"], tc["args"], side_effect)
                        sys.stdout.write(prompt)
                        sys.stdout.flush()
                        decision = sys.stdin.readline().strip().lower()
                        
                        if decision in ("a", "all", "always", "s", "session"):
                            session_allowed.add(tc["name"])
                            decision = "y"
                            
                    if decision not in ("y", "yes"):
                        print(f"[step {i}] DECISION: deny")
                        print(f"[step {i}] OBSERVE: {DENIED_OBSERVATION!r}")
                        denied_messages.append(ToolMessage(
                            content=DENIED_OBSERVATION,
                            tool_call_id=tc["id"],
                            status="error"
                        ))
                        trace.append(
                            TraceStep(
                                i=i,
                                thought=str(ai_message.content),
                                tool=tc["name"],
                                tool_input=tc["args"],
                                observation=DENIED_OBSERVATION,
                                final_answer=None,
                                permission="deny",
                            )
                        )
                    else:
                        print(f"[step {i}] DECISION: allow")
                        
                if denied_messages:
                    self.graph.update_state(config, {"messages": denied_messages, "trace": trace}, as_node="act")
                    
                self.graph.invoke(None, config)
                
        final_state = self.graph.get_state(config)
        last_message = final_state.values["messages"][-1]
        
        if isinstance(last_message, AIMessage) and not getattr(last_message, "tool_calls", None):
            return RunResult(final_answer=str(last_message.content), trace=final_state.values["trace"])
            
        return RunResult(final_answer="(halted: max_steps reached)", trace=final_state.values.get("trace", []))

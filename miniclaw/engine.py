"""ReAct engine: Reason -> Gate -> Act -> Observe.

The engine depends only on the neutral LLM Protocol and a small
permissions interface — it knows nothing about any specific provider.
"""

from dataclasses import dataclass, field
from typing import Any

from .llm import LLM, LLMResponse, Message, MockLLM, ToolCall
from .permissions import Decision, PermissionGate
from .tools.registry import ToolError, ToolRegistry, default_registry


DENIED_OBSERVATION = "[denied by user — the human did not approve this tool call]"


@dataclass
class TraceStep:
    i: int
    thought: str
    tool: str | None
    tool_input: dict[str, Any] | None
    observation: str | None
    final_answer: str | None
    permission: str | None = None


@dataclass
class RunResult:
    final_answer: str
    trace: list[TraceStep] = field(default_factory=list)


class Engine:
    def __init__(
        self,
        llm: LLM | None = None,
        tools: ToolRegistry | None = None,
        max_steps: int = 10,
        system_prompt: str | None = None,
        gate: PermissionGate | None = None,
    ) -> None:
        self.llm = llm or MockLLM()
        self.tools = tools or default_registry()
        self.max_steps = max_steps
        self.gate = gate or PermissionGate()
        self.system_prompt = system_prompt or (
            "You are Mini Open-Claw, a careful agent. Reason step-by-step, "
            "call tools when you need information, and stop as soon as you "
            "can answer the user. Some tool calls may be denied by the "
            "human; if that happens, adapt — do not retry the same call."
        )

    def run(self, user_task: str) -> RunResult:
        messages: list[Message] = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=user_task),
        ]
        tool_specs = self.tools.specs()
        trace: list[TraceStep] = []

        for i in range(self.max_steps):
            # ---- Reason ----
            resp: LLMResponse = self.llm.complete(messages, tool_specs)
            print(f"\n[step {i}] THOUGHT: {resp.thought}")

            if resp.is_final:
                print(f"[step {i}] FINAL: {resp.final_answer}")
                trace.append(
                    TraceStep(i, resp.thought, None, None, None, resp.final_answer)
                )
                return RunResult(final_answer=resp.final_answer or "", trace=trace)

            assert resp.tool is not None and resp.tool_call_id is not None
            tool_input = resp.tool_input or {}
            print(f"[step {i}] PROPOSE: {resp.tool}({tool_input})")

            # ---- Gate ----
            decision = self.gate.request(
                resp.tool,
                tool_input,
                side_effect=self.tools.side_effect(resp.tool),
            )
            print(f"[step {i}] DECISION: {decision.value}")

            if decision is Decision.DENY:
                observation = DENIED_OBSERVATION
            else:
                # ---- Act ----
                print(f"[step {i}] ACT: {resp.tool}({tool_input})")
                try:
                    observation = self.tools.call(resp.tool, tool_input)
                except ToolError as e:
                    observation = f"ERROR: {e}"

            # ---- Observe ----
            print(f"[step {i}] OBSERVE: {observation!r}")

            messages.append(Message(
                role="assistant",
                content=resp.thought,
                tool_calls=[ToolCall(
                    id=resp.tool_call_id,
                    name=resp.tool,
                    arguments=tool_input,
                )],
            ))
            messages.append(Message(
                role="tool",
                content=observation,
                tool_call_id=resp.tool_call_id,
            ))

            trace.append(TraceStep(
                i=i,
                thought=resp.thought,
                tool=resp.tool,
                tool_input=tool_input,
                observation=observation,
                final_answer=None,
                permission=decision.value,
            ))

        return RunResult(final_answer="(halted: max_steps reached)", trace=trace)

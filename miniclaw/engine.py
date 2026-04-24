"""ReAct engine: Reason -> Act -> Observe, looping until the model halts
or a hard step budget is reached."""

from dataclasses import dataclass, field
from typing import Any

from .llm import LLMResponse, MockLLM
from .tools.registry import ToolError, ToolRegistry, default_registry


@dataclass
class TraceStep:
    i: int
    thought: str
    tool: str | None
    tool_input: dict[str, Any] | None
    observation: str | None
    final_answer: str | None


@dataclass
class RunResult:
    final_answer: str
    trace: list[TraceStep] = field(default_factory=list)


class Engine:
    def __init__(
        self,
        llm: MockLLM | None = None,
        tools: ToolRegistry | None = None,
        max_steps: int = 10,
    ) -> None:
        self.llm = llm or MockLLM()
        self.tools = tools or default_registry()
        self.max_steps = max_steps

    def run(self, user_task: str) -> RunResult:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": user_task},
        ]
        trace: list[TraceStep] = []

        for i in range(self.max_steps):
            # ---- Reason ----
            resp: LLMResponse = self.llm.complete(messages)
            print(f"\n[step {i}] THOUGHT: {resp.thought}")

            if resp.is_final:
                print(f"[step {i}] FINAL: {resp.final_answer}")
                trace.append(
                    TraceStep(i, resp.thought, None, None, None, resp.final_answer)
                )
                return RunResult(final_answer=resp.final_answer or "", trace=trace)

            # ---- Act ----
            assert resp.tool is not None
            print(f"[step {i}] ACT: {resp.tool}({resp.tool_input})")
            try:
                observation = self.tools.call(resp.tool, resp.tool_input or {})
            except ToolError as e:
                observation = f"ERROR: {e}"

            # ---- Observe ----
            print(f"[step {i}] OBSERVE: {observation!r}")
            messages.append(
                {
                    "role": "assistant",
                    "content": f"thought={resp.thought} tool={resp.tool} input={resp.tool_input}",
                }
            )
            messages.append({"role": "tool", "content": observation})

            trace.append(
                TraceStep(i, resp.thought, resp.tool, resp.tool_input, observation, None)
            )

        return RunResult(
            final_answer="(halted: max_steps reached)", trace=trace
        )

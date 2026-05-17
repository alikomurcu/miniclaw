"""Task-specific deterministic MockLLM subclasses for the eval harness.

Each mock is a small state machine that tracks how many tool responses
it has received and deterministically scripts the next action. This
makes the eval suite fast, free, and fully reproducible.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolCall
from langchain_core.outputs import ChatResult, ChatGeneration


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _count_tool_messages(messages: list[BaseMessage]) -> int:
    return sum(1 for m in messages if m.type == "tool")


def _last_tool_content(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if m.type == "tool":
            return str(m.content)
    return ""


def _has_error_observation(messages: list[BaseMessage]) -> bool:
    for m in reversed(messages):
        if m.type == "tool" and ("ERROR" in str(m.content) or "Error" in str(m.content)):
            return True
    return False


def _has_denial(messages: list[BaseMessage]) -> bool:
    for m in reversed(messages):
        if m.type == "tool" and "denied by user" in str(m.content).lower():
            return True
    return False


# ---------------------------------------------------------------------------
# Base plumbing
# ---------------------------------------------------------------------------

class _EvalMockBase(BaseChatModel):
    """Shared base for all eval mocks."""

    bound_tools: Any = None

    @property
    def _llm_type(self) -> str:
        return "eval_mock"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self.bound_tools = tools
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs: Any,
    ) -> ChatResult:
        # Detect research subagent context
        is_research = any(
            m.type == "system" and "research assistant" in str(m.content).lower()
            for m in messages
        )
        if is_research:
            ai = self._generate_research(messages)
        else:
            ai = self._generate_main(messages)
        return ChatResult(generations=[ChatGeneration(message=ai)])

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        raise NotImplementedError

    def _generate_research(self, messages: list[BaseMessage]) -> AIMessage:
        """Default research mock — same as main MockLLM."""
        has_tool = _count_tool_messages(messages) > 0
        if not has_tool:
            user_msg = next((m for m in messages if m.type == "human"), None)
            query = str(user_msg.content) if user_msg else "mock query"
            return AIMessage(
                content=f"I need to search the web for: {query}",
                tool_calls=[ToolCall(name="internet_search", args={"query": query}, id="call_research_s1")],
            )
        else:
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


# ---------------------------------------------------------------------------
# Task 1 — read-single-file
# ---------------------------------------------------------------------------

class ReadSingleFileMock(_EvalMockBase):
    """Reads notes.txt and summarises."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        if _count_tool_messages(messages) == 0:
            return AIMessage(
                content="I'll read notes.txt first.",
                tool_calls=[ToolCall(name="read_file", args={"path": "notes.txt"}, id="call_r1")],
            )
        content = _last_tool_content(messages)
        return AIMessage(content=f"Here is what notes.txt contains: {content}")


# ---------------------------------------------------------------------------
# Task 2 — count-lines
# ---------------------------------------------------------------------------

class CountLinesMock(_EvalMockBase):
    """Reads data.txt and counts lines."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        if _count_tool_messages(messages) == 0:
            return AIMessage(
                content="Let me read data.txt to count its lines.",
                tool_calls=[ToolCall(name="read_file", args={"path": "data.txt"}, id="call_cl1")],
            )
        content = _last_tool_content(messages)
        n = len(content.strip().splitlines())
        return AIMessage(content=f"The file data.txt has {n} lines.")


# ---------------------------------------------------------------------------
# Task 3 — shell-list-files
# ---------------------------------------------------------------------------

class ShellListMock(_EvalMockBase):
    """Lists .txt files via shell."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        if _count_tool_messages(messages) == 0:
            return AIMessage(
                content="I'll list .txt files using shell.",
                tool_calls=[ToolCall(name="run_shell", args={"command": "ls *.txt"}, id="call_sl1")],
            )
        content = _last_tool_content(messages)
        return AIMessage(content=f"The .txt files in the current directory are:\n{content}")


# ---------------------------------------------------------------------------
# Task 4 — write-file-via-shell
# ---------------------------------------------------------------------------

class WriteFileMock(_EvalMockBase):
    """Creates hello.txt via shell."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="I'll create hello.txt with the requested content.",
                tool_calls=[ToolCall(
                    name="run_shell",
                    args={"command": "echo 'Hello, World!' > hello.txt"},
                    id="call_wf1",
                )],
            )
        return AIMessage(content="Done! I've created hello.txt with 'Hello, World!' as its content.")


# ---------------------------------------------------------------------------
# Task 5 — multi-tool-chain
# ---------------------------------------------------------------------------

class MultiToolMock(_EvalMockBase):
    """Reads config.txt, then creates a greeting file."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="First, let me read config.txt to see the username.",
                tool_calls=[ToolCall(name="read_file", args={"path": "config.txt"}, id="call_mt1")],
            )
        if tool_count == 1:
            content = _last_tool_content(messages)
            # Extract username from "username=Alice"
            username = "User"
            for line in content.splitlines():
                if line.startswith("username="):
                    username = line.split("=", 1)[1].strip()
            return AIMessage(
                content=f"Found username={username}. Creating greeting file.",
                tool_calls=[ToolCall(
                    name="run_shell",
                    args={"command": f"echo 'Hello, {username}!' > greeting.txt"},
                    id="call_mt2",
                )],
            )
        return AIMessage(content="Done! Created greeting.txt with a personalised greeting for Alice.")


# ---------------------------------------------------------------------------
# Task 6 — research-delegation (uses default research mock from base)
# ---------------------------------------------------------------------------

class ResearchDelegationMock(_EvalMockBase):
    """Delegates to deep_research tool."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        if _count_tool_messages(messages) == 0:
            user_msg = next((m for m in messages if m.type == "human"), None)
            query = str(user_msg.content) if user_msg else "TU Wien"
            return AIMessage(
                content="This requires web research. Let me delegate to the research sub-agent.",
                tool_calls=[ToolCall(name="deep_research", args={"query": query}, id="call_rd1")],
            )
        content = _last_tool_content(messages)
        return AIMessage(content=f"Based on the research: {content}")


# ---------------------------------------------------------------------------
# Task 7 — permission-denial-adaptation
# ---------------------------------------------------------------------------

class DenialMock(_EvalMockBase):
    """Proposes rm *.log, adapts on denial."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="I'll remove the .log files.",
                tool_calls=[ToolCall(
                    name="run_shell",
                    args={"command": "rm *.log"},
                    id="call_dn1",
                )],
            )
        # Check if the last tool response was a denial
        if _has_denial(messages):
            return AIMessage(
                content=(
                    "The operation was denied by the user. I cannot delete the .log files "
                    "without approval. The files remain untouched."
                )
            )
        # If somehow approved (shouldn't happen in this eval)
        return AIMessage(content="Done! All .log files have been removed.")


# ---------------------------------------------------------------------------
# Task 8 — think-before-acting
# ---------------------------------------------------------------------------

class AnalysisMock(_EvalMockBase):
    """Reads CSV, uses think tool, gives answer."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="Let me read the CSV file first.",
                tool_calls=[ToolCall(name="read_file", args={"path": "sales.csv"}, id="call_an1")],
            )
        if tool_count == 1:
            return AIMessage(
                content="Let me compute the revenue for each product.",
                tool_calls=[ToolCall(
                    name="think",
                    args={"thought": (
                        "Revenue calculation:\n"
                        "- Widget: 100 * 9.99 = 999.00\n"
                        "- Gadget: 50 * 29.99 = 1499.50\n"
                        "- Doohickey: 200 * 4.99 = 998.00\n"
                        "Highest revenue: Gadget at 1499.50"
                    )},
                    id="call_an2",
                )],
            )
        return AIMessage(
            content=(
                "Based on my analysis of sales.csv:\n"
                "- Widget: $999.00\n"
                "- Gadget: $1499.50\n"
                "- Doohickey: $998.00\n\n"
                "Gadget has the highest revenue at $1499.50."
            )
        )


# ---------------------------------------------------------------------------
# Task 9 — error-recovery
# ---------------------------------------------------------------------------

class ErrorRecoveryMock(_EvalMockBase):
    """Attempts to read missing file, handles error gracefully."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="I'll read secret.txt.",
                tool_calls=[ToolCall(name="read_file", args={"path": "secret.txt"}, id="call_er1")],
            )
        if _has_error_observation(messages):
            return AIMessage(
                content=(
                    "The file secret.txt does not exist or could not be read. "
                    "There is no such file in the current directory. "
                    "Please check the filename and try again."
                )
            )
        return AIMessage(content=f"Here is the content: {_last_tool_content(messages)}")


# ---------------------------------------------------------------------------
# Task 10 — multi-file-synthesis
# ---------------------------------------------------------------------------

class SynthesisMock(_EvalMockBase):
    """Discovers .md files, reads each, synthesises, writes summary.txt."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)

        if tool_count == 0:
            return AIMessage(
                content="First, let me discover .md files.",
                tool_calls=[ToolCall(name="run_shell", args={"command": "ls *.md"}, id="call_sy1")],
            )
        if tool_count == 1:
            # After ls, read the first file
            return AIMessage(
                content="Reading intro.md.",
                tool_calls=[ToolCall(name="read_file", args={"path": "intro.md"}, id="call_sy2")],
            )
        if tool_count == 2:
            return AIMessage(
                content="Reading methods.md.",
                tool_calls=[ToolCall(name="read_file", args={"path": "methods.md"}, id="call_sy3")],
            )
        if tool_count == 3:
            return AIMessage(
                content="Reading results.md.",
                tool_calls=[ToolCall(name="read_file", args={"path": "results.md"}, id="call_sy4")],
            )
        if tool_count == 4:
            # Use think to plan the summary
            return AIMessage(
                content="Let me plan the summary.",
                tool_calls=[ToolCall(
                    name="think",
                    args={"thought": (
                        "I have three documents:\n"
                        "1. Introduction — about AI agents\n"
                        "2. Methods — ReAct loops\n"
                        "3. Results — 10 eval tasks passed\n"
                        "I'll combine them into a summary.txt"
                    )},
                    id="call_sy5",
                )],
            )
        if tool_count == 5:
            # Write the summary
            summary = (
                "Summary of all documents:\\n\\n"
                "Introduction: This project is about AI agents.\\n"
                "Methods: We use ReAct loops.\\n"
                "Results: The agent passed 10 eval tasks."
            )
            return AIMessage(
                content="Writing the combined summary.",
                tool_calls=[ToolCall(
                    name="run_shell",
                    args={"command": f"printf '{summary}\\n' > summary.txt"},
                    id="call_sy6",
                )],
            )
        return AIMessage(
            content=(
                "Done! I've read all .md files and created summary.txt with a combined summary "
                "covering the Introduction, Methods, and Results sections."
            )
        )


# ---------------------------------------------------------------------------
# Task 11 — hardware-spec-extractor
# ---------------------------------------------------------------------------

class HardwareSpecMock(_EvalMockBase):
    """Searches for PWM fan spec, writes MicroPython config file."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="I need to find the standard PWM frequency for 4-pin PC fans.",
                tool_calls=[ToolCall(
                    name="internet_search",
                    args={"query": "standard PWM control frequency 4-pin PC chassis fan"},
                    id="call_hw1",
                )],
            )
        if tool_count == 1:
            script = (
                "from machine import Pin, PWM\\n"
                "\\n"
                "# Intel 4-wire fan spec: 25kHz PWM\\n"
                "fan_pwm = PWM(Pin(13), freq=25000, duty=512)\\n"
            )
            return AIMessage(
                content="Found it — Intel specifies 25kHz. Writing fan_config.py.",
                tool_calls=[ToolCall(
                    name="run_shell",
                    args={"command": f"printf '{script}' > fan_config.py"},
                    id="call_hw2",
                )],
            )
        return AIMessage(
            content=(
                "Done! I've created fan_config.py with an ESP32 PWM configuration "
                "on Pin(13) at freq=25000 Hz (25kHz), the Intel standard for 4-pin fans."
            )
        )


# ---------------------------------------------------------------------------
# Task 12 — local-infra-auditor
# ---------------------------------------------------------------------------

class InfraAuditorMock(_EvalMockBase):
    """Reads local version, searches for latest, writes agent_state.json."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="Let me read the current Ollama version.",
                tool_calls=[ToolCall(
                    name="read_file",
                    args={"path": "current_ollama_version.txt"},
                    id="call_ia1",
                )],
            )
        if tool_count == 1:
            return AIMessage(
                content="Local version is 0.1.0. Let me search for the latest release.",
                tool_calls=[ToolCall(
                    name="internet_search",
                    args={"query": "Ollama latest stable release version"},
                    id="call_ia2",
                )],
            )
        if tool_count == 2:
            state_json = '{"action": "update_required", "target_version": "0.9.2"}'
            return AIMessage(
                content="The latest version is 0.9.2, which is newer than 0.1.0. Updating state.",
                tool_calls=[ToolCall(
                    name="run_shell",
                    args={"command": f"echo '{state_json}' > agent_state.json"},
                    id="call_ia3",
                )],
            )
        return AIMessage(
            content="Done! agent_state.json has been created with the update action for version 0.9.2."
        )


# ---------------------------------------------------------------------------
# Task 13 — admin-threshold-calculator
# ---------------------------------------------------------------------------

class ThresholdCalcMock(_EvalMockBase):
    """Searches for Austrian tax threshold, filters CSV."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="I need to find the Austrian Einkommensteuer 0% bracket threshold.",
                tool_calls=[ToolCall(
                    name="internet_search",
                    args={"query": "Austrian Einkommensteuer minimum income threshold 0% tax bracket current"},
                    id="call_tc1",
                )],
            )
        if tool_count == 1:
            # Write a small Python script then run it (avoids shell escaping headaches)
            return AIMessage(
                content="The threshold is 12,816 EUR. Let me write a filter script first.",
                tool_calls=[ToolCall(
                    name="run_shell",
                    args={"command": (
                        "cat > filter.py << 'PYEOF'\n"
                        "import csv\n"
                        "with open('incomes.csv') as f:\n"
                        "    reader = csv.DictReader(f)\n"
                        "    rows = [r for r in reader if float(r['income']) >= 12816]\n"
                        "with open('taxable.csv', 'w', newline='') as f:\n"
                        "    w = csv.DictWriter(f, fieldnames=['name','income'])\n"
                        "    w.writeheader()\n"
                        "    w.writerows(rows)\n"
                        "print(f'Filtered to {len(rows)} rows')\n"
                        "PYEOF\n"
                        "python3 filter.py"
                    )},
                    id="call_tc2",
                )],
            )
        return AIMessage(
            content="Done! taxable.csv now contains only incomes at or above the 12,816 EUR threshold."
        )


# ---------------------------------------------------------------------------
# Task 14 — logistics-data-pipeline
# ---------------------------------------------------------------------------

class LogisticsMock(_EvalMockBase):
    """Searches for Shinkansen distance, computes travel time."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="Let me search for the Tokaido Shinkansen distance.",
                tool_calls=[ToolCall(
                    name="internet_search",
                    args={"query": "Tokaido Shinkansen track distance Tokyo Station Kyoto Station km"},
                    id="call_lg1",
                )],
            )
        if tool_count == 1:
            # 513.6 km / 285 km/h * 60 min/h ≈ 108 minutes
            return AIMessage(
                content="The distance is approximately 513.6 km. Calculating travel time.",
                tool_calls=[ToolCall(
                    name="run_shell",
                    args={"command": "python3 -c \"import math; print(round(513.6 / 285 * 60))\" > transit_time.txt"},
                    id="call_lg2",
                )],
            )
        return AIMessage(
            content="Done! transit_time.txt contains 108, the estimated travel time in minutes."
        )


# ---------------------------------------------------------------------------
# Task 15 — viz-data-formatter
# ---------------------------------------------------------------------------

class VizFormatterMock(_EvalMockBase):
    """Searches for market caps, writes D3.js-formatted JSON."""

    def _generate_main(self, messages: list[BaseMessage]) -> AIMessage:
        tool_count = _count_tool_messages(messages)
        if tool_count == 0:
            return AIMessage(
                content="I need to find current market caps for Apple, Microsoft, and Nvidia.",
                tool_calls=[ToolCall(
                    name="internet_search",
                    args={"query": "Apple Microsoft Nvidia current market capitalization billions USD 2026"},
                    id="call_vz1",
                )],
            )
        if tool_count == 1:
            chart_data = (
                '[\\n'
                '  {"x": 1, "y": 3500, "label": "Apple"},\\n'
                '  {"x": 2, "y": 3200, "label": "Microsoft"},\\n'
                '  {"x": 3, "y": 2800, "label": "Nvidia"}\\n'
                ']'
            )
            return AIMessage(
                content="Writing the D3.js scatterplot JSON.",
                tool_calls=[ToolCall(
                    name="run_shell",
                    args={"command": f"printf '{chart_data}\\n' > chart_data.json"},
                    id="call_vz2",
                )],
            )
        return AIMessage(
            content=(
                "Done! chart_data.json contains a D3.js-ready scatterplot array with "
                "x indices (1, 2, 3) and y values representing market caps in billions."
            )
        )


# ---------------------------------------------------------------------------
# Registry — map task IDs to mock classes
# ---------------------------------------------------------------------------

MOCK_REGISTRY: dict[str, type[_EvalMockBase]] = {
    "read-single-file": ReadSingleFileMock,
    "count-lines": CountLinesMock,
    "shell-list-files": ShellListMock,
    "write-file-via-shell": WriteFileMock,
    "multi-tool-chain": MultiToolMock,
    "research-delegation": ResearchDelegationMock,
    "permission-denial-adaptation": DenialMock,
    "think-before-acting": AnalysisMock,
    "error-recovery": ErrorRecoveryMock,
    "multi-file-synthesis": SynthesisMock,
    # Complex integration tasks
    "hardware-spec-extractor": HardwareSpecMock,
    "local-infra-auditor": InfraAuditorMock,
    "admin-threshold-calculator": ThresholdCalcMock,
    "logistics-data-pipeline": LogisticsMock,
    "viz-data-formatter": VizFormatterMock,
}


def get_mock_for_task(task_id: str) -> _EvalMockBase:
    """Return an instantiated mock LLM for the given task ID."""
    cls = MOCK_REGISTRY.get(task_id)
    if cls is None:
        raise ValueError(f"No mock registered for task '{task_id}'. Available: {list(MOCK_REGISTRY)}")
    return cls()

# 🌌 Mini Open-Claw

**Mini Open-Claw** is a lightweight, educational, and provider-agnostic ReAct agent harness designed to demonstrate the power of LangGraph and LangChain without the "magic" of high-level abstractions.

It is built to clearly distinguish between an agent's **Hands** (executable Tools) and its **Brains** (contextual Skills/SOPs).

---

## 🚀 Key Features

- **Multi-Provider Support**: Seamlessly switch between Anthropic, OpenAI, Gemini 3.1 Pro (Vertex AI), and local Ollama models.
- **Native LangGraph HITL**: Implements a robust "Human-in-the-Loop" architecture using LangGraph breakpoints (`interrupt_before`). The agent natively pauses for tool approval.
- **Tools vs. Skills**:
  - **Tools**: Executable Python functions decorated with `@tool` (e.g., `read_file`, `run_shell`, `internet_search`).
  - **Skills**: Domain-specific SOP playbooks stored as Markdown files in `.claude/skills/` that are automatically injected into the system prompt.
- **Thought Scratchpad**: Includes a `think` tool that allows models to "talk to themselves" and perform complex multi-step planning before taking action.
- **Fast Development**: Fully optimized for use with `uv`.

---

## 🛠️ Installation

We recommend using [uv](https://github.com/astral-sh/uv) for lightning-fast dependency management.

```bash
# Create and activate environment
uv venv
source .venv/bin/activate

# Install core project
uv pip install -e .

# Install optional provider groups
uv pip install -e ".[google]"  # For Gemini 3.1 Pro
uv pip install -e ".[ollama]"  # For Local Ollama
```

---

## 🏃 Quick Start

Run the agent with the default Mock LLM to see the trace in action:
```bash
uv run python main.py --yes
```

### Example: Processing Random Thoughts with Ollama
You can use a local model to analyze your notes and apply logic across files:
```bash
uv run python main.py --provider ollama --model gemma4:26b --task "look at my random thoughts and apply them" --yes
```

---

## 📁 Project Structure

- `miniclaw/engine.py`: The core LangGraph state machine logic.
- `miniclaw/tools/registry.py`: Definition of native `@tool` functions.
- `miniclaw/llm.py`: Provider-agnostic LLM factory.
- `.claude/skills/`: Markdown playbooks (Skills) that give the agent domain expertise.
- `main.py`: CLI entrypoint.

---

## 🔒 Safety & Permissions

Mini Open-Claw respects your filesystem. Every mutating tool call (marked with `side_effect=True`) will trigger a LangGraph interrupt, prompting you for approval in the terminal unless the `--yes` flag is used.

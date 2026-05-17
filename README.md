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

## 🔑 API Keys

Depending on the provider you choose, you will need to set the corresponding environment variable:

- **OpenAI**: `export OPENAI_API_KEY="sk-..."`
- **Anthropic**: `export ANTHROPIC_API_KEY="sk-ant-..."`
- **Google / Vertex AI**: `export GOOGLE_API_KEY="..."`
- **Tavily** (for deep web research): `export TAVILY_API_KEY="tvly-..."`

*Note: You can configure which environment variable the agent looks for by setting `api_key_env` in your `miniclaw.toml`.*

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
- `evals/`: Automated test suite and deterministic mocks.

---

## 🧪 Testing & Evals

Mini Open-Claw includes an automated "eval-as-code" harness that runs the agent against 10 progressively difficult tasks in isolated sandboxes.

```bash
# Run the full suite with deterministic mocks
uv run python -m evals.run

# Run a specific task with detailed assertion details
uv run python -m evals.run --task multi-file-synthesis --verbose

# Run tests against a real model (e.g. Ollama)
uv run python -m evals.run --provider ollama --model gemma4:26b
```

---

## 🔒 Safety & Permissions

Mini Open-Claw respects your filesystem. Every mutating tool call (marked with `side_effect=True`) will trigger a LangGraph interrupt, prompting you for approval in the terminal unless the `--yes` flag is used.

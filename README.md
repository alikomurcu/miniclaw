# 🌌 Mini Open-Claw

**Mini Open-Claw** is a lightweight, educational, and provider-agnostic ReAct agent harness designed to demonstrate the power of LangGraph and LangChain without the "magic" of high-level abstractions.

It is built to clearly distinguish between an agent's **Hands** (executable Tools) and its **Brains** (contextual Skills/SOPs).

---

## 🚀 Key Features

- **Multi-Provider Support**: Seamlessly switch between Anthropic, OpenAI, Gemini 3.1 Pro (Vertex AI), and local Ollama models.
- **Native LangGraph HITL**: Implements a robust "Human-in-the-Loop" architecture using LangGraph breakpoints (`interrupt_before`). The agent natively pauses for tool approval.
- **Tools vs. Skills**:
  - **Tools**: Executable Python functions decorated with `@tool` (e.g., `read_file`, `run_shell`, `internet_search`).
  - **Skills**: Domain-specific SOP playbooks stored as Markdown files in `.miniclaw/skills/` that are automatically injected into the system prompt.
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

## 🐳 Containerized Usage

The whole agent runs in Docker — no local Python install required. One command
builds the image and drops you into an interactive agent session in *your*
terminal. Orchestration flags layer on optional services; any other arguments
are forwarded straight to `main.py`.

```bash
# 1. Set your API keys
cp .env.example .env
# edit .env

# 2. Interactive agent (default)
./start.sh                                          # bash / Git Bash
start.bat                                           # Windows
./start.sh --provider anthropic --model claude-opus-4-7

# 3. Orchestration flags (combine freely, in any order)
./start.sh -telegram                                # also run the Telegram bot daemon
./start.sh -localCalendar                           # also run a local CalDAV calendar, auto-wired
./start.sh -ollama --model llama3.1                 # also attach a local Ollama LLM, auto-wired
./start.sh -giveAccess "/path/to/dir"               # mount that host folder at /workspace (read-write)
./start.sh -ollama -localCalendar --model llama3.1  # fully local: LLM + calendar, no API keys
```

- **`-telegram`** builds and starts the `telegram-bot` service in the background.
  Configure it with `TELEGRAM_BOT_TOKEN` + `TELEGRAM_ALLOWED_USER_ID` (env / `.env`)
  or a `[telegram]` section in `miniclaw.toml`.
- **`-localCalendar`** builds a self-contained Radicale CalDAV image (with a
  ready-to-use `personal` calendar baked in), starts it, and points the agent at
  `http://radicale:5232/` as user `miniclaw` — no `miniclaw.toml` edits needed. The
  `calendar_*` tools work out of the box.
- **`-ollama`** wires the agent to a local Ollama LLM. If an Ollama is **already
  running on your host** (`localhost:11434`), it reuses that one over the Docker
  Desktop gateway (`host.docker.internal:11434`) and its already-pulled models;
  otherwise it starts the bundled `ollama` compose service and pulls the model named
  by `--model` / `MINICLAW_MODEL`. Either way it sets `MINICLAW_PROVIDER=ollama` and
  `MINICLAW_BASE_URL`, so the agent reaches the server instead of falling back to the
  container's own `localhost:11434` (the cause of `[Errno 111] Connection refused`).
  An explicit `--provider` / `--base-url` always wins. Use a tool-calling-capable
  model (e.g. `llama3.1`, `qwen2.5`) so the agent can actually invoke its tools.
- **`-giveAccess "Dir"`** bind-mounts the folder read-write at `/workspace` inside
  the container, so the agent can read and edit files there via its `read_file` /
  `run_shell` tools.

The `-telegram` / `-localCalendar` / `-ollama` services keep running after you exit
the agent. Stop everything with `docker compose -f agent-env/compose.yaml down`.

<details>
<summary>Advanced: drive compose directly</summary>

```bash
# Local Ollama LLM, by hand (the manual equivalent of `-ollama`).
# agent reaches the compose service at http://ollama:11434
docker compose -f agent-env/compose.yaml --profile ollama up -d ollama
docker compose -f agent-env/compose.yaml --profile ollama exec ollama ollama pull llama3.1
MINICLAW_PROVIDER=ollama MINICLAW_MODEL=llama3.1 MINICLAW_BASE_URL=http://ollama:11434 \
  ./start.sh --task "hello" --yes

# Long-running Telegram bot (equivalent to -telegram)
docker compose -f agent-env/compose.yaml --profile telegram up -d telegram-bot
docker compose -f agent-env/compose.yaml logs -f telegram-bot

# Production-shaped image (source baked in, no host coupling)
docker compose -f agent-env/compose.yaml --profile prod build agent-prod
```
</details>

Profiles compose freely. Sessions, traces and subagent workspaces live in named
Docker volumes, so they survive `down`/`up` cycles.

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

## 💬 Telegram Bot

Mini Open-Claw can run as a Telegram bot — a single-user frontend that talks to
the same agent engine as the CLI. Conversations are persisted (they survive bot
restarts), and only the final answer is sent back; step-by-step output stays on
the server console.

> ⚠️ **Single-user, auto-approve.** Every tool call is auto-approved over
> Telegram — there is no permission gate yet. Only the configured
> `allowed_user_id` is served; all other senders are ignored.

**1. Create a bot.** Message [@BotFather](https://t.me/BotFather), send
`/newbot`, follow the prompts, and copy the **bot token**.

**2. Find your user id.** Message [@userinfobot](https://t.me/userinfobot) and
copy your numeric **Id**.

**3. Configure.** Add a `[telegram]` section to your `miniclaw.toml`:
```toml
[telegram]
bot_token = "123456789:ABCdef..."
allowed_user_id = 123456789
```

**4. Run it.**
```bash
uv run python main.py --telegram
```

Then open your bot in Telegram and send `/start`. Commands:

- `/start` — greeting and status
- `/new` — reset the conversation to a fresh session

---

## 📁 Project Structure

- `miniclaw/engine.py`: The core LangGraph state machine logic.
- `miniclaw/tools/registry.py`: Definition of native `@tool` functions.
- `miniclaw/llm.py`: Provider-agnostic LLM factory.
- `miniclaw/telegram_bot.py`: Telegram bot frontend.
- `.miniclaw/skills/`: Markdown playbooks (Skills) that give the agent domain expertise.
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

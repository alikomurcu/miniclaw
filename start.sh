#!/usr/bin/env bash
# Build and run miniclaw inside Docker, then drop you into an interactive agent
# session in *this* terminal. Orchestration flags enable optional services:
#
#   ./start.sh                                   interactive agent only
#   ./start.sh -telegram                         + run the Telegram bot daemon
#   ./start.sh -localCalendar                    + run a local CalDAV server, wired in
#   ./start.sh -ollama --model llama3.1          + attach a local Ollama LLM, wired in
#   ./start.sh -giveAccess "/path/to/dir"        mount that host folder at /workspace (rw)
#   ./start.sh -ollama -localCalendar -giveAccess "./data" --model llama3.1
#
# Any non-flag arguments (e.g. --provider/--model/--task/--yes) are forwarded to
# main.py. API keys are read from a .env file in the project root, if present.
# (Copy .env.example to .env to get started.)
#
# The -telegram / -localCalendar / -ollama services keep running in the background
# after you exit the agent. Stop them with:
#   docker compose -f agent-env/compose.yaml down

set -euo pipefail

INVOKE_DIR="$(pwd)"
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

cd "$ROOT_DIR"

if ! command -v docker >/dev/null 2>&1; then
  echo "error: docker is not installed or not on PATH" >&2
  exit 1
fi

ENV_FILE_ARG=()
if [[ -f .env ]]; then
  ENV_FILE_ARG=(--env-file .env)
fi
# Relative compose path (cwd is ROOT_DIR) so Git Bash never mangles it — matters
# because -giveAccess turns on MSYS_NO_PATHCONV for the bind-mount argument.
COMPOSE=(docker compose "${ENV_FILE_ARG[@]}" -f agent-env/compose.yaml)

# --- Parse orchestration flags; collect everything else for main.py ----------
WITH_TELEGRAM=0
WITH_CALENDAR=0
WITH_OLLAMA=0
GIVE_ACCESS=""
PASS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -telegram)      WITH_TELEGRAM=1; shift ;;
    -localCalendar) WITH_CALENDAR=1; shift ;;
    -ollama)        WITH_OLLAMA=1; shift ;;
    -giveAccess)
      [[ $# -ge 2 ]] || { echo "error: -giveAccess requires a directory path" >&2; exit 1; }
      GIVE_ACCESS="$2"; shift 2 ;;
    *) PASS+=("$1"); shift ;;
  esac
done

ENABLED=()
RUN_ARGS=()

# --- -localCalendar: build + start the bundled CalDAV server and wire it in --
if [[ "$WITH_CALENDAR" == "1" ]]; then
  "${COMPOSE[@]}" --profile caldav build radicale
  "${COMPOSE[@]}" --profile caldav up -d radicale
  export MINICLAW_CALENDAR_PROVIDER=caldav
  export MINICLAW_CALENDAR_URL="http://radicale:5232/"
  export MINICLAW_CALENDAR_USERNAME=miniclaw
  export MINICLAW_CALENDAR_ID=personal
  export CALENDAR_SECRET="${CALENDAR_SECRET:-miniclaw}"
  ENABLED+=("local CalDAV calendar (radicale:5232)")
fi

# --- -ollama: wire the agent to a local Ollama LLM ---------------------------
# Prefer a native Ollama already serving on the host (reuse its models, no image
# pull); otherwise bring up the bundled compose ollama service and pull the model.
if [[ "$WITH_OLLAMA" == "1" ]]; then
  # Peek the passthrough args (do NOT consume them): the model comes from --model
  # / MINICLAW_MODEL; and we only export provider/base_url below if the user did
  # not pass --provider / --base-url (main.py precedence is CLI > env, so CLI wins).
  OLLAMA_MODEL="${MINICLAW_MODEL:-}"
  USER_SET_PROVIDER=0
  USER_SET_BASE_URL=0
  if [[ ${#PASS[@]} -gt 0 ]]; then
    for ((i = 0; i < ${#PASS[@]}; i++)); do
      case "${PASS[$i]}" in
        --provider|--provider=*) USER_SET_PROVIDER=1 ;;
        --base-url|--base-url=*)  USER_SET_BASE_URL=1 ;;
        --model)    OLLAMA_MODEL="${PASS[$((i + 1))]:-$OLLAMA_MODEL}" ;;
        --model=*)  OLLAMA_MODEL="${PASS[$i]#--model=}" ;;
      esac
    done
  fi

  OLLAMA_URL="http://ollama:11434"
  if command -v curl >/dev/null 2>&1 && curl -fsS -m 2 http://localhost:11434/api/version >/dev/null 2>&1; then
    # A native Ollama is already serving on the host — reach it from the container
    # via the Docker Desktop host gateway and reuse the models it already has.
    OLLAMA_URL="http://host.docker.internal:11434"
    echo "[start] detected a native Ollama on the host; using ${OLLAMA_URL}"
    if [[ -n "$OLLAMA_MODEL" ]] \
       && ! curl -fsS -m 2 http://localhost:11434/api/tags 2>/dev/null | grep -q "$OLLAMA_MODEL"; then
      echo "warning: model '${OLLAMA_MODEL}' not found on the host Ollama — pull it with: ollama pull ${OLLAMA_MODEL}" >&2
    fi
    ENABLED+=("native Ollama LLM (host.docker.internal:11434${OLLAMA_MODEL:+, model ${OLLAMA_MODEL}})")
  else
    # No native server — bring up the bundled compose ollama service (stock image,
    # no build) and pull the model. `up -d` returns before the HTTP server accepts
    # connections, so poll until it answers, else the first chat hits Errno 111.
    "${COMPOSE[@]}" --profile ollama up -d ollama
    echo "[start] waiting for ollama server to accept connections..."
    for _ in $(seq 1 30); do
      "${COMPOSE[@]}" --profile ollama exec -T ollama ollama list >/dev/null 2>&1 && break
      sleep 2
    done
    if [[ -n "$OLLAMA_MODEL" ]]; then
      echo "[start] pulling ollama model: ${OLLAMA_MODEL}"
      if ! "${COMPOSE[@]}" --profile ollama exec -T ollama ollama pull "$OLLAMA_MODEL"; then
        echo "warning: failed to pull '${OLLAMA_MODEL}' (bad tag or offline?); continuing." >&2
      fi
    else
      echo "warning: -ollama: no model selected; pass --model <tag> or set MINICLAW_MODEL." >&2
    fi
    ENABLED+=("local Ollama LLM (ollama:11434${OLLAMA_MODEL:+, model ${OLLAMA_MODEL}})")
  fi

  # CLI --provider / --base-url always win; only set the env defaults the user omitted.
  if [[ "$USER_SET_PROVIDER" == "0" ]]; then export MINICLAW_PROVIDER=ollama; fi
  if [[ "$USER_SET_BASE_URL" == "0" ]]; then export MINICLAW_BASE_URL="$OLLAMA_URL"; fi
fi

# --- -telegram: build + start the bot daemon (shares the same engine/sessions)
if [[ "$WITH_TELEGRAM" == "1" ]]; then
  if [[ -z "${TELEGRAM_BOT_TOKEN:-}" && ! -f miniclaw.toml ]]; then
    echo "warning: -telegram set but TELEGRAM_BOT_TOKEN is unset and no miniclaw.toml found;" >&2
    echo "         the bot will exit unless [telegram] is configured." >&2
  fi
  "${COMPOSE[@]}" --profile telegram build telegram-bot
  "${COMPOSE[@]}" --profile telegram up -d telegram-bot
  ENABLED+=("Telegram bot (background)")
fi

# --- -giveAccess: mount a host folder read-write at /workspace ---------------
if [[ -n "$GIVE_ACCESS" ]]; then
  # Resolve relative to the directory the user invoked us from (not ROOT_DIR).
  if ! ACCESS_ABS="$(cd "$INVOKE_DIR" && cd "$GIVE_ACCESS" 2>/dev/null && pwd)"; then
    echo "error: -giveAccess path is not a directory: $GIVE_ACCESS" >&2
    exit 1
  fi
  # Git Bash: hand Docker a native Windows path and stop MSYS from mangling it.
  if command -v cygpath >/dev/null 2>&1; then
    ACCESS_ABS="$(cygpath -w "$ACCESS_ABS")"
    export MSYS_NO_PATHCONV=1
  fi
  RUN_ARGS+=(--volume "${ACCESS_ABS}:/workspace")
  export MINICLAW_WORKSPACE=/workspace
  ENABLED+=("host folder ${ACCESS_ABS} -> /workspace (read-write)")
fi

# --- Build the agent image and hand the terminal to it -----------------------
"${COMPOSE[@]}" build agent

if [[ ${#ENABLED[@]} -gt 0 ]]; then
  echo "[start] enabled:"
  for item in "${ENABLED[@]}"; do echo "  - $item"; done
fi

exec "${COMPOSE[@]}" run --rm ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} agent ${PASS[@]+"${PASS[@]}"}

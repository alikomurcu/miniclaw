#!/usr/bin/env bash
# Build and run miniclaw inside Docker; forwards args to main.py.
# Examples:
#   ./start.sh
#   ./start.sh --provider anthropic --model claude-opus-4-7
#   ./start.sh --task "summarize notes.txt" --yes
# API keys are read from a .env file in the project root, if present.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
COMPOSE_FILE="${ROOT_DIR}/agent-env/compose.yaml"

cd "$ROOT_DIR"

ENV_FILE_ARG=()
if [[ -f .env ]]; then
  ENV_FILE_ARG=(--env-file .env)
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "error: docker is not installed or not on PATH" >&2
  exit 1
fi

docker compose "${ENV_FILE_ARG[@]}" -f "$COMPOSE_FILE" build agent

exec docker compose "${ENV_FILE_ARG[@]}" -f "$COMPOSE_FILE" run --rm agent "$@"

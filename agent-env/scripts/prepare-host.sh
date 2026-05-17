#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mkdir -p "${ROOT_DIR}/config"
mkdir -p "${ROOT_DIR}/main-agent"

if [[ ! -f "${ROOT_DIR}/config/settings.yaml" ]]; then
  cat > "${ROOT_DIR}/config/settings.yaml" <<'YAML'
# Global agent settings.
# This file is intended to be root-writable and world-readable.
# Do not put API keys, tokens, passwords, or private credentials here.

agent:
  name: langgraph-main-agent
  subagent_root: /srv/myagent/subagents
  log_dir: /srv/myagent/logs
YAML
fi

sudo chown root:root "${ROOT_DIR}/config/settings.yaml"
sudo chmod 0644 "${ROOT_DIR}/config/settings.yaml"

echo "Prepared ${ROOT_DIR}/config/settings.yaml as root:root 0644"
ls -l "${ROOT_DIR}/config/settings.yaml"
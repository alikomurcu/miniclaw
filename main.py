"""Entrypoint.

Examples:
    python main.py                                  # mock provider
    python main.py --provider anthropic --model claude-opus-4-7
    python main.py --provider openai    --model gpt-4o-mini
    python main.py --provider ollama    --model llama3.1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from miniclaw.engine import Engine
from miniclaw.llm import LLMConfig, get_llm
from miniclaw.permissions import PermissionGate

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore


CONFIG_PATH = Path("miniclaw.toml")


def load_config(cli_args: argparse.Namespace) -> LLMConfig:
    """CLI > env > miniclaw.toml > defaults."""
    defaults: dict = {}

    if CONFIG_PATH.exists() and tomllib is not None:
        with CONFIG_PATH.open("rb") as f:
            defaults = tomllib.load(f).get("llm", {})

    provider = (
        cli_args.provider
        or os.environ.get("MINICLAW_PROVIDER")
        or defaults.get("provider")
        or "mock"
    )
    model = (
        cli_args.model
        or os.environ.get("MINICLAW_MODEL")
        or defaults.get("model")
    )
    base_url = (
        cli_args.base_url
        or os.environ.get("MINICLAW_BASE_URL")
        or defaults.get("base_url")
    )

    return LLMConfig(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key_env=defaults.get("api_key_env"),
        temperature=float(defaults.get("temperature", 0.0)),
        max_tokens=int(defaults.get("max_tokens", 1024)),
        json_fallback=bool(defaults.get("json_fallback", False)),
    )


def main() -> int:
    p = argparse.ArgumentParser(prog="miniclaw")
    p.add_argument("--provider", help="mock | anthropic | openai | openai_compat | ollama")
    p.add_argument("--model", help="model id (provider-specific)")
    p.add_argument("--base-url", dest="base_url", help="override endpoint (openai_compat/ollama)")
    p.add_argument(
        "--task",
        default="Read notes.txt and summarize it.",
        help="user task to run",
    )
    p.add_argument(
        "--yes",
        action="store_true",
        help="auto-approve every tool call (eval/CI mode — skips the gate)",
    )
    args = p.parse_args()

    config = load_config(args)
    print(f"[miniclaw] provider={config.provider} model={config.model or '<default>'}")

    try:
        llm = get_llm(config)
    except (ImportError, RuntimeError, ValueError) as e:
        print(f"[miniclaw] failed to init LLM: {e}", file=sys.stderr)
        return 2

    gate = PermissionGate(auto_yes=args.yes)
    engine = Engine(llm=llm, gate=gate)
    result = engine.run(args.task)
    print("\n=== RESULT ===")
    print(result.final_answer)
    print(f"({len(result.trace)} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

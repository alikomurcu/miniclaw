#!/usr/bin/env python3
"""run_shell skill: stdin JSON {command, cwd?} -> stdout combined output."""

import json
import subprocess
import sys


def main() -> int:
    try:
        args = json.load(sys.stdin)
    except json.JSONDecodeError as e:
        print(f"invalid json input: {e}", file=sys.stderr)
        return 2

    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        print("missing required arg: command (string)", file=sys.stderr)
        return 2

    cwd = args.get("cwd")

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        print("command timed out after 30s", file=sys.stderr)
        return 1

    if result.stdout:
        sys.stdout.write(result.stdout)
    if result.stderr:
        if result.stdout and not result.stdout.endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.write("[stderr]\n")
        sys.stdout.write(result.stderr)
    if result.returncode != 0:
        sys.stdout.write(f"\n[exit {result.returncode}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

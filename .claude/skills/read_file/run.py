#!/usr/bin/env python3
"""read_file skill: stdin JSON {path} -> stdout file contents."""

import json
import sys


def main() -> int:
    try:
        args = json.load(sys.stdin)
    except json.JSONDecodeError as e:
        print(f"invalid json input: {e}", file=sys.stderr)
        return 2

    path = args.get("path")
    if not isinstance(path, str):
        print("missing required arg: path (string)", file=sys.stderr)
        return 2

    try:
        with open(path, "r", encoding="utf-8") as f:
            sys.stdout.write(f.read())
    except FileNotFoundError:
        print(f"no such file: {path}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"read error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

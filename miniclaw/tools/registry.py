"""Toy in-process tool registry. Replaced by MCP routing in Task 2."""

from typing import Any, Callable


class ToolError(Exception):
    pass


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Callable[..., str]] = {}

    def register(self, name: str, fn: Callable[..., str]) -> None:
        self._tools[name] = fn

    def call(self, name: str, tool_input: dict[str, Any]) -> str:
        if name not in self._tools:
            raise ToolError(f"unknown tool: {name}")
        return self._tools[name](**tool_input)

    def names(self) -> list[str]:
        return list(self._tools)


def _mock_read_file(path: str) -> str:
    # Stand-in until the MCP filesystem skill is wired up.
    fake_fs = {
        "notes.txt": "- buy milk\n- write thesis\n- call mom",
    }
    if path not in fake_fs:
        raise ToolError(f"no such file (mock): {path}")
    return fake_fs[path]


def default_registry() -> ToolRegistry:
    r = ToolRegistry()
    r.register("read_file", _mock_read_file)
    return r

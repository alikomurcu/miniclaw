"""SKILL.md-based tool router.

Discovers file-based skills under a skills directory and exposes them
through a uniform `specs() / call()` interface. Each skill is executed
as a subprocess over stdio — input JSON on stdin, observation on stdout.
This is deliberately MCP-shaped: the same transport real MCP servers
use, without the protocol handshake. Swapping in a true MCP client
(persistent stdio server per skill) is a localized change in `call()`.

Layout:
    .claude/skills/<name>/
        SKILL.md         # YAML frontmatter + markdown body
        run.py (or any script referenced by `command`)

SKILL.md frontmatter schema:
    name:          str            # tool name exposed to the LLM
    description:   str            # short, shown to the model
    input_schema:  dict           # JSON Schema for the tool input
    command:       list[str]      # argv to execute, cwd = skill dir
    side_effect:   bool = false   # read-only vs mutating (used by Task 03)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..llm import ToolSpec


class ToolError(Exception):
    pass


@dataclass
class Skill:
    name: str
    description: str
    input_schema: dict[str, Any]
    command: list[str]
    side_effect: bool
    cwd: Path
    body: str  # markdown instructions (for future system-prompt injection)

    def to_spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
        )


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.DOTALL)


def _parse_skill_md(text: str, source: Path) -> tuple[dict, str]:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        raise ToolError(f"{source}: missing YAML frontmatter (--- markers)")
    try:
        frontmatter = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        raise ToolError(f"{source}: invalid YAML frontmatter: {e}") from e
    return frontmatter, m.group(2).strip()


def _load_skill(skill_md: Path) -> Skill:
    fm, body = _parse_skill_md(skill_md.read_text(encoding="utf-8"), skill_md)

    for key in ("name", "description", "input_schema", "command"):
        if key not in fm:
            raise ToolError(f"{skill_md}: missing required frontmatter key '{key}'")

    command = fm["command"]
    if not (isinstance(command, list) and all(isinstance(x, str) for x in command)):
        raise ToolError(f"{skill_md}: `command` must be a list of strings")

    return Skill(
        name=str(fm["name"]),
        description=str(fm["description"]),
        input_schema=dict(fm["input_schema"]),
        command=list(command),
        side_effect=bool(fm.get("side_effect", False)),
        cwd=skill_md.parent,
        body=body,
    )


class MCPRouter:
    """Discovers SKILL.md files and dispatches tool calls over stdio."""

    def __init__(self, skills_dir: Path | str) -> None:
        self.skills_dir = Path(skills_dir)
        self._skills: dict[str, Skill] = {}

    def discover(self) -> "MCPRouter":
        if not self.skills_dir.exists():
            return self  # no skills yet — engine still works with 0 tools

        for skill_md in sorted(self.skills_dir.glob("*/SKILL.md")):
            skill = _load_skill(skill_md)
            if skill.name in self._skills:
                raise ToolError(
                    f"duplicate skill name '{skill.name}' "
                    f"(in {skill_md} and {self._skills[skill.name].cwd})"
                )
            self._skills[skill.name] = skill
        return self

    def specs(self) -> list[ToolSpec]:
        return [s.to_spec() for s in self._skills.values()]

    def skill(self, name: str) -> Skill:
        if name not in self._skills:
            raise ToolError(f"unknown tool: {name}")
        return self._skills[name]

    def call(self, name: str, tool_input: dict[str, Any]) -> str:
        skill = self.skill(name)
        argv = list(skill.command)
        # Portability: route `python` / `python3` to the current interpreter.
        if argv and argv[0] in ("python", "python3"):
            argv[0] = sys.executable
        # Resolve script-file arguments against the skill's directory so the
        # subprocess still runs in the agent's cwd (user file paths resolve
        # naturally) without losing access to bundled helper scripts.
        resolved = [argv[0]]
        for arg in argv[1:]:
            candidate = skill.cwd / arg
            resolved.append(str(candidate.resolve()) if candidate.exists() else arg)
        argv = resolved

        try:
            proc = subprocess.run(
                argv,
                input=json.dumps(tool_input),
                capture_output=True,
                text=True,
                timeout=60,
            )
        except FileNotFoundError as e:
            raise ToolError(f"{name}: cannot execute {argv[0]!r}: {e}") from e
        except subprocess.TimeoutExpired as e:
            raise ToolError(f"{name}: timed out after {e.timeout}s") from e

        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            raise ToolError(
                f"{name}: exit {proc.returncode}"
                + (f": {stderr}" if stderr else "")
            )
        return proc.stdout

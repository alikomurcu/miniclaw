"""Progressive-disclosure skill discovery.

Skills live in `.miniclaw/skills/*.md`. The system prompt only carries the
short name + description for each one; the body is fetched on demand by
the model via the `load_skill` tool. Same model Claude Code itself uses:
keeps the always-on prompt small and lets the agent pull in detail when
the task actually warrants it.

Skill metadata format (either form works):

    ---
    name: my-skill
    description: One-line summary surfaced to the model.
    ---
    <body...>

or, falling back to filename + first top-level heading:

    # My Skill
    <body...>
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


DEFAULT_SKILLS_DIR = Path(".miniclaw/skills")

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class SkillCard:
    name: str
    description: str
    path: Path


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    fm: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        fm[k.strip()] = v.strip()
    return fm, text[m.end():]


def _card_from_file(path: Path) -> SkillCard:
    text = path.read_text(encoding="utf-8")
    fm, body = _parse_frontmatter(text)
    name = fm.get("name") or path.stem
    description = fm.get("description") or ""
    if not description:
        heading = _HEADING_RE.search(body)
        if heading:
            description = heading.group(1).strip()
    if not description:
        description = "(no description)"
    return SkillCard(name=name, description=description, path=path)


def discover(skills_dir: Path = DEFAULT_SKILLS_DIR) -> list[SkillCard]:
    if not skills_dir.exists():
        return []
    return [_card_from_file(p) for p in sorted(skills_dir.glob("*.md"))]


def load_body(name: str, skills_dir: Path = DEFAULT_SKILLS_DIR) -> str:
    for card in discover(skills_dir):
        if card.name == name:
            return card.path.read_text(encoding="utf-8")
    raise KeyError(f"unknown skill: {name!r}")


def format_index(cards: list[SkillCard]) -> str:
    if not cards:
        return ""
    lines = [f"- {c.name}: {c.description}" for c in cards]
    return "\n".join(lines)

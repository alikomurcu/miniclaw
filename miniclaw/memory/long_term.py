"""Long-term memory: human-readable notes persisted in AGENTS.md.

Distinct from the per-session checkpointer (which stores raw conversation
state). This module manages cross-session, human-curated knowledge:
project facts the agent should remember, user preferences, open questions.

Format: a markdown file with H2-delimited sections. Unknown sections are
preserved verbatim across writes. The agent updates `## Facts` and
`## Open Questions` via the `remember` / `forget` tools (behind the
permission gate). `## Preferences` is human-curated by convention.
"""

from __future__ import annotations

import re
from pathlib import Path


DEFAULT_PATH = Path("AGENTS.md")
DEFAULT_PREAMBLE = (
    "# AGENTS.md\n\n"
    "Cross-session memory for miniclaw agents. The agent reads this at "
    "session start and may append to `## Facts` or `## Open Questions` "
    "via the `remember` tool. `## Preferences` is human-curated.\n"
)
DEFAULT_SECTIONS = ("Facts", "Preferences", "Open Questions")
KNOWN_AGENT_WRITABLE = {"Facts", "Open Questions"}

_HEADING_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


def _ensure_file(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    body = DEFAULT_PREAMBLE + "\n" + "\n".join(
        f"## {s}\n" for s in DEFAULT_SECTIONS
    )
    path.write_text(body, encoding="utf-8")


def load(path: Path = DEFAULT_PATH) -> str:
    """Return the raw file contents, or '' if missing. Used for prompt injection."""
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def parse(path: Path = DEFAULT_PATH) -> tuple[str, dict[str, list[str]]]:
    """Return (preamble, ordered {section_name: body_lines}).

    `preamble` is everything before the first `## ` heading.
    Body lines are kept verbatim (with trailing newline stripped).
    """
    text = load(path)
    if not text:
        return DEFAULT_PREAMBLE, {s: [] for s in DEFAULT_SECTIONS}

    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return text.rstrip() + "\n", {}

    preamble = text[: matches[0].start()].rstrip() + "\n"
    sections: dict[str, list[str]] = {}
    for i, m in enumerate(matches):
        name = m.group(1).strip()
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip("\n")
        lines = body.split("\n") if body else []
        sections[name] = lines
    return preamble, sections


def serialize(preamble: str, sections: dict[str, list[str]]) -> str:
    parts = [preamble.rstrip() + "\n"]
    for name, lines in sections.items():
        parts.append(f"\n## {name}\n")
        body = "\n".join(lines).strip("\n")
        if body:
            parts.append(body + "\n")
    return "".join(parts)


def _write(preamble: str, sections: dict[str, list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize(preamble, sections), encoding="utf-8")


def append_note(
    note: str,
    section: str = "Facts",
    path: Path = DEFAULT_PATH,
) -> str:
    """Append a bullet line to `section`. Creates the section if missing."""
    note = note.strip()
    if not note:
        return "noop: empty note"
    line = note if note.startswith("- ") else f"- {note}"

    _ensure_file(path)
    preamble, sections = parse(path)
    if section not in sections:
        sections[section] = []
    if line in sections[section]:
        return f"noop: already present in '{section}'"
    sections[section].append(line)
    _write(preamble, sections, path)
    return f"ok: appended to '{section}' ({len(sections[section])} entries)"


def forget_matching(
    pattern: str,
    section: str | None = None,
    path: Path = DEFAULT_PATH,
) -> str:
    """Drop lines containing `pattern` (case-insensitive). Limit to `section` if given."""
    if not path.exists():
        return "noop: AGENTS.md does not exist"
    needle = pattern.lower().strip()
    if not needle:
        return "noop: empty pattern"

    preamble, sections = parse(path)
    removed = 0
    for name, lines in sections.items():
        if section is not None and name != section:
            continue
        kept = [ln for ln in lines if needle not in ln.lower()]
        removed += len(lines) - len(kept)
        sections[name] = kept

    if removed == 0:
        return f"noop: no lines matched '{pattern}'"
    _write(preamble, sections, path)
    return f"ok: removed {removed} line(s)"

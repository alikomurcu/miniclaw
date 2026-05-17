"""Trace logging functionality for miniclaw."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TraceWriter:
    """Writes machine-readable execution traces (JSONL format) to disk."""
    
    def __init__(self, session_id: str, traces_dir: str = "traces"):
        self.session_id = session_id
        self.traces_dir = Path(traces_dir)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        
        # We use a timestamped run_id if session_id is generic, else base it on session_id
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{ts}_{session_id}"
        self.log_path = self.traces_dir / f"{self.run_id}.jsonl"

    def log_step(
        self,
        agent_name: str,
        step: int,
        thought: str | None = None,
        tool_name: str | None = None,
        tool_input: dict[str, Any] | None = None,
        observation: str | None = None,
        permission_decision: str | None = None,
        final_answer: str | None = None,
    ) -> None:
        """Write a single step record to the JSONL trace file."""
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "agent_name": agent_name,
            "step": step,
            "thought": thought,
            "tool_name": tool_name,
            "tool_input": tool_input,
            "observation": observation,
            "permission_decision": permission_decision,
            "final_answer": final_answer,
        }
        
        # Remove empty fields for cleaner logs
        record = {k: v for k, v in record.items() if v is not None}
        
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            # We don't want tracing to crash the agent, so just print to stderr
            import sys
            print(f"[warning] failed to write trace log: {e}", file=sys.stderr)

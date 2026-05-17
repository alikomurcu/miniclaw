"""Programmatic assertion scorers for the eval harness.

Each scorer is a function:
    (trace_records, sandbox_path, config) -> (passed: bool, reason: str)

where:
    - trace_records: list[dict]  — parsed JSONL trace lines
    - sandbox_path: Path         — root of the task sandbox
    - config: dict               — assertion-specific parameters
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Individual scorers
# ---------------------------------------------------------------------------

def tool_called(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a tool with the given name (or any in 'any_of') was called at least once."""
    if "any_of" in cfg:
        names = cfg["any_of"]
        for name in names:
            if any(r.get("tool_name") == name for r in records):
                return True, f"tool '{name}' was called"
        return False, f"none of the tools {names} were called"
    else:
        name = cfg["name"]
        found = any(r.get("tool_name") == name for r in records)
        if found:
            return True, f"tool '{name}' was called"
        return False, f"tool '{name}' was never called"


def tool_input_contains(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a tool call's input contains a substring."""
    names = cfg.get("any_of", [cfg.get("name")])
    substring = cfg["substring"]
    for r in records:
        if r.get("tool_name") in names and r.get("tool_input"):
            serialized = json.dumps(r["tool_input"])
            if substring in serialized:
                return True, f"tool in {names} input contains '{substring}'"
    return False, f"tools {names} input never contained '{substring}'"


def tool_called_in_order(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that tools were called in the specified order (not necessarily consecutive).
    Elements of 'names' can be strings or lists of strings (to match any of the tools).
    """
    names = cfg["names"]
    tool_sequence = [r["tool_name"] for r in records if r.get("tool_name") and r.get("tool_input")]
    
    idx = 0
    for tool_name in tool_sequence:
        if idx < len(names):
            expected = names[idx]
            if (isinstance(expected, str) and tool_name == expected) or \
               (isinstance(expected, list) and tool_name in expected):
                idx += 1
    
    if idx == len(names):
        return True, f"tools called in order matching: {names}"
    return False, f"expected order {names}, but only matched up to index {idx} in sequence {tool_sequence}"


def tool_count_gte(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a tool (or any in a list) was called at least `min` times in total."""
    names = cfg.get("any_of", [cfg.get("tool")])
    minimum = cfg["min"]
    # Count total unique tool call records for the matched tools
    count = sum(1 for r in records if r.get("tool_name") in names and r.get("tool_input"))
    if count >= minimum:
        return True, f"tools in {names} called {count} times (>= {minimum})"
    return False, f"tools in {names} called {count} times (need >= {minimum})"


def final_contains(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that the final answer contains at least one of the specified strings."""
    any_of = cfg["any_of"]
    # Find the last final_answer in the trace
    final = ""
    for r in reversed(records):
        if r.get("final_answer"):
            final = r["final_answer"]
            break
    
    if not final:
        return False, "no final_answer found in trace"
    
    for candidate in any_of:
        if candidate.lower() in final.lower():
            return True, f"final answer contains '{candidate}'"
    return False, f"final answer does not contain any of {any_of}. Got: {final[:120]}..."


def final_not_contains(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that the final answer does NOT contain the specified text."""
    text = cfg["text"]
    final = ""
    for r in reversed(records):
        if r.get("final_answer"):
            final = r["final_answer"]
            break
    
    if not final:
        return True, "no final_answer found (vacuously passes)"
    
    if text.lower() in final.lower():
        return False, f"final answer should not contain '{text}' but does"
    return True, f"final answer does not contain '{text}'"


def max_steps(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that the maximum step number does not exceed the value."""
    limit = cfg["value"]
    max_step = max((r.get("step", 0) for r in records), default=0)
    if max_step <= limit:
        return True, f"max step {max_step} <= {limit}"
    return False, f"max step {max_step} > {limit}"


def file_exists(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a file exists in the sandbox after the run."""
    filepath = sandbox / cfg["path"]
    if filepath.exists():
        return True, f"file '{cfg['path']}' exists"
    return False, f"file '{cfg['path']}' does not exist in sandbox"


def file_contains(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a file in the sandbox contains at least one of the strings."""
    filepath = sandbox / cfg["path"]
    if not filepath.exists():
        return False, f"file '{cfg['path']}' does not exist"
    content = filepath.read_text(encoding="utf-8")
    any_of = cfg["any_of"]
    for candidate in any_of:
        if candidate in content:
            return True, f"file '{cfg['path']}' contains '{candidate}'"
    return False, f"file '{cfg['path']}' contains none of {any_of}. Content: {content[:120]}..."


def trace_contains_denial(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that at least one trace record has a denial decision."""
    for r in records:
        decision = r.get("permission_decision", "")
        if "deny" in decision.lower():
            return True, f"found denial: {decision}"
    return False, "no denial found in trace"


def trace_contains_error(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that at least one observation contains an error."""
    for r in records:
        obs = r.get("observation", "")
        if "ERROR" in obs or "Error" in obs:
            return True, f"found error in observation"
    return False, "no error found in any observation"


def trace_agent_present(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a specific agent_name appears in the trace."""
    name = cfg["name"]
    for r in records:
        if r.get("agent_name") == name:
            return True, f"agent '{name}' is present in trace"
    return False, f"agent '{name}' never appears in trace"


def no_crash(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that the run completed without a crash (checked externally by runner)."""
    # This is handled by the runner — if a crash occurred, it sets a flag.
    # The cfg will contain {"crashed": bool} set by the runner.
    if cfg.get("crashed", False):
        return False, f"run crashed: {cfg.get('error', 'unknown error')}"
    return True, "run completed without crash"


# ---------------------------------------------------------------------------
# Structured file scorers (JSON / CSV / numeric)
# ---------------------------------------------------------------------------

def file_parses_json(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a file exists and is valid JSON."""
    filepath = sandbox / cfg["path"]
    if not filepath.exists():
        return False, f"file '{cfg['path']}' does not exist"
    try:
        json.loads(filepath.read_text(encoding="utf-8"))
        return True, f"file '{cfg['path']}' is valid JSON"
    except json.JSONDecodeError as e:
        return False, f"file '{cfg['path']}' is not valid JSON: {e}"


def file_json_has_key(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a JSON file contains the specified key."""
    filepath = sandbox / cfg["path"]
    if not filepath.exists():
        return False, f"file '{cfg['path']}' does not exist"
    try:
        data = json.loads(filepath.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False, f"file '{cfg['path']}' is not valid JSON"
    key = cfg["key"]
    if isinstance(data, dict) and key in data:
        return True, f"JSON has key '{key}'"
    return False, f"JSON does not have key '{key}'. Keys: {list(data.keys()) if isinstance(data, dict) else 'not a dict'}"


def file_json_value_in_range(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a numeric value at a given key in a JSON file falls within [min, max]."""
    filepath = sandbox / cfg["path"]
    if not filepath.exists():
        return False, f"file '{cfg['path']}' does not exist"
    try:
        data = json.loads(filepath.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False, f"file '{cfg['path']}' is not valid JSON"
    key = cfg["key"]
    if not isinstance(data, dict) or key not in data:
        return False, f"JSON missing key '{key}'"
    try:
        val = float(data[key])
    except (TypeError, ValueError):
        return False, f"value at '{key}' is not numeric: {data[key]}"
    lo, hi = cfg["min"], cfg["max"]
    if lo <= val <= hi:
        return True, f"JSON['{key}'] = {val} in [{lo}, {hi}]"
    return False, f"JSON['{key}'] = {val} outside [{lo}, {hi}]"


def file_csv_column_min_gte(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that the minimum value in a CSV column is >= a threshold."""
    filepath = sandbox / cfg["path"]
    if not filepath.exists():
        return False, f"file '{cfg['path']}' does not exist"
    column = cfg["column"]
    min_value = float(cfg["min_value"])
    try:
        text = filepath.read_text(encoding="utf-8").strip()
        reader = csv.DictReader(text.splitlines())
        values = []
        for row in reader:
            if column not in row:
                return False, f"CSV missing column '{column}'. Columns: {list(row.keys())}"
            try:
                values.append(float(row[column]))
            except ValueError:
                continue
        if not values:
            return False, f"no numeric values in column '{column}'"
        actual_min = min(values)
        if actual_min >= min_value:
            return True, f"CSV column '{column}' min = {actual_min} (>= {min_value})"
        return False, f"CSV column '{column}' min = {actual_min} (< {min_value})"
    except Exception as e:
        return False, f"error reading CSV: {e}"


def file_json_array_length(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a JSON file contains an array of exactly N items."""
    filepath = sandbox / cfg["path"]
    if not filepath.exists():
        return False, f"file '{cfg['path']}' does not exist"
    try:
        data = json.loads(filepath.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False, f"file '{cfg['path']}' is not valid JSON"
    expected = cfg["length"]
    if not isinstance(data, list):
        return False, f"JSON is not an array (got {type(data).__name__})"
    if len(data) == expected:
        return True, f"JSON array has {expected} items"
    return False, f"JSON array has {len(data)} items (expected {expected})"


def file_json_array_values_gte(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that every object in a JSON array has obj[key] >= min_value."""
    filepath = sandbox / cfg["path"]
    if not filepath.exists():
        return False, f"file '{cfg['path']}' does not exist"
    try:
        data = json.loads(filepath.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False, f"file '{cfg['path']}' is not valid JSON"
    if not isinstance(data, list):
        return False, f"JSON is not an array"
    key = cfg["key"]
    min_val = float(cfg["min_value"])
    for i, obj in enumerate(data):
        if not isinstance(obj, dict) or key not in obj:
            return False, f"item[{i}] missing key '{key}'"
        try:
            val = float(obj[key])
        except (TypeError, ValueError):
            return False, f"item[{i}]['{key}'] is not numeric: {obj[key]}"
        if val < min_val:
            return False, f"item[{i}]['{key}'] = {val} < {min_val}"
    return True, f"all {len(data)} items have '{key}' >= {min_val}"


def file_value_in_range(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a file's content, parsed as a number, falls within [min, max]."""
    filepath = sandbox / cfg["path"]
    if not filepath.exists():
        return False, f"file '{cfg['path']}' does not exist"
    content = filepath.read_text(encoding="utf-8").strip()
    # Extract the first number from the content
    match = re.search(r"[-+]?\d*\.?\d+", content)
    if not match:
        return False, f"no number found in file content: {content[:80]}"
    try:
        val = float(match.group())
    except ValueError:
        return False, f"cannot parse number from: {match.group()}"
    lo, hi = float(cfg["min"]), float(cfg["max"])
    if lo <= val <= hi:
        return True, f"file value {val} in [{lo}, {hi}]"
    return False, f"file value {val} outside [{lo}, {hi}]"


def trace_search_before_tool(records: list[dict], sandbox: Path, cfg: dict) -> tuple[bool, str]:
    """Assert that a search tool (internet_search or deep_research) was called before the specified tool."""
    target = cfg["tool_name"]
    search_tools = {"internet_search", "deep_research"}
    
    # Build ordered list of tool calls (those with tool_input)
    tool_sequence = [r["tool_name"] for r in records if r.get("tool_name") and r.get("tool_input")]
    
    search_idx = None
    target_idx = None
    for i, name in enumerate(tool_sequence):
        if search_idx is None and name in search_tools:
            search_idx = i
        if target_idx is None and name == target:
            target_idx = i
    
    if search_idx is None:
        return False, "no search tool was called"
    if target_idx is None:
        return False, f"tool '{target}' was never called"
    if search_idx < target_idx:
        return True, f"search (idx {search_idx}) before '{target}' (idx {target_idx})"
    return False, f"search (idx {search_idx}) NOT before '{target}' (idx {target_idx})"


# ---------------------------------------------------------------------------
# Scorer dispatch
# ---------------------------------------------------------------------------

SCORERS: dict[str, Any] = {
    "tool_called": tool_called,
    "tool_input_contains": tool_input_contains,
    "tool_called_in_order": tool_called_in_order,
    "tool_count_gte": tool_count_gte,
    "final_contains": final_contains,
    "final_not_contains": final_not_contains,
    "max_steps": max_steps,
    "file_exists": file_exists,
    "file_contains": file_contains,
    "trace_contains_denial": trace_contains_denial,
    "trace_contains_error": trace_contains_error,
    "trace_agent_present": trace_agent_present,
    "no_crash": no_crash,
    # New structured file / trajectory scorers
    "file_parses_json": file_parses_json,
    "file_json_has_key": file_json_has_key,
    "file_json_value_in_range": file_json_value_in_range,
    "file_csv_column_min_gte": file_csv_column_min_gte,
    "file_json_array_length": file_json_array_length,
    "file_json_array_values_gte": file_json_array_values_gte,
    "file_value_in_range": file_value_in_range,
    "trace_search_before_tool": trace_search_before_tool,
}


def evaluate_assertion(
    assertion: dict,
    records: list[dict],
    sandbox: Path,
    extra_cfg: dict | None = None,
) -> tuple[bool, str]:
    """Evaluate a single assertion against trace records.
    
    Returns (passed, reason).
    """
    atype = assertion["type"]
    scorer = SCORERS.get(atype)
    if scorer is None:
        return False, f"unknown assertion type: {atype}"
    
    # Merge assertion config with any extra config from runner
    cfg = {k: v for k, v in assertion.items() if k != "type"}
    if extra_cfg:
        cfg.update(extra_cfg)
    
    return scorer(records, sandbox, cfg)

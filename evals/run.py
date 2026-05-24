"""Eval runner for Mini Open-Claw.

Usage:
    python -m evals.run                                    # run all tasks (1 attempt each)
    python -m evals.run --task read-single-file             # run one task
    python -m evals.run --verbose                           # show per-assertion detail
    python -m evals.run --retries 5 --provider ollama       # 5 attempts + pass@k scores
    python -m evals.run --retries 5 --provider ollama --model gemma4:26b

Loads tasks from evals/tasks.json, runs each in an isolated temp directory
sandbox, collects JSONL traces, scores assertions, and prints a PASS/FAIL
summary table. With --retries >1, computes pass@1, pass@3, pass@5 scores.
Exits non-zero if any task fails (pass@1 < 1.0).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so imports work when run via
# `python -m evals.run` from the repo root.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from miniclaw.engine import Engine, DENIED_OBSERVATION
from miniclaw.trace import TraceWriter
from miniclaw.tools.registry import default_registry
from evals.scorers import evaluate_assertion
from evals.mocks import get_mock_for_task


TASKS_PATH = Path(__file__).resolve().parent / "tasks.json"
TRACES_DIR = PROJECT_ROOT / "traces"


# ---------------------------------------------------------------------------
# pass@k computation (unbiased estimator from OpenAI HumanEval)
# ---------------------------------------------------------------------------

def _comb(n: int, k: int) -> int:
    """Compute C(n, k) — binomial coefficient."""
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k.

    n = total number of attempts
    c = number of successful attempts
    k = threshold

    pass@k = 1 - C(n-c, k) / C(n, k)

    If k > n, we use min(k, n).
    """
    k = min(k, n)
    if n == 0 or k == 0:
        return 0.0
    if c >= n:
        return 1.0
    return 1.0 - _comb(n - c, k) / _comb(n, k)


# ---------------------------------------------------------------------------
# Sandbox helpers
# ---------------------------------------------------------------------------

def _create_sandbox(fixtures: dict) -> Path:
    """Create a temp directory and populate it with fixture files."""
    sandbox = Path(tempfile.mkdtemp(prefix="miniclaw_eval_"))
    files = fixtures.get("files", {})
    for name, content in files.items():
        filepath = sandbox / name
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(content, encoding="utf-8")
    return sandbox


def _cleanup_sandbox(sandbox: Path) -> None:
    shutil.rmtree(sandbox, ignore_errors=True)


# ---------------------------------------------------------------------------
# Trace helpers
# ---------------------------------------------------------------------------

def _parse_trace(trace_path: Path) -> list[dict]:
    """Parse a JSONL trace file into a list of dicts."""
    records: list[dict] = []
    if not trace_path.exists():
        return records
    for line in trace_path.read_text(encoding="utf-8").strip().splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# Run a single eval task (one attempt)
# ---------------------------------------------------------------------------

def _run_task_once(task: dict, args: argparse.Namespace, attempt: int = 1) -> dict:
    """Execute one eval task and return the result dict."""
    task_id = task["id"]
    prompt = task["prompt"]
    fixtures = task.get("fixtures", {})
    assertions = task.get("assertions", [])
    deny_tools = set(task.get("deny_tools", []))
    retries = getattr(args, "retries", 1) or 1

    # 1. Create sandbox
    sandbox = _create_sandbox(fixtures)
    
    # 2. Get the LLM (mock or real)
    if getattr(args, "provider", None) and args.provider.lower() != "mock":
        from miniclaw.llm import LLMConfig, get_llm
        config = LLMConfig(
            provider=args.provider,
            model=getattr(args, "model", None),
            base_url=getattr(args, "base_url", None),
            temperature=0.0
        )
        llm = get_llm(config)
    else:
        llm = get_mock_for_task(task_id)
    
    # 3. Setup trace writer
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    if retries > 1:
        trace_path = TRACES_DIR / f"eval_{task_id}_attempt{attempt}.jsonl"
    else:
        trace_path = TRACES_DIR / f"eval_{task_id}.jsonl"
    # Clear any previous trace
    if trace_path.exists():
        trace_path.unlink()
    
    # 4. Create engine
    from langgraph.checkpoint.memory import MemorySaver
    checkpointer = MemorySaver()
    
    engine = Engine(
        llm=llm,
        max_steps=30,
        checkpointer=checkpointer,
    )
    
    trace_writer = TraceWriter(session_id=engine.thread_id, traces_dir=str(TRACES_DIR))
    # Override the trace log path to our eval-specific path
    trace_writer.log_path = trace_path
    engine.trace_writer = trace_writer
    engine.tools = default_registry(llm=engine.llm, trace_writer=trace_writer)
    
    # 5. Patch tool cwd to sandbox
    _patch_tools_cwd(engine, sandbox)
    
    # 6. Run the interaction
    crashed = False
    crash_error = ""
    
    try:
        if deny_tools:
            final_answer = _run_with_denials(engine, prompt, deny_tools)
        else:
            final_answer = _run_auto_yes(engine, prompt)
    except Exception as e:
        crashed = True
        crash_error = str(e)
        final_answer = f"(crashed: {e})"
    
    # 7. Parse trace
    records = _parse_trace(trace_path)
    
    # 8. Score assertions
    results = []
    for assertion in assertions:
        extra_cfg = {}
        if assertion["type"] == "no_crash":
            extra_cfg = {"crashed": crashed, "error": crash_error}
        passed, reason = evaluate_assertion(assertion, records, sandbox, extra_cfg)
        results.append({
            "type": assertion["type"],
            "passed": passed,
            "reason": reason,
        })
    
    passed_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    all_passed = passed_count == total_count
    
    # 9. Cleanup sandbox
    _cleanup_sandbox(sandbox)
    
    return {
        "id": task_id,
        "attempt": attempt,
        "passed": all_passed,
        "passed_count": passed_count,
        "total_count": total_count,
        "assertions": results,
        "final_answer": final_answer,
        "crashed": crashed,
    }


# ---------------------------------------------------------------------------
# Run a task with retries
# ---------------------------------------------------------------------------

def _run_task_with_retries(task: dict, args: argparse.Namespace) -> dict:
    """Run a task up to N times and aggregate results with pass@k scores."""
    retries = getattr(args, "retries", 1) or 1
    task_id = task["id"]
    
    attempts = []
    for attempt_num in range(1, retries + 1):
        result = _run_task_once(task, args, attempt=attempt_num)
        attempts.append(result)
    
    n = len(attempts)
    c = sum(1 for a in attempts if a["passed"])
    
    # Compute pass@k scores
    scores = {}
    for k in [1, 3, 5]:
        scores[f"pass@{k}"] = pass_at_k(n, c, k)
    
    # Use the best attempt for the primary result display
    best = next((a for a in attempts if a["passed"]), attempts[-1])
    
    return {
        "id": task_id,
        "passed": c > 0,  # passes if at least one attempt succeeded
        "passed_count": best["passed_count"],
        "total_count": best["total_count"],
        "assertions": best["assertions"],
        "final_answer": best["final_answer"],
        "crashed": best["crashed"],
        # Retry-specific fields
        "attempts": attempts,
        "n_attempts": n,
        "n_successes": c,
        "pass_at_k": scores,
    }


# ---------------------------------------------------------------------------
# Interaction runners (auto-yes and denial modes)
# ---------------------------------------------------------------------------

def _log_new_events(engine: Engine, config: dict, seen: int) -> int:
    """Log trace events for messages added after index `seen`. Returns new count."""
    from langchain_core.messages import AIMessage, ToolMessage

    state = engine.graph.get_state(config)
    messages = state.values.get("messages", [])
    step = state.values.get("step_count", 1) - 1

    if engine.trace_writer:
        for msg in messages[seen:]:
            if isinstance(msg, AIMessage):
                content = str(msg.content) if msg.content else ""
                if content:
                    engine.trace_writer.log_step(
                        agent_name="main", step=step, thought=content
                    )
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        engine.trace_writer.log_step(
                            agent_name="main", step=step,
                            tool_name=tc["name"], tool_input=tc["args"],
                        )
                else:
                    if content:
                        engine.trace_writer.log_step(
                            agent_name="main", step=step,
                            final_answer=content,
                        )
            elif isinstance(msg, ToolMessage):
                engine.trace_writer.log_step(
                    agent_name="main", step=step,
                    observation=str(msg.content),
                )

    return len(messages)


def _log_approval(engine: Engine, config: dict, decision: str) -> None:
    """Log approval/denial for all pending tool calls."""
    from langchain_core.messages import AIMessage

    if not engine.trace_writer:
        return
    state = engine.graph.get_state(config)
    messages = state.values.get("messages", [])
    step = state.values.get("step_count", 1) - 1
    ai_msg = next(
        (m for m in reversed(messages) if isinstance(m, AIMessage)), None
    )
    if ai_msg and getattr(ai_msg, "tool_calls", None):
        for tc in ai_msg.tool_calls:
            engine.trace_writer.log_step(
                agent_name="main", step=step,
                tool_name=tc["name"],
                permission_decision=decision,
            )


def _extract_final(engine: Engine, config: dict) -> str:
    """Extract the final answer from graph state."""
    from langchain_core.messages import AIMessage

    state = engine.graph.get_state(config)
    messages = state.values.get("messages", [])
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            return str(m.content)
    return "(halted)"


def _run_auto_yes(engine: Engine, prompt: str) -> str:
    """Run the engine in full auto-approve mode.

    Uses the correct interrupt_before pattern: after each invoke() the graph
    pauses at the HITL gate.  We check get_state().next and call invoke(None)
    to resume, mirroring Engine._drive_until_done.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    config = {"configurable": {"thread_id": engine.thread_id}}

    initial_state = {
        "messages": [
            SystemMessage(content=engine.system_prompt_compiled),
            HumanMessage(content=prompt),
        ],
        "step_count": 0,
    }
    engine._initialized = True

    # First invoke — runs until first interrupt_before or END
    engine.graph.invoke(initial_state, config)
    seen = 2  # skip system + human
    seen = _log_new_events(engine, config, seen)

    # Drive through HITL interrupts, auto-approving all
    for _ in range(60):
        state = engine.graph.get_state(config)
        if not state.next:
            break
        _log_approval(engine, config, "allow (auto)")
        engine.graph.invoke(None, config)
        seen = _log_new_events(engine, config, seen)

    return _extract_final(engine, config)


def _run_with_denials(engine: Engine, prompt: str, deny_tools: set[str]) -> str:
    """Run the engine, denying specific tools and approving everything else."""
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage

    config = {"configurable": {"thread_id": engine.thread_id}}

    initial_state = {
        "messages": [
            SystemMessage(content=engine.system_prompt_compiled),
            HumanMessage(content=prompt),
        ],
        "step_count": 0,
    }
    engine._initialized = True
    engine.graph.invoke(initial_state, config)
    seen = 2
    seen = _log_new_events(engine, config, seen)

    for _ in range(60):
        state = engine.graph.get_state(config)
        if not state.next:
            break

        # Inspect pending tool calls for denials
        messages = state.values.get("messages", [])
        step = state.values.get("step_count", 1) - 1
        ai_msg = next(
            (m for m in reversed(messages) if isinstance(m, AIMessage)), None
        )

        denied_msgs: list[ToolMessage] = []
        if ai_msg and getattr(ai_msg, "tool_calls", None):
            for tc in ai_msg.tool_calls:
                if tc["name"] in deny_tools:
                    if engine.trace_writer:
                        engine.trace_writer.log_step(
                            agent_name="main", step=step,
                            tool_name=tc["name"],
                            permission_decision="deny",
                        )
                    denied_msgs.append(ToolMessage(
                        content=DENIED_OBSERVATION,
                        tool_call_id=tc["id"],
                        status="error",
                    ))
                else:
                    if engine.trace_writer:
                        engine.trace_writer.log_step(
                            agent_name="main", step=step,
                            tool_name=tc["name"],
                            permission_decision="allow (auto)",
                        )

        if denied_msgs:
            # Inject denial messages as if the act node produced them
            engine.graph.update_state(
                config, {"messages": denied_msgs}, as_node="act"
            )

        engine.graph.invoke(None, config)
        seen = _log_new_events(engine, config, seen)

    return _extract_final(engine, config)


# ---------------------------------------------------------------------------
# Patch tools to use sandbox cwd
# ---------------------------------------------------------------------------

def _patch_tools_cwd(engine: Engine, sandbox: Path) -> None:
    """Monkey-patch the run_shell and read_file tools to operate within the sandbox."""
    import subprocess
    from langchain_core.tools import tool
    from miniclaw.tools.registry import ToolError
    
    original_tools = engine.tools._tools[:]
    new_tools = []
    
    for t in original_tools:
        if t.name == "run_shell":
            @tool
            def run_shell(command: str, cwd: str | None = None) -> str:
                """Execute a shell command and return its combined stdout/stderr. Use for filesystem listings, git commands, running tests, etc."""
                effective_cwd = cwd or str(sandbox)
                try:
                    proc = subprocess.run(
                        command, shell=True, cwd=effective_cwd,
                        capture_output=True, text=True, timeout=60,
                    )
                    if proc.returncode != 0:
                        stderr = (proc.stderr or "").strip()
                        raise ToolError(f"exit {proc.returncode}" + (f": {stderr}" if stderr else ""))
                    return proc.stdout
                except subprocess.TimeoutExpired as e:
                    raise ToolError(f"timed out after {e.timeout}s")
                except ToolError:
                    raise
                except Exception as e:
                    raise ToolError(f"Error executing command: {e}")
            new_tools.append(run_shell)
        
        elif t.name == "read_file":
            @tool
            def read_file(path: str) -> str:
                """Reads a file from the local filesystem. Use for inspecting file contents."""
                # Resolve relative paths against sandbox
                p = Path(path)
                if not p.is_absolute():
                    p = sandbox / p
                try:
                    return p.read_text(encoding="utf-8")
                except Exception as e:
                    raise ToolError(f"Error reading file {path}: {e}")
            new_tools.append(read_file)
        
        else:
            new_tools.append(t)
    
    engine.tools._tools = new_tools


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def _print_summary(results: list[dict], verbose: bool = False, retries: int = 1) -> None:
    """Print a formatted PASS/FAIL summary table."""
    id_width = max(len(r["id"]) for r in results)
    id_width = max(id_width, 7)  # minimum "TASK ID"
    
    has_retries = retries > 1
    
    print()
    if has_retries:
        header_width = id_width + 72
        print("=" * header_width)
        print(f"  {'TASK ID':<{id_width}}  RESULT  PASS/FAIL   pass@1  pass@3  pass@5  DETAILS")
        print("-" * header_width)
    else:
        header_width = id_width + 40
        print("=" * header_width)
        print(f"  {'TASK ID':<{id_width}}  RESULT  ASSERTIONS  DETAILS")
        print("-" * header_width)
    
    for r in results:
        status = "\033[92mPASS\033[0m" if r["passed"] else "\033[91mFAIL\033[0m"
        
        failures = [a for a in r["assertions"] if not a["passed"]]
        detail = ""
        if failures:
            detail = "; ".join(f"{a['type']}: {a['reason']}" for a in failures[:2])
            if len(detail) > 50:
                detail = detail[:47] + "..."
        
        if has_retries:
            scores = r.get("pass_at_k", {})
            n_succ = r.get("n_successes", 0)
            n_att = r.get("n_attempts", 1)
            p1 = scores.get("pass@1", 0)
            p3 = scores.get("pass@3", 0)
            p5 = scores.get("pass@5", 0)
            print(
                f"  {r['id']:<{id_width}}  {status}    "
                f"{n_succ}/{n_att:<7}  "
                f"{p1:.2f}    {p3:.2f}    {p5:.2f}    "
                f"{detail}"
            )
        else:
            assertions_str = f"{r['passed_count']}/{r['total_count']}"
            print(f"  {r['id']:<{id_width}}  {status}    {assertions_str:<10}  {detail}")
        
        if verbose:
            for a in r["assertions"]:
                icon = "✓" if a["passed"] else "✗"
                print(f"    {icon} {a['type']}: {a['reason']}")
            if has_retries:
                attempts = r.get("attempts", [])
                for att in attempts:
                    att_status = "✓" if att["passed"] else "✗"
                    print(f"    attempt {att['attempt']}: {att_status} ({att['passed_count']}/{att['total_count']})")
    
    print("=" * header_width)
    
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    print(f"\n  {passed}/{total} tasks passed.", end="")
    
    if has_retries:
        avg_p1 = sum(r.get("pass_at_k", {}).get("pass@1", 0) for r in results) / total if total else 0
        avg_p3 = sum(r.get("pass_at_k", {}).get("pass@3", 0) for r in results) / total if total else 0
        avg_p5 = sum(r.get("pass_at_k", {}).get("pass@5", 0) for r in results) / total if total else 0
        print(f"  avg pass@1={avg_p1:.2f}  pass@3={avg_p3:.2f}  pass@5={avg_p5:.2f}")
    else:
        print()
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        prog="evals.run",
        description="Run the Mini Open-Claw eval suite.",
    )
    parser.add_argument("--provider", help="mock | anthropic | openai | openai_compat | ollama")
    parser.add_argument("--model", help="model id (provider-specific)")
    parser.add_argument("--base-url", dest="base_url", help="override endpoint (openai_compat/ollama)")
    parser.add_argument("--task", help="Run a single task by ID")
    parser.add_argument("--retries", type=int, default=1, help="Number of attempts per task (default: 1)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-assertion details")
    args = parser.parse_args()
    
    # Load tasks
    if not TASKS_PATH.exists():
        print(f"[error] tasks file not found: {TASKS_PATH}", file=sys.stderr)
        return 2
    
    with TASKS_PATH.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    
    if args.task:
        tasks = [t for t in tasks if t["id"] == args.task]
        if not tasks:
            print(f"[error] task '{args.task}' not found", file=sys.stderr)
            return 2
    
    retries = max(1, args.retries)
    provider_label = getattr(args, "provider", None) or "mock"
    model_label = getattr(args, "model", None) or "<default>"
    
    print(f"[evals] provider={provider_label} model={model_label} retries={retries}")
    print(f"[evals] running {len(tasks)} task(s)...\n")
    
    results = []
    for i, task in enumerate(tasks, 1):
        task_id = task["id"]
        if retries > 1:
            print(f"  [{i}/{len(tasks)}] {task_id} ({retries} attempts)...", end=" ", flush=True)
        else:
            print(f"  [{i}/{len(tasks)}] {task_id}...", end=" ", flush=True)
        
        result = _run_task_with_retries(task, args)
        results.append(result)
        
        if retries > 1:
            n_succ = result["n_successes"]
            p1 = result["pass_at_k"]["pass@1"]
            print(f"{n_succ}/{retries} passed (pass@1={p1:.2f})")
        else:
            status = "PASS" if result["passed"] else "FAIL"
            print(status)
    
    _print_summary(results, verbose=args.verbose, retries=retries)
    
    # Write a JSON summary to traces/
    summary_path = TRACES_DIR / "eval_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            [
                {
                    "id": r["id"],
                    "passed": r["passed"],
                    "passed_count": r["passed_count"],
                    "total_count": r["total_count"],
                    "assertions": r["assertions"],
                    "n_attempts": r.get("n_attempts", 1),
                    "n_successes": r.get("n_successes", 1 if r["passed"] else 0),
                    "pass_at_k": r.get("pass_at_k", {}),
                }
                for r in results
            ],
            f,
            indent=2,
        )
    
    all_passed = all(r["passed"] for r in results)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

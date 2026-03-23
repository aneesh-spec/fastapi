#!/usr/bin/env python3
"""
Generate a task JSON by running a prompt through Claude Code in headless mode,
capturing streaming-JSON traces, then writing the final task record.

Usage:
    python generate_task.py \
        --task-id privrepo-001 \
        --task-type private_repo_complex \
        --story "Billing team reports EU VAT is not applied for some B2B invoices." \
        --prompt "Fix VAT calculation for EU B2B invoices when customer has a valid VAT ID." \
        --repo-name billing-service \
        --base-commit 8f12c3a \
        --language-stack python postgres \
        --model claude-sonnet-4-6 \
        --temperature 0.2 \
        --allowed-tools "Bash,Read,Edit,Write,Glob,Grep" \
        --output task.json

The script:
  1. Runs `claude -p <prompt> --output-format stream-json` and collects all events.
  2. Extracts tool use events into a "traces" list.
  3. Writes a skeleton task JSON (ground_truth left as a TODO placeholder).
"""

import argparse
import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------------------------
# Stream-JSON event helpers
# ---------------------------------------------------------------------------

def _tool_name_from_event(event: dict) -> str | None:
    """Return the tool name if this is an assistant tool-use message."""
    if event.get("type") != "assistant":
        return None
    for block in event.get("message", {}).get("content", []):
        if block.get("type") == "tool_use":
            return block.get("name")
    return None


def _extract_traces(raw_events: list[dict]) -> list[dict]:
    """
    Walk the stream-JSON events and build a flat list of tool invocations.

    Each entry has:
      type        – always "tool"
      name        – tool name (Bash, Read, Edit, …)
      input       – first meaningful string from the tool input dict
      output_summary – truncated stdout / content from the matching tool_result
    """
    # Build a lookup: tool_use_id -> tool_use block
    tool_uses: dict[str, dict] = {}
    for event in raw_events:
        if event.get("type") == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    tool_uses[block["id"]] = block

    # Build a lookup: tool_use_id -> tool_result content
    tool_results: dict[str, str] = {}
    for event in raw_events:
        if event.get("type") == "user":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_result":
                    tid = block.get("tool_use_id", "")
                    # content may be a string or a list of blocks
                    content = block.get("content", "")
                    if isinstance(content, list):
                        content = " ".join(
                            b.get("text", "") for b in content if b.get("type") == "text"
                        )
                    tool_results[tid] = str(content).strip()

    traces = []
    seen_ids: set[str] = set()
    for tu_id, block in tool_uses.items():
        if tu_id in seen_ids:
            continue
        seen_ids.add(tu_id)

        name = block.get("name", "unknown")
        inp = block.get("input", {})

        # Summarise input: prefer "command", "file_path", "pattern", else first value
        input_str = (
            inp.get("command")
            or inp.get("file_path")
            or inp.get("pattern")
            or (next(iter(inp.values()), "") if inp else "")
        )
        input_str = str(input_str).strip()

        raw_output = tool_results.get(tu_id, "")
        # Truncate long outputs to a one-line summary
        first_line = raw_output.split("\n")[0][:120]
        output_summary = first_line if first_line else "(no output)"

        traces.append({
            "type": "tool",
            "name": name,
            "input": input_str,
            "output_summary": output_summary,
        })

    return traces


def _result_from_events(raw_events: list[dict]) -> dict:
    """Return the final result event (type == 'result'), or empty dict."""
    for event in reversed(raw_events):
        if event.get("type") == "result":
            return event
    return {}


# ---------------------------------------------------------------------------
# Run Claude Code
# ---------------------------------------------------------------------------

def run_claude(
    prompt: str,
    model: str,
    allowed_tools: str,
    max_turns: int,
    cwd: str | None,
) -> list[dict]:
    """
    Invoke `claude -p <prompt> --output-format stream-json` and return all
    parsed JSON events.
    """
    cmd = [
        "claude",
        "-p", prompt,
        "--output-format", "stream-json",
        "--verbose",
        "--model", model,
        "--max-turns", str(max_turns),
    ]
    if allowed_tools:
        cmd += ["--allowedTools", allowed_tools]

    print(f"[run] {' '.join(cmd[:6])} ...", file=sys.stderr)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
    )

    events: list[dict] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
            events.append(event)
            # Live progress hint
            etype = event.get("type", "")
            if etype == "assistant":
                for block in event.get("message", {}).get("content", []):
                    if block.get("type") == "tool_use":
                        print(
                            f"  [tool] {block['name']}  ←  {str(block.get('input',{}))[:80]}",
                            file=sys.stderr,
                        )
            elif etype == "result":
                print(
                    f"  [done] {event.get('subtype')} | "
                    f"cost=${event.get('total_cost_usd', 0):.4f}",
                    file=sys.stderr,
                )
        except json.JSONDecodeError:
            print(f"  [warn] non-JSON line: {line[:80]}", file=sys.stderr)

    proc.wait()
    stderr_out = proc.stderr.read()
    if proc.returncode != 0:
        print(f"[warn] claude exited {proc.returncode}: {stderr_out[:200]}", file=sys.stderr)

    return events


# ---------------------------------------------------------------------------
# Build task JSON
# ---------------------------------------------------------------------------

def build_task(
    task_id: str,
    task_type: str,
    story: str,
    prompt: str,
    repo_name: str,
    base_commit: str,
    language_stack: list[str],
    setup_container: str,
    setup_commands: list[str],
    model: str,
    temperature: float,
    raw_events: list[dict],
    trace_id: str,
    patch_ref: str,
    auto_eval_checks: list[dict],
) -> dict:
    result_event = _result_from_events(raw_events)
    tool_traces = _extract_traces(raw_events)

    # Infer auto_eval results from the final result event
    is_success = result_event.get("subtype") == "success" and not result_event.get("is_error")
    eval_result = {c["name"]: ("pass" if is_success else "fail") for c in auto_eval_checks}

    return {
        "task_id": task_id,
        "task_type": task_type,
        "work_for_pay_story": story,
        "prompt": prompt,
        "environment": {
            "repo_source": "private_git",
            "repo_snapshot": {
                "repo_name": repo_name,
                "base_commit": base_commit,
                "language_stack": language_stack,
            },
            "setup": {
                "container": setup_container,
                "commands": setup_commands,
            },
        },
        "traces": [
            {
                "trace_id": trace_id,
                "agent": {
                    "harness": "claude_code",
                    "model": model,
                    "temperature": temperature,
                },
                "events": tool_traces,
                "final_result": result_event.get("result", ""),
                "duration_ms": result_event.get("duration_ms"),
                "total_cost_usd": result_event.get("total_cost_usd"),
                "session_id": result_event.get("session_id"),
                "final_patch_ref": patch_ref,
            }
        ],
        "auto_eval": {
            "checks": auto_eval_checks,
            "result": eval_result,
        },
        "ground_truth": {
            "type": "gold_patch",
            "source": "TODO: set after you create the ground-truth patch",
            "gold_commit": "TODO",
            "gold_patch_ref": f"ground_truth/{task_id}-gold.diff",
        },
        "_meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "raw_events_count": len(raw_events),
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a prompt through Claude Code and capture a task JSON with traces."
    )
    p.add_argument("--task-id", default=f"task-{uuid.uuid4().hex[:8]}")
    p.add_argument("--task-type", default="private_repo_complex")
    p.add_argument("--story", required=True, help="work_for_pay_story text")
    p.add_argument("--prompt", required=True, help="Prompt sent to Claude Code")
    p.add_argument("--repo-name", default="unknown-repo")
    p.add_argument("--base-commit", default="HEAD")
    p.add_argument(
        "--language-stack", nargs="+", default=["python"],
        metavar="LANG", help="e.g. python postgres"
    )
    p.add_argument("--setup-container", default="docker")
    p.add_argument(
        "--setup-commands", nargs="+",
        default=["pip install -r requirements.txt", "pytest -q"],
        metavar="CMD",
    )
    p.add_argument("--model", default="claude-sonnet-4-6")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument(
        "--allowed-tools",
        default="Bash,Read,Edit,Write,Glob,Grep",
        help="Comma-separated list of tools Claude may use",
    )
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--cwd", default=None, help="Working directory for claude (default: current)")
    p.add_argument(
        "--auto-eval-checks", default="pytest -q,ruff check .",
        help="Comma-separated 'name:command' pairs OR plain commands",
    )
    p.add_argument("--output", default="task.json", help="Output JSON file path")
    p.add_argument(
        "--save-raw-events", default=None, metavar="FILE",
        help="Optional file to dump the raw stream-JSON events for debugging",
    )
    return p.parse_args()


def parse_eval_checks(raw: str) -> list[dict]:
    checks = []
    for item in raw.split(","):
        item = item.strip()
        if ":" in item:
            name, _, cmd = item.partition(":")
            checks.append({"name": name.strip(), "command": cmd.strip()})
        else:
            # Derive a short name from the command
            name = item.split()[0].replace("-", "_")
            checks.append({"name": name, "command": item})
    return checks


def main() -> None:
    args = parse_args()

    trace_id = f"trace-{args.task_id}-run1"
    patch_ref = f"patches/{trace_id}.diff"
    auto_eval_checks = parse_eval_checks(args.auto_eval_checks)

    # 1. Run Claude
    raw_events = run_claude(
        prompt=args.prompt,
        model=args.model,
        allowed_tools=args.allowed_tools,
        max_turns=args.max_turns,
        cwd=args.cwd,
    )

    # 2. Optionally save raw events
    if args.save_raw_events:
        Path(args.save_raw_events).write_text(
            json.dumps(raw_events, indent=2), encoding="utf-8"
        )
        print(f"[info] raw events saved → {args.save_raw_events}", file=sys.stderr)

    # 3. Build task JSON
    task = build_task(
        task_id=args.task_id,
        task_type=args.task_type,
        story=args.story,
        prompt=args.prompt,
        repo_name=args.repo_name,
        base_commit=args.base_commit,
        language_stack=args.language_stack,
        setup_container=args.setup_container,
        setup_commands=args.setup_commands,
        model=args.model,
        temperature=args.temperature,
        raw_events=raw_events,
        trace_id=trace_id,
        patch_ref=patch_ref,
        auto_eval_checks=auto_eval_checks,
    )

    # 4. Write output
    output_path = Path(args.output)
    output_path.write_text(json.dumps(task, indent=2), encoding="utf-8")
    print(f"\n[done] task JSON written → {output_path}", file=sys.stderr)

    # Also print to stdout so callers can pipe it
    print(json.dumps(task, indent=2))


if __name__ == "__main__":
    main()

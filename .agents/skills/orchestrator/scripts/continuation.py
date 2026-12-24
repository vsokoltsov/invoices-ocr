"""Limit Codex continuation to the workflow and session that opted in."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
LIMITS = json.loads((SCRIPTS.parent / "config.json").read_text())["continuation"]
TERMINAL = {"completed", "completed_with_blockers", "blocked", "failed"}


def binding(session: str) -> Path:
    """Keep host session identifiers out of filenames."""
    key = hashlib.sha256(session.encode()).hexdigest()
    return Path(".workflow") / "continuations" / (key + ".json")


def store(path: Path, data: dict) -> None:
    """Publish a complete state file before another process reads it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def arm(session: str, state: dict, progress: str) -> None:
    """Bind one attempt to this thread without resetting an active retry budget."""
    path = binding(session)
    if state["continuation"] != "hook":
        path.unlink(missing_ok=True)
        return
    if path.exists():
        previous = json.loads(path.read_text())
        if (previous["id"], previous["attempt"]) == (
            state["workflow_id"],
            state["attempt"],
        ):
            return
    store(
        path,
        dict(
            id=state["workflow_id"],
            attempt=state["attempt"],
            started=time.time(),
            progress=progress,
            stalls=0,
            count=0,
        ),
    )


def progress_key(state: dict, current: dict) -> str:
    """Ignore status requests, timestamps and repeated checks of unchanged inputs."""
    evidence = [
        current["file_hashes"],
        state["completed"],
        state["excluded"],
        state.get("validation_status"),
        bool(state.get("reviewed")),
        bool(state.get("needs_fix")),
    ]
    return hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()


def handle(event: dict[str, Any]) -> dict:
    """Continue only an active main thread with available retry budget."""
    session = event.get("session_id")
    if not session or event.get("agent_id") or os.getenv("OCR_ITEM_WORKER"):
        return {}
    path = binding(session)
    if not path.is_file():
        return {}
    active = json.loads(path.read_text())
    kind = event.get("hook_event_name")
    if (
        kind == "UserPromptSubmit"
        and event.get("prompt")
        and event["prompt"] == active.get("reason")
    ):
        return {}
    if kind in {"Interrupt", "UserPromptSubmit"}:
        path.unlink(missing_ok=True)
        return {}
    if (
        kind != "Stop"
        or not event.get("turn_id")
        or (
            event["turn_id"] == active.get("turn") and not event.get("stop_hook_active")
        )
    ):
        return {}
    if active.get("paused"):
        return {}
    response = subprocess.run(
        [sys.executable, str(SCRIPTS / "workflow.py"), "next", "--id", active["id"]],
        text=True,
        capture_output=True,
        timeout=7,
    )
    if response.returncode:
        path.unlink(missing_ok=True)
        return {"systemMessage": "OCR continuation stopped. Inspect workflow status."}
    step = json.loads(response.stdout)
    if (
        step["attempt"] != active["attempt"]
        or step["next"] in TERMINAL
        or step["continuation"] != "hook"
        or step.get("parent") != session
    ):
        path.unlink(missing_ok=True)
        return {}
    stalls = active["stalls"] + 1 if active["progress"] == step["progress"] else 0
    active.update(stalls=stalls, progress=step["progress"], turn=event["turn_id"])
    if (
        stalls >= LIMITS["max_stalls"]
        or active["count"] >= LIMITS["max_continuations"]
        or time.time() - active["started"] >= LIMITS["max_seconds"]
    ):
        active["paused"] = True
        store(path, active)
        return {
            "systemMessage": f"OCR {step['id']} paused after {stalls} stalled turns and {active['count']} retries. Check workflow status before resuming."
        }
    action = step["next"]
    prompt = f"OCR {step['id']}. Continue {action}. "
    if agent := step.get("native_agent"):
        role = agent["role"]
        prompt += f"Use the native {step['host']} {role} per orchestrator. "
        if agent["thread"]:
            prompt += f"Check and reuse thread {agent['thread']}. "
        else:
            prompt += f"Spawn the {role} and record its ID with next --id {step['id']} --role {role} --thread ID. "
        if role == "worker":
            prompt += f"Continue phase {step['phase']} from item {step['item']}. On worker failure use worker-exit."
    elif action in {"implement_item", "parent_takeover"}:
        prompt += (
            f"Implement item {step['item']} at plan line {step['plan_line']} now. "
        )
        if stalls >= 2:
            route = "escalated" if stalls >= 3 else "item"
            if step["allow_routing"] and not step.get("takeover"):
                prompt += f"Use workflow.py run-item --id {step['id']} --route {route}. Verify the edit before recording it."
            else:
                prompt += "Focus only on this item. Make the first edit directly."
    elif action == "reconcile":
        prompt += "Inspect the changed files. Record verified work or reconcile unexpected changes."
    else:
        prompt += "Follow implement-plan for the indicated operation."
    active.update(reason=prompt, count=active["count"] + 1)
    store(path, active)
    return {"decision": "block", "reason": prompt}


def run_item(state: dict, index: dict, item: str, route: str) -> dict:
    """Run a bounded implementation assignment in a fresh Codex or Pi thread."""
    if (
        not state.get("allow_routing")
        or os.getenv("OCR_ITEM_WORKER")
        or state.get("takeover")
    ):
        raise ValueError("Isolated execution requires explicit routing authorization")
    target = LIMITS["routes"][route]
    task = index["items"][item]
    prompt = (
        f"Implement only {item} from {state['plan']} at line {task['line']}. Read the plan invariants and this task only. "
        f"Targets: {task['targets']}. Preserve existing changes. Follow repository rules. No delegation, workflow commands, operator runs, downloads, training, calibration, evaluation, publication or commits. "
        "Edit directly. Return concise file and line evidence or an exact error."
    )
    output = (
        Path(".workflow")
        / state["workflow_id"]
        / f"item-{state['attempt']}-{item}-{route}.txt"
    )
    host = state.get("host", "codex")
    env = {**os.environ, "OCR_ITEM_WORKER": "1"}
    if host == "pi":
        pi_target = target["pi"]
        command = [
            "pi",
            "-p",
            "--no-session",
            "--model",
            pi_target["model"],
            "--thinking",
            pi_target["thinking"],
            "--",
            prompt,
        ]
        with output.open("w") as report, output.with_suffix(".log").open("w") as log:
            proc = subprocess.run(
                command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=report,
                stderr=log,
                timeout=LIMITS["worker_timeout_seconds"],
            )
        selected_route: dict[str, Any] = pi_target
    else:
        command = [
            "codex",
            "exec",
            "--no-subagents",
            "--sandbox",
            "workspace-write",
            "--model",
            target["model"],
            "-c",
            f'model_reasoning_effort="{target["effort"]}"',
            "-o",
            str(output),
            "--",
            prompt,
        ]
        with output.with_suffix(".log").open("w") as log:
            proc = subprocess.run(
                command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=LIMITS["worker_timeout_seconds"],
            )
        selected_route = target
    if proc.returncode:
        raise ValueError(
            f"Item worker exited with {proc.returncode}. Inspect {output.with_suffix('.log')}"
        )
    return {"item": item, "route": selected_route, "report": str(output)}


if __name__ == "__main__":
    try:
        os.chdir(SCRIPTS.parents[3])
        print(json.dumps(handle(json.load(sys.stdin))))
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
        print(json.dumps({"systemMessage": f"OCR continuation skipped: {error}"}))

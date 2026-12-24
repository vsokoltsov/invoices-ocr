"""Exercise the skill CLIs in temporary repositories with synthetic exports."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

SKILLS = Path(__file__).resolve().parents[2]
SCRIPTS = SKILLS / "orchestrator/scripts"


def invoke(root: Path, *args: str, code: int = 0) -> dict[str, Any]:
    """Run one orchestration command and return its public response."""
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / args[0]), *args[1:]],
        cwd=root,
        text=True,
        capture_output=True,
    )
    assert result.returncode == code, result.stdout + result.stderr
    return json.loads(result.stdout) if result.stdout else {}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate Git state and replace project checks with a local command."""
    for args in (
        ["init", "-q"],
        [
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "initial",
            "--allow-empty",
        ],
    ):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\nexit 0\n")
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    return tmp_path


def test_worker_exit_resume_and_review(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text(
        "### Phase 1\n- [ ] **1.1 Change**\n### Phase 2\n- [ ] **2.1 Test**\n"
    )
    start = invoke(
        repo, "workflow.py", "start", "--plan", str(plan), "--mode", "delegated"
    )
    wid = start["id"]

    def step(action: str, *args: str, code: int = 0) -> dict[str, Any]:
        """Run an action on the same saved attempt."""
        return invoke(repo, "workflow.py", action, "--id", wid, *args, code=code)

    assert step("worker-exit")["next"] == "parent_takeover"
    step("finalize", code=2)
    (repo / "new.py").write_text("value=1\n")
    step("complete-phase", "--phase", "1", "--evidence", "new.py:1")
    assert invoke(repo, "workflow.py", "start", "--plan", str(plan))["items"] == ["2.1"]
    (repo / "test_new.py").write_text("assert True\n")
    assert (
        step("complete-phase", "--phase", "2", "--evidence", "test_new.py:1")["next"]
        == "run_validation"
    )
    checked = step("validate")
    assert checked["next"] == "run_review"
    assert checked["native_agent"] == {"role": "reviewer", "thread": None}
    step("next", "--role", "reviewer", "--thread", "review-1")
    assert step("status")["native_agent"]["thread"] == "review-1"
    assert set(checked["changed"]) == {"new.py", "test_new.py"}
    report = repo / ".workflow" / wid / "import.json"
    payload = {
        "validation": Path(checked["artifacts"]["validation"]).name,
        "verdict": "APPROVED",
        "findings": [],
        "verified_plan_items": {
            k: {"status": "completed", "evidence": "new.py:1"} for k in ("1.1", "2.1")
        },
    }
    report.write_text(json.dumps(payload))
    assert step("review", "--report", str(report))["next"] == "finalize"
    (repo / "new.py").write_text("value=2\n")
    assert step("next")["next"] == "reconcile"
    step("finalize", code=2)


def test_shell_validation_and_reuse(repo: Path) -> None:
    args = [
        "validate.py",
        "--mode",
        "scoped",
        "--workflow-dir",
        ".workflow/check",
        "--compact",
        "--reuse",
    ]
    assert invoke(repo, *args, code=1)["status"] == "NO_CHECKS"
    for name in ("a.sh", "b.sh", "c.sh"):
        (repo / name).write_text("if\n" if name == "c.sh" else "true\n")
    failed = invoke(repo, *args, code=1)
    assert failed["checks"] == 3 and failed["failures"][0]["name"] == "shell_3"
    (repo / "c.sh").write_text("true\n")
    passed = invoke(repo, *args)
    assert passed["status"] == "PASS"
    assert invoke(repo, *args)["artifact"] == passed["artifact"]


def test_v6_manifest_and_preflight(repo: Path) -> None:
    plan = Path("docs/plans/layoutlm-items-v6.md").resolve()
    result = invoke(repo, "workflow.py", "start", "--plan", str(plan))
    assert result["total"] == 13 and result["mode"] == "delegated"
    assert result["native_agent"] == {"role": "worker", "thread": None}
    data = json.loads((repo / ".workflow" / result["id"] / "manifest.json").read_text())
    assert len(data["phases"]) == 3 and len(data["scripts"]) == 3
    scoped = invoke(repo, "workflow.py", "scoped", "--id", result["id"])
    checks = json.loads(Path(scoped["artifact"]).read_text())["checks"]
    assert checks[-1]["command"][4:] == data["tests"]
    assert "tests/commands/test_layoutlm_cli.py" in data["tests"]


@pytest.mark.parametrize(
    ("accepted", "architectural", "expected"),
    [("false", True, None), ("true", False, None), ("true", True, True)],
)
def test_comparison_requires_same_accepted_ids_and_architecture(
    tmp_path: Path, accepted: str, architectural: bool, expected: bool | None
) -> None:
    for name, flag in (("current", accepted), ("base", "true")):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "split_manifest.csv").write_text(
            f"document_id,split,accepted\na,test,true\nb,test,{flag}\n"
        )
        (folder / "test_metrics.json").write_text(
            '{"metric_contract":"m","selected_epoch":1,"entity_f1":0.8}'
        )
        (folder / "prediction_contract.json").write_text(
            '{"mode":"line_items","version":1}'
        )
        (folder / "document_metrics.jsonl").write_text(
            '{"epoch":1,"split":"test"}\n{"epoch":2}\n'
        )
    output = tmp_path / "handoff.json"
    command = [
        sys.executable,
        str(SKILLS / "results-analysis/scripts/summarize_run.py"),
        str(tmp_path / "current"),
        "--baseline-dir",
        str(tmp_path / "base"),
        "--handoff-json",
        str(output),
    ]
    if architectural:
        command.append("--architectural-pair")
    subprocess.run(command, check=True)
    handoff = json.loads(output.read_text())
    assert handoff["plateau_triggered_vs_baseline"] is expected
    assert handoff["splits"]["test"] == (2 if accepted == "true" else 1)
    assert handoff["epoch"] == 1
    assert any(
        g["metric"] == "invalid_bio_rate" and g["status"] == "UNMEASURED"
        for g in handoff["dod_gates"]
    )


def test_cost_selects_attempt_thread_and_time(repo: Path) -> None:
    folder = repo / ".workflow/run"
    folder.mkdir(parents=True)
    state = {
        "attempt": "2",
        "threads": {"parent": "one"},
        "started_at": "2026-01-01T10:00:00Z",
        "finished_at": "2026-01-01T10:05:00Z",
        "host": "codex",
    }
    (folder / "native-state.json").write_text(json.dumps(state))
    for thread in ("one", "two"):
        records = [
            {"type": "session_meta", "payload": {"id": thread, "cwd": str(repo)}}
        ]
        for minute in ("02", "08"):
            records.append(
                {
                    "type": "event_msg",
                    "timestamp": f"2026-01-01T10:{minute}:00Z",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "last_token_usage": {
                                "input_tokens": 20,
                                "cached_input_tokens": 10,
                                "output_tokens": 5,
                            }
                        },
                    },
                }
            )
        (repo / f"rollout-{thread}.jsonl").write_text(
            "\n".join(map(json.dumps, records))
        )
    cost = folder / "cost.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "cost_report.py"),
            "--codex-dir",
            str(repo),
            "--workflow-id",
            "run",
            "--json-out",
            str(cost),
            "--compact",
        ],
        cwd=repo,
        check=True,
    )
    data = json.loads(cost.read_text())
    assert data["attribution"] == "exact"
    assert data["selected_workflow"]["total_tokens"] == 25
    assert data["estimated_stages"]["implementation"]["turns"] == 1


def test_changed_paths_include_deletions_and_renames(repo: Path) -> None:
    for name in ("gone", "old"):
        (repo / name).write_text(name)
    for args in (
        ["add", "gone", "old"],
        [
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-qm",
            "files",
        ],
        ["mv", "old", "new"],
    ):
        subprocess.run(["git", *args], cwd=repo, check=True)
    (repo / "gone").unlink()
    result = invoke(
        repo, "validate.py", "--mode", "preflight", "--workflow-dir", ".workflow/check"
    )
    changes = json.loads(Path(result["artifact"]).read_text())["fingerprint_after"][
        "changes"
    ]
    assert changes["deleted"] == ["gone"] and changes["renamed"] == ["new"]


def test_direct_completion_and_missing_logs(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Inject a local empty log directory through the CLI's configurable parser.
    monkeypatch.syspath_prepend(str(SCRIPTS))
    workflow = importlib.import_module("workflow")

    original = subprocess.run

    def isolated_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        """Keep cost scanning inside the fixture."""
        if len(command) > 1 and command[1].endswith("cost_report.py"):
            command = [*command, "--codex-dir", str(repo / "absent")]
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", isolated_run)
    monkeypatch.chdir(repo)
    plan = repo / "plan.md"
    plan.write_text("Update the documentation")
    start = invoke(
        repo, "workflow.py", "start", "--plan", str(plan), "--mode", "direct"
    )
    wid = start["id"]
    (repo / "docs.md").write_text("New documentation")
    invoke(
        repo,
        "workflow.py",
        "complete-phase",
        "--id",
        wid,
        "--phase",
        "1",
        "--evidence",
        "docs.md:1",
    )
    assert invoke(repo, "workflow.py", "validate", "--id", wid)["next"] == "finalize"
    monkeypatch.setattr(sys, "argv", ["workflow.py", "finalize", "--id", wid])
    assert workflow.main() == 0
    assert invoke(repo, "workflow.py", "status", "--id", wid)["next"] == "completed"
    assert (
        json.loads((repo / ".workflow" / wid / "cost.json").read_text())["attribution"]
        == "unavailable"
    )


def test_field_stream_and_report_share_selected_epoch(tmp_path: Path) -> None:
    run = tmp_path / "bert"
    run.mkdir()
    (run / "config.json").write_text('{"selected_epoch":1}')
    (run / "document_fields.csv").write_text(
        "epoch,field,expected,whitespace_match,predicted_value,reference_value,status\n1,total,True,True,12,12,correct\n2,total,True,False,11,12,wrong\n"
    )
    output = tmp_path / "handoff.json"
    reports = tmp_path / "reports"
    tool = SKILLS / "results-analysis/scripts/summarize_run.py"
    subprocess.run(
        [
            sys.executable,
            str(tool),
            str(run),
            "--mode",
            "report",
            "--reports-dir",
            str(reports),
            "--handoff-json",
            str(output),
        ],
        check=True,
    )
    data = json.loads(output.read_text())
    assert data["body_field_decomposition"][0]["expected"] == 1
    assert data["body_field_decomposition"][0]["whitespace_correct"] == 1
    assert "UNMEASURED" in next(reports.glob("*.md")).read_text()
    result = subprocess.check_output(
        [sys.executable, str(tool), str(run), "--mode", "diagnose", "--field", "other"],
        text=True,
    )
    assert not json.loads(result)["body_field_decomposition"]


def test_item_order_and_resume(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text(
        "### Phase 1\n- [ ] **1.1 Change** `app/core.py`\n- [ ] **1.2 Verify**\n"
    )
    start = invoke(
        repo, "workflow.py", "start", "--plan", str(plan), "--continuation", "goal"
    )
    wid = start["id"]
    assert start["item"] == "1.1" and start["targets"] == ["app/core.py"]
    assert wid in start["objective"]
    (repo / "new.py").write_text("value=1\n")
    cmd = [
        "workflow.py",
        "complete-item",
        "--id",
        wid,
        "--evidence",
        "new.py:1",
        "--item",
    ]
    invoke(repo, *cmd, "1.2", code=2)
    assert invoke(repo, *cmd, "1.1")["item"] == "1.2"
    assert invoke(repo, "workflow.py", "next", "--id", wid)["remaining"] == 1
    invoke(repo, *cmd, "1.2", code=2)
    (repo / "test.py").write_text("assert True\n")
    assert invoke(repo, *cmd, "1.2")["next"] == "run_validation"


def test_stop_hook_is_bounded_and_session_specific(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("- [ ] **1.1 Edit**")
    start = invoke(
        repo,
        "workflow.py",
        "start",
        "--plan",
        str(plan),
        "--thread",
        "one",
        "--continuation",
        "hook",
        "--allow-routing",
    )
    wid = start["id"]
    sys.path.insert(0, str(SCRIPTS))
    try:
        continuation = importlib.import_module("continuation")
    finally:
        sys.path.pop(0)

    def event(turn: int, kind: str = "Stop", session: str = "one") -> dict:
        """Simulate a Codex hook without a host session."""
        with pytest.MonkeyPatch.context() as patch:
            patch.chdir(repo)
            return continuation.handle(
                dict(session_id=session, hook_event_name=kind, turn_id=str(turn))
            )

    assert event(0, session="two") == {}
    assert "1.1" in event(1)["reason"]
    assert event(1) == {}
    invoke(repo, "workflow.py", "status", "--id", wid)
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(repo)
        repeat = dict(
            session_id="one", hook_event_name="Stop", turn_id="1", stop_hook_active=True
        )
        assert "--route item" in continuation.handle(repeat)["reason"]
    assert "--route escalated" in event(3)["reason"]
    assert "paused" in event(4)["systemMessage"]
    assert "decision" not in event(5)
    assert event(6, "Interrupt") == {}
    assert event(7) == {}


@pytest.mark.parametrize(
    "kind",
    ["UserPromptSubmit", "Interrupt", "block", "goal", "new_attempt", "complete"],
)
def test_hook_releases_unrelated_or_finished_work(
    repo: Path, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.chdir(repo)
    continuation = importlib.import_module("continuation")
    plan = repo / "plan.md"
    plan.write_text("- [ ] **1.1 Edit**")
    args = [
        "workflow.py",
        "start",
        "--plan",
        str(plan),
        "--mode",
        "direct",
        "--thread",
        "one",
    ]
    wid = invoke(repo, *args, "--continuation", "hook")["id"]
    event = dict(session_id="one", turn_id="1", hook_event_name="Stop")
    if kind == "block":
        invoke(
            repo,
            "workflow.py",
            "block",
            "--id",
            wid,
            "--reason",
            "dependency",
            "--evidence",
            "missing dependency",
            code=1,
        )
    elif kind == "goal":
        invoke(repo, *args, "--continuation", "goal")
    elif kind == "new_attempt":
        invoke(repo, *args, "--fresh")
    elif kind == "complete":
        (repo / "edit.txt").write_text("done")
        invoke(
            repo,
            "workflow.py",
            "complete-item",
            "--id",
            wid,
            "--item",
            "1.1",
            "--evidence",
            "edit.txt:1",
        )
        assert "run_validation" in continuation.handle(event)["reason"]
        invoke(repo, "workflow.py", "validate", "--id", wid)
        assert "finalize" in continuation.handle(dict(event, turn_id="2"))["reason"]
        invoke(repo, "workflow.py", "finalize", "--id", wid)
    else:
        continuation.handle(dict(event, hook_event_name=kind))
    assert "decision" not in continuation.handle(event)


def test_isolated_route_is_explicit_and_runs_once(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("- [ ] **1.1 Edit**")
    start = ["workflow.py", "start", "--plan", str(plan)]
    fake = repo / "codex"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > .workflow/args\n')
    fake.chmod(0o755)
    wid = invoke(repo, *start)["id"]
    route = ["workflow.py", "run-item", "--id", wid]
    invoke(repo, *route, code=2)
    invoke(repo, *start, "--allow-routing")
    assert invoke(repo, *route)["next"] == "verify_item"
    args = (repo / ".workflow/args").read_text()
    assert "gpt-6-luna" in args and 'model_reasoning_effort="medium"' in args
    invoke(repo, *route, code=2)
    invoke(repo, *route, "--route", "escalated")
    assert "gpt-6.1-terra" in (repo / ".workflow/args").read_text()

    assert not invoke(repo, *start, "--thread", "other")["allow_routing"]


@pytest.mark.parametrize("host", ["codex", "agy", "claude", "pi"])
def test_native_worker_resume_and_takeover(repo: Path, host: str) -> None:
    plan = repo / "plan.md"
    plan.write_text("- [ ] **1.1 Edit**")
    start = [
        "workflow.py",
        "start",
        "--plan",
        str(plan),
        "--mode",
        "delegated",
        "--host",
        host,
    ]
    result = invoke(repo, *start, "--thread", "parent-1")
    assert result["native_agent"] == {"role": "worker", "thread": None}
    assert not result["allow_routing"]
    wid = result["id"]
    register = ["workflow.py", "next", "--id", wid, "--role", "worker", "--thread"]
    invoke(repo, *register, "parent-1", code=2)
    invoke(repo, *register, "worker-1")
    resumed = invoke(repo, *start, "--thread", "parent-1")
    assert resumed["host"] == host
    assert resumed["native_agent"]["thread"] == "worker-1"
    if host not in {"codex", "pi"}:
        invoke(repo, *start, "--thread", "parent-1", "--allow-routing", code=2)
    switched = invoke(repo, *start, "--thread", "parent-2")
    assert switched["threads"] == {"parent": "parent-2"}
    assert switched["native_agent"]["thread"] is None
    takeover = invoke(repo, "workflow.py", "worker-exit", "--id", wid)
    assert takeover["next"] == "parent_takeover"
    assert "native_agent" not in takeover


def test_stop_hook_reuses_native_worker(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = repo / "plan.md"
    plan.write_text("- [ ] **1.1 Edit**")
    result = invoke(
        repo,
        "workflow.py",
        "start",
        "--plan",
        str(plan),
        "--mode",
        "delegated",
        "--thread",
        "one",
        "--continuation",
        "hook",
    )
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.chdir(repo)
    continuation = importlib.import_module("continuation")
    event = dict(session_id="one", hook_event_name="Stop", turn_id="1")
    assert "Spawn the worker" in continuation.handle(event)["reason"]
    invoke(
        repo,
        "workflow.py",
        "next",
        "--id",
        result["id"],
        "--role",
        "worker",
        "--thread",
        "worker-1",
    )
    reason = continuation.handle(dict(event, turn_id="2"))["reason"]
    assert "reuse thread worker-1" in reason
    assert "run-item" not in reason


def test_pi_isolated_route_uses_opencode_go_model(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("- [ ] **1.1 Edit**")
    start = ["workflow.py", "start", "--plan", str(plan), "--host", "pi"]
    fake = repo / "pi"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > .workflow/pi-args\necho "done"\n')
    fake.chmod(0o755)
    wid = invoke(repo, *start, "--allow-routing")["id"]
    route = ["workflow.py", "run-item", "--id", wid]
    dispatched = invoke(repo, *route)
    assert dispatched["next"] == "verify_item"
    assert dispatched["route"]["model"] == "opencode-go/deepseek-v4.1-flash"
    args = (repo / ".workflow/pi-args").read_text()
    assert "--no-session" in args
    assert "opencode-go/deepseek-v4.1-flash" in args
    assert "--thinking" in args
    escalated = invoke(repo, *route, "--route", "escalated")
    assert escalated["route"]["model"] == "opencode-go/glm-5.4"
    assert "opencode-go/glm-5.4" in (repo / ".workflow/pi-args").read_text()


def test_cost_parses_pi_session_logs(repo: Path) -> None:
    folder = repo / ".workflow/pi-run"
    folder.mkdir(parents=True)
    state = {
        "attempt": "1",
        "threads": {"parent": "pi-session-1"},
        "started_at": "2026-12-24T10:00:00Z",
        "finished_at": "2026-12-24T10:10:00Z",
        "host": "pi",
        "mode": "direct",
    }
    (folder / "native-state.json").write_text(json.dumps(state))
    pi_dir = repo / "pi-sessions"
    pi_dir.mkdir()
    records = [
        {"type": "session", "id": "pi-session-1", "cwd": str(repo)},
        {
            "type": "model_change",
            "provider": "opencode-go",
            "modelId": "deepseek-v4.1-flash",
        },
        {"type": "thinking_level_change", "thinkingLevel": "medium"},
        {
            "type": "message",
            "timestamp": "2026-12-24T10:05:00Z",
            "message": {
                "role": "assistant",
                "provider": "opencode-go",
                "model": "deepseek-v4.1-flash",
                "thinkingLevel": "medium",
                "usage": {
                    "input": 1000,
                    "cacheRead": 200,
                    "cacheWrite": 0,
                    "output": 500,
                    "reasoning": 100,
                },
            },
        },
    ]
    (pi_dir / "session.jsonl").write_text("\n".join(map(json.dumps, records)))
    cost = folder / "cost.json"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "cost_report.py"),
            "--pi-dir",
            str(pi_dir),
            "--workflow-id",
            "pi-run",
            "--host",
            "pi",
            "--json-out",
            str(cost),
            "--compact",
        ],
        cwd=repo,
        check=True,
    )
    data = json.loads(cost.read_text())
    assert data["attribution"] == "exact"
    assert data["selected_workflow"]["total_tokens"] == 1700
    assert (
        data["models"]["opencode-go/deepseek-v4.1-flash"]["rate"]["tier_label"]
        == "opencode-deepseek-v4.1-flash"
    )

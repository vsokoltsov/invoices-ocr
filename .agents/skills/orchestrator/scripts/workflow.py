"""Track plan progress and require current evidence before completion."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from continuation import LIMITS, arm, binding, progress_key, run_item
from validate import WorkflowValidator, WorktreeInspector

SCRIPTS = Path(__file__).resolve().parent
CONFIG = json.loads((SCRIPTS.parent / "config.json").read_text())


def now() -> str:
    """Return a timestamp for cost attribution."""
    return datetime.now(UTC).isoformat()


def save(path: Path, data: dict[str, Any]) -> None:
    """Replace a complete JSON document atomically."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def manifest(plan: Path) -> dict[str, Any]:
    """Index numbered tasks and verification commands without copying the runbook."""
    lines = plan.read_text().splitlines()
    phases: dict[str, list[str]] = {}
    items = {}
    phase = "1"
    tests = set()
    scripts = set()
    fenced = False
    for n, line in enumerate(lines, 1):
        if line.startswith(("~~~", "```")):
            fenced = not fenced
        if not fenced and re.match(r"^##+ .*operator.*runbook", line, re.I):
            break
        if not fenced and (heading := re.match(r"^### Phase (\d+)", line, re.I)):
            phase = heading[1]
        if not fenced and (task := re.match(r"^\s*[-*] \[[ xX]\] (.*)", line)):
            match = re.match(r"\**(\d+(?:\.\d+)+)\b", task[1])
            key = match[1] if match else f"L{n}"
            if key in items:
                raise ValueError(f"Duplicate task {key}")
            phases.setdefault(phase, []).append(key)
            items[key] = {
                "line": n,
                "targets": re.findall(
                    r"`((?:app|commands|tests|infra|docs)/[^`\s]+)`", line
                ),
            }
        tests.update(re.findall(r"tests/[\w./-]+\.py\b", line))
        for path in re.findall(r"infra/[\w./{},-]+\.sh\b", line):
            group = re.search(r"\{([^{}]+)\}", path)
            scripts.update(
                [path.replace(group[0], x) for x in group[1].split(",")]
                if group
                else [path]
            )
    if not items:
        phases = {"1": ["plan"]}
        items = {"plan": {"line": 1, "targets": []}}
    return dict(
        phases=phases, items=items, tests=sorted(tests), scripts=sorted(scripts)
    )


class Workflow:
    """Bind progress, review and validation to one attempt."""

    def __init__(self, args: argparse.Namespace) -> None:
        """Create a preflight or load the saved attempt."""
        self.args = args
        self.root = Path.cwd()
        self.inspector = WorktreeInspector(self.root)
        self.state: dict[str, Any] = {}
        if args.action == "start":
            if not args.plan:
                raise ValueError("Supply --plan")
            plan = args.plan.resolve()
            digest = hashlib.sha256(plan.read_bytes()).hexdigest()
            wid = f"plan-{digest[:8]}"
        else:
            wid = args.id
        if not wid or not re.fullmatch(r"[\w-]+", wid):
            raise ValueError("Supply a valid workflow ID")
        self.directory = self.root / ".workflow" / wid
        self.path = self.directory / "native-state.json"
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
        if args.action == "start" and (not self.state or args.fresh):
            index = manifest(plan)
            validator = WorkflowValidator(
                self.root, wid, self.directory, self.inspector, str(plan), digest
            )
            report, artifact = validator.run("preflight", [])
            if report.status != "PASS":
                raise ValueError("Worktree changed during preflight")
            if self.state and "attempt" in self.state:
                save(
                    self.directory / f"attempt-{self.state['attempt']}.json", self.state
                )
            baseline = asdict(report.fingerprint_after)
            mode = args.mode or (
                "reviewed"
                if len(index["phases"]) > 1
                or re.search(CONFIG["risk_pattern"], plan.read_text(), re.I)
                else "direct"
            )
            self.state = dict(
                schema_version=2,
                workflow_id=wid,
                attempt=Path(str(artifact)).stem.split("-")[-1],
                status="in_progress",
                plan=str(plan),
                plan_sha256=digest,
                baseline=baseline,
                baseline_commit=baseline["head_commit"],
                preexisting_user_files=baseline["changed_files"],
                mode=mode,
                host=args.host or "codex",
                profile=args.profile or CONFIG["default_profile"],
                started_at=report.timestamp,
                threads={},
                completed={},
                excluded={},
                artifacts={"preflight": str(artifact)},
                fixes_used=0,
                events=[],
                fingerprint=baseline,
            )
            save(self.directory / "manifest.json", index)
            save(self.path, self.state)
        if self.state.get("schema_version") != 2 or "baseline" not in self.state:
            raise ValueError("Start a new attempt with start --plan PATH --fresh")
        self.index = json.loads((self.directory / "manifest.json").read_text())
        self.plan = Path(self.state["plan"])
        if (
            hashlib.sha256(self.plan.read_bytes()).hexdigest()
            != self.state["plan_sha256"]
        ):
            raise ValueError("Plan changed. Start the new plan.")
        self.current = asdict(self.inspector.fingerprint())
        if self.current["head_commit"] != self.state["baseline_commit"]:
            raise ValueError("Baseline changed. Inspect changes and start --fresh.")
        if args.action == "start" and (
            plan != self.plan or args.mode and args.mode != self.state["mode"]
        ):
            raise ValueError("Different plan or mode. Use --fresh.")

    def changed(self) -> list[str]:
        """Include new files and edits to pre-existing dirty files."""
        before = self.state["baseline"]["file_hashes"]
        after = self.current["file_hashes"]
        return sorted(
            p for p in before.keys() | after.keys() if before.get(p) != after.get(p)
        )

    def pending(self) -> dict[str, list[str]]:
        """Find the first unfinished phase in plan order."""
        done = self.state["completed"].keys() | self.state["excluded"].keys()
        return {
            k: [i for i in v if i not in done]
            for k, v in self.index["phases"].items()
            if set(v) - done
        }

    def validate(self) -> None:
        """Use full validation once for the current inputs."""
        s = self.state
        validator = WorkflowValidator(
            self.root,
            s["workflow_id"],
            self.directory,
            self.inspector,
            str(self.plan),
            s["plan_sha256"],
        )
        files = sorted(set(self.changed()) | set(self.index["scripts"]))
        validator.use_cache = (
            not s.get("needs_fix")
            and not s["fixes_used"]
            and "validation" in s["artifacts"]
        )
        report, path = validator.run("final", files)
        s["artifacts"]["validation"] = str(path)
        s["validation_hash"] = hashlib.sha256(Path(str(path)).read_bytes()).hexdigest()
        s["validated"] = (
            self.current
            if report.status == "PASS"
            and asdict(report.fingerprint_after) == self.current
            else None
        )
        s.pop("reviewed", None)
        s["validation_status"] = report.status

    def review(self) -> None:
        """Accept only a review bound to the latest successful validation."""
        s = self.state
        if s.get("validated") != self.current or not self.args.report:
            raise ValueError("Supply a current review after validation")
        review = json.loads(self.args.report.read_text())
        if review["validation"] != Path(s["artifacts"]["validation"]).name:
            raise ValueError("Stale review")
        if review["verdict"] not in {"APPROVED", "CHANGES_REQUESTED", "BLOCKED"}:
            raise ValueError("Invalid verdict")
        coverage = review["verified_plan_items"]
        if not isinstance(coverage, dict) or not isinstance(review["findings"], list):
            raise ValueError("Invalid review structure")
        for finding in review["findings"]:
            if (
                not isinstance(finding.get("blocking"), bool)
                or not finding.get("id")
                or not finding.get("evidence")
                or finding.get("status")
                not in {"open", "unverified", "accepted", "not_applicable", "fixed"}
            ):
                raise ValueError("Invalid finding")
        if review["verdict"] == "APPROVED":
            if any(
                coverage.get(i, {}).get("status") != "completed"
                or not coverage[i].get("evidence")
                for i in s["completed"]
            ):
                raise ValueError("Missing review evidence")
            if any(
                f["blocking"] and f["status"] in {"open", "unverified"}
                for f in review["findings"]
            ):
                raise ValueError("Open blocking finding")
            s["reviewed"] = self.current
            s.pop("needs_fix", None)
        else:
            s.pop("reviewed", None)
            s["needs_fix"] = True
        dest = self.directory / (
            "review-"
            + Path(s["artifacts"]["validation"]).name.removeprefix("validation-")
        )
        save(dest, review)
        s["artifacts"]["review"] = str(dest)
        s["review_hash"] = hashlib.sha256(dest.read_bytes()).hexdigest()

    def next_action(self) -> str:
        """Choose the next operation without trusting a worker's exit status."""
        s = self.state
        if s.get("blocker"):
            return "blocked"
        if s["fingerprint"] != self.current:
            return "reconcile"
        if self.pending():
            return "parent_takeover" if s.get("takeover") else "implement_item"
        if s.get("needs_fix"):
            return (
                "fix_findings"
                if s["fixes_used"] < CONFIG["max_fix_iterations"]
                else "failed"
            )
        for name in ("validation", "review"):
            if name == "review" and s["mode"] == "direct":
                break
            artifact = Path(s["artifacts"].get(name, ""))
            if not artifact.is_file() or hashlib.sha256(
                artifact.read_bytes()
            ).hexdigest() != s.get(name + "_hash"):
                if name == "review" and s.get("validated") == self.current:
                    return "run_review"
                if s.get("validated") == self.current:
                    return "run_validation"
        if s.get("validated") != self.current:
            return (
                "fix_validation"
                if s.get("validation_status") in {"FAIL", "BLOCKED"}
                else "run_validation"
            )
        if s["mode"] != "direct" and s.get("reviewed") != self.current:
            return "run_review"
        if s["status"] in {"completed", "completed_with_blockers"}:
            return s["status"]
        return "finalize"

    def finish(self, action: str) -> None:
        """Write cost evidence even when logs are unavailable."""
        s = self.state
        if action not in {"finalize", "blocked", "failed"}:
            raise ValueError(f"Cannot finalize. Next action is {action}")
        s["finished_at"] = now()
        save(self.path, s)
        cost = self.directory / "cost.json"
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "cost_report.py"),
                "--workflow-id",
                s["workflow_id"],
                "--compact",
                "--json-out",
                str(cost),
            ],
            capture_output=True,
            text=True,
        )
        s["cost_report"] = str(cost) if not result.returncode else "unavailable"
        s["cost_summary"] = (
            result.stdout.strip() if not result.returncode else result.stderr[-400:]
        )
        s["status"] = (
            action
            if action != "finalize"
            else ("completed_with_blockers" if s["excluded"] else "completed")
        )

    def run(self) -> dict[str, Any]:
        """Commit one state transition and return a bounded summary."""
        a, s = self.args, self.state
        op = a.action
        if op == "start":
            if os.environ.get("OCR_ITEM_WORKER"):
                raise ValueError("Child workers cannot start workflows")
            host = a.host or s["host"]
            session = a.thread or (
                os.environ.get("CODEX_THREAD_ID") if host == "codex" else None
            )
            if host != s["host"] or session != s["threads"].get("parent"):
                s.setdefault("previous_threads", []).extend(s["threads"].values())
                s["threads"] = {}
                s["continuation"] = "manual"
                s["host"] = host
                s["allow_routing"] = False
            if a.continuation == "hook" and not session:
                raise ValueError("Hook continuation requires a parent thread ID")
            if host != "codex" and (a.allow_routing or a.continuation == "hook"):
                raise ValueError("CLI routing and Stop hooks require the Codex host")
            if host != "codex":
                s["allow_routing"] = False
            if a.continuation:
                s["continuation"] = a.continuation
            elif session != s["threads"].get("parent"):
                s["continuation"] = "manual"
            if session:
                s["threads"]["parent"] = session
            if a.allow_routing is not None:
                s["allow_routing"] = a.allow_routing
        elif a.thread:
            if a.role == "parent":
                raise ValueError("Use start --thread to bind the parent")
            if any(
                role != a.role and thread == a.thread
                for role, thread in s["threads"].items()
            ):
                raise ValueError("Each role requires a separate thread")
            previous = s["threads"].get(a.role)
            if previous and previous != a.thread:
                s.setdefault("previous_threads", []).append(previous)
            s["threads"][a.role] = a.thread
        if self.next_action() in {
            "completed",
            "completed_with_blockers",
        } and op not in {
            "next",
            "start",
            "status",
            "reconcile",
        }:
            raise ValueError("Reconcile or start a fresh attempt.")
        if op == "scoped":
            validator = WorkflowValidator(
                self.root,
                s["workflow_id"],
                self.directory,
                self.inspector,
                str(self.plan),
                s["plan_sha256"],
            )
            validator.test_targets = self.index["tests"]
            validator.use_cache = True
            report, path = validator.run(
                "scoped", sorted(set(self.changed()) | set(self.index["scripts"]))
            )
            return dict(
                id=s["workflow_id"],
                status=report.status,
                artifact=str(path),
                next=self.next_action(),
            )
        if op == "worker-exit" and (self.pending() or s.get("needs_fix")):
            s["takeover"] = True
            save(
                self.directory / f"takeover-{s['attempt']}.json",
                dict(at=now(), pending=self.pending(), changed=self.changed()),
            )
        elif op == "run-item":
            if self.next_action() != "implement_item":
                raise ValueError(self.next_action())
            item = next(iter(self.pending().values()))[0]
            key = f"{item}-{a.route}"
            if key in s.setdefault("dispatches", []):
                raise ValueError(
                    "This route already ran. Inspect partial changes and continue directly."
                )
            if (
                s["host"] != "codex"
                or not s.get("allow_routing")
                or os.getenv("OCR_ITEM_WORKER")
            ):
                raise ValueError("Start with --allow-routing for isolated work")
            s["dispatches"].append(key)
            save(self.path, s)
            return {**run_item(s, self.index, item, a.route), "next": "verify_item"}
        elif op in {"complete-phase", "complete-item"}:
            phase = next(iter(self.pending()), None)
            if not phase or not a.evidence or not a.evidence.strip():
                raise ValueError("Supply pending task and evidence")
            keys = self.pending()[phase]
            if op == "complete-item":
                if a.item != keys[0]:
                    raise ValueError(f"Expected --item {keys[0]}")
                keys = keys[:1]
            elif a.phase != phase:
                raise ValueError(f"Expected --phase {phase}")
            if (
                not self.changed() or self.current == s["fingerprint"]
            ) and not a.already_satisfied:
                raise ValueError(
                    "No changes. Verify existing behavior or implement the phase."
                )
            for key in keys:
                s["completed"][key] = a.evidence
            s["fingerprint"] = self.current
        elif op == "exclude":
            if (
                a.item not in self.index["items"]
                or not a.evidence
                or a.item in s["completed"]
            ):
                raise ValueError(
                    "Supply a pending --item and the restriction as --evidence"
                )
            s["excluded"][a.item] = a.evidence
        elif op == "reconcile":
            if not a.evidence:
                raise ValueError("Verify completed items and supply --evidence")
            for key in a.reopen:
                s["completed"].pop(key, None)
                s["excluded"].pop(key, None)
            if a.reopen or s["fingerprint"] != self.current:
                s.pop("validated", None)
                s.pop("reviewed", None)
            if s.pop("needs_fix", False):
                s["fixes_used"] += 1
                s.pop("validated", None)
            s["fingerprint"] = self.current
            s.pop("blocker", None)
            s.pop("finished_at", None)
            s["status"] = "in_progress"
        elif op == "validate":
            if self.next_action() not in {"run_validation", "fix_validation"}:
                raise ValueError(self.next_action())
            self.validate()
        elif op == "review":
            if self.next_action() != "run_review":
                raise ValueError(self.next_action())
            self.review()
        elif op == "block":
            if not a.evidence or not a.reason:
                raise ValueError("Supply --reason and --evidence")
            s["blocker"] = dict(reason=a.reason, evidence=a.evidence)
        elif op == "finalize":
            self.finish(self.next_action())
        if op not in {"status", "next"} or a.thread:
            s["events"].append(dict(at=now(), action=op, evidence=a.evidence))
            save(self.path, s)
        pending = self.pending()
        phase = next(iter(pending), None)
        out = dict(
            id=s["workflow_id"],
            attempt=s["attempt"],
            mode=s["mode"],
            host=s["host"],
            threads=s["threads"],
            profile=s["profile"],
            next=self.next_action(),
            phase=phase,
            items=pending.get(phase, []),
            completed=len(s["completed"]),
            total=len(self.index["items"]),
        )
        session = s["threads"].get("parent")
        progress = progress_key(s, self.current)
        continuation = s.get("continuation", "manual")
        if session and op == "start":
            arm(session, {**s, "continuation": continuation}, progress)
        if session and op == "finalize":
            path = binding(session)
            if path.exists() and json.loads(path.read_text())["id"] == s["workflow_id"]:
                path.unlink()
        item = pending[phase][0] if phase else None
        out.update(
            item=item,
            remaining=sum(map(len, pending.values())),
            continuation=continuation,
            allow_routing=s.get("allow_routing", False),
        )
        role = None
        if out["next"] == "run_review":
            role = "reviewer"
        elif (
            out["next"] == "implement_item"
            and s["mode"] == "delegated"
            and not out["allow_routing"]
        ):
            role = "worker"
        if role:
            out["native_agent"] = dict(role=role, thread=s["threads"].get(role))
        if item:
            task = self.index["items"][item]
            out.update(plan_line=task["line"], targets=task["targets"])
        if op == "next" and continuation == "hook":
            out.update(
                parent=session, progress=progress, takeover=s.get("takeover", False)
            )
        if op == "start" and continuation == "goal":
            out["objective"] = (
                f"Implement {self.plan} via implement-plan, workflow {s['workflow_id']}. Complete all {len(self.index['items'])} items, required validation, review and finalization. Respect operator exclusions. Stop for verified blockers."
            )
        if op == "status" and session and binding(session).exists():
            active = json.loads(binding(session).read_text())
            if active["id"] == s["workflow_id"]:
                out["recovery"] = {
                    k: active.get(k) for k in ("stalls", "count", "paused")
                }
        if op == "complete-item" and phase != next(
            (k for k, v in self.index["phases"].items() if a.item in v), None
        ):
            out["compact_context"] = LIMITS["compact_after_phase"]
        if op in {"status", "validate", "finalize"}:
            out.update(
                artifacts=s["artifacts"],
                changed=self.changed(),
                cost=s.get("cost_summary"),
                blocker=s.get("blocker"),
            )
        return out


def main() -> int:
    """Parse one operation from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices="start next status run-item complete-item complete-phase exclude worker-exit reconcile scoped validate review block finalize".split(),
    )
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--id")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--mode", choices=["direct", "reviewed", "delegated"])
    parser.add_argument("--host", choices=["codex", "claude", "agy"])
    parser.add_argument("--profile", choices=list(CONFIG["profiles"]))
    parser.add_argument("--phase")
    parser.add_argument("--thread")
    parser.add_argument("--continuation", choices=["manual", "goal", "hook"])
    parser.add_argument(
        "--allow-routing", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--route", choices=["item", "escalated"], default="item")
    parser.add_argument(
        "--role", choices=["parent", "worker", "reviewer"], default="parent"
    )
    parser.add_argument(
        "--reason", choices=["permission", "dependency", "decision", "external"]
    )
    parser.add_argument("--evidence")
    parser.add_argument("--already-satisfied", action="store_true")
    parser.add_argument("--item")
    parser.add_argument("--reopen", nargs="*", default=[])
    parser.add_argument("--report", type=Path)
    try:
        result = Workflow(parser.parse_args()).run()
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    print(json.dumps(result, separators=(",", ":")))
    return int(
        result.get("status") in {"NO_CHECKS", "FAIL", "BLOCKED"}
        or result["next"] in {"failed", "blocked", "fix_validation", "fix_findings"}
    )


if __name__ == "__main__":
    raise SystemExit(main())

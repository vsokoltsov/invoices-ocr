"""Run deterministic worktree fingerprinting and two-tier workflow validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

IGNORED_PREFIXES = (".workflow/", "data/", ".venv/", ".git/")


@dataclass(frozen=True)
class WorktreeFingerprint:
    """Capture repository commit, diff digests, and untracked file hashes."""

    head_commit: str
    staged_diff_sha256: str
    unstaged_diff_sha256: str
    changed_files: list[str]
    untracked_hashes: dict[str, str]


@dataclass(frozen=True)
class CheckOutcome:
    """Store one deterministic validation command result."""

    name: str
    command: list[str]
    required: bool
    status: str
    exit_code: int | None
    duration_seconds: float
    stdout_log: str | None
    stderr_log: str | None


@dataclass(frozen=True)
class ValidationReport:
    """Summarize one validation or preflight execution."""

    schema_version: int
    workflow_id: str
    timestamp: str
    role: str
    mode: str
    status: str
    worktree_clean_across_run: bool
    fingerprint_before: WorktreeFingerprint
    fingerprint_after: WorktreeFingerprint
    checks: list[CheckOutcome]
    plan_path: str | None = None
    plan_sha256: str | None = None


class WorktreeInspector:
    """Inspect git state and select changed targets without scanning workflow logs."""

    def __init__(self, repo_root: Path, excluded_paths: tuple[str, ...] = ()) -> None:
        """Initialize the inspector for a repository root and optional exclusions."""
        self.repo_root = repo_root
        self.excluded_paths = excluded_paths

    def _is_excluded(self, relative_path: str) -> bool:
        """Return True when a relative path belongs to ignored or excluded prefixes."""
        normalized = relative_path.lstrip("./")
        if any(
            normalized == prefix.rstrip("/") or normalized.startswith(prefix)
            for prefix in IGNORED_PREFIXES
        ):
            return True
        return any(
            normalized == item.rstrip("/")
            or normalized.startswith(f"{item.rstrip('/')}/")
            for item in self.excluded_paths
        )

    def _git_bytes(self, args: list[str]) -> bytes:
        """Run a read-only git command and return raw stdout bytes."""
        completed = subprocess.run(
            ["git", *args],
            cwd=self.repo_root,
            capture_output=True,
            check=True,
        )
        return completed.stdout

    def fingerprint(self) -> WorktreeFingerprint:
        """Compute commit SHA, diff SHA-256 digests, and untracked object hashes."""
        head = self._git_bytes(["rev-parse", "HEAD"]).decode("utf-8").strip()
        staged_names = [
            path
            for path in self._git_bytes(["diff", "--cached", "--name-only", "-z"])
            .decode("utf-8")
            .split("\0")
            if path and not self._is_excluded(path)
        ]
        unstaged_names = [
            path
            for path in self._git_bytes(["diff", "--name-only", "-z"])
            .decode("utf-8")
            .split("\0")
            if path and not self._is_excluded(path)
        ]
        staged_diff = (
            self._git_bytes(["diff", "--cached", "--binary", "--", *staged_names])
            if staged_names
            else b""
        )
        unstaged_diff = (
            self._git_bytes(["diff", "--binary", "--", *unstaged_names])
            if unstaged_names
            else b""
        )
        untracked_raw = (
            self._git_bytes(["ls-files", "--others", "--exclude-standard", "-z"])
            .decode("utf-8")
            .split("\0")
        )
        untracked_files = sorted(
            path
            for path in untracked_raw
            if path
            and not self._is_excluded(path)
            and (self.repo_root / path).is_file()
        )
        untracked_hashes: dict[str, str] = {}
        for path in untracked_files:
            digest = (
                self._git_bytes(["hash-object", "--no-filters", "--", path])
                .decode("utf-8")
                .strip()
            )
            untracked_hashes[path] = digest
        changed = sorted(set(staged_names) | set(unstaged_names) | set(untracked_files))
        return WorktreeFingerprint(
            head_commit=head,
            staged_diff_sha256=hashlib.sha256(staged_diff).hexdigest(),
            unstaged_diff_sha256=hashlib.sha256(unstaged_diff).hexdigest(),
            changed_files=[
                path for path in changed if (self.repo_root / path).exists()
            ],
            untracked_hashes=untracked_hashes,
        )

    def select_test_targets(self, changed_files: list[str]) -> list[str]:
        """Map changed source and test paths to existing pytest files."""
        targets: set[str] = set()
        tests_root = self.repo_root / "tests"
        for path in changed_files:
            candidate = Path(path)
            if path.startswith("tests/") and path.endswith(".py"):
                if (self.repo_root / path).is_file():
                    targets.add(path)
                continue
            if candidate.suffix == ".py" and tests_root.is_dir():
                test_name = f"test_{candidate.stem}.py"
                for match in tests_root.rglob(test_name):
                    targets.add(str(match.relative_to(self.repo_root)))
        return sorted(targets)


class WorkflowValidator:
    """Execute preflight, scoped, or final checks and write compact JSON artifacts."""

    def __init__(
        self,
        repo_root: Path,
        workflow_id: str,
        workflow_dir: Path | None,
        inspector: WorktreeInspector,
        plan_path: str | None = None,
        plan_sha256: str | None = None,
    ) -> None:
        """Configure the validator with repository, workflow, and optional plan identity."""
        self.repo_root = repo_root
        self.workflow_id = workflow_id
        self.workflow_dir = workflow_dir
        self.inspector = inspector
        self.plan_path = plan_path
        self.plan_sha256 = plan_sha256

    @staticmethod
    def compute_plan_identity(plan_path: Path | None) -> tuple[str | None, str | None]:
        """Resolve a plan file path and compute its SHA-256 digest."""
        if plan_path is None:
            return None, None
        resolved = plan_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Plan file does not exist: {resolved}")
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        return str(resolved), digest

    def verify_plan_isolation(self) -> None:
        """Reject reusing a .workflow/<id> directory that belongs to a different plan hash."""
        if self.workflow_dir is None or self.plan_sha256 is None:
            return
        if not self.workflow_dir.is_dir():
            return
        recommended_id = f"plan-{self.plan_sha256[:8]}"
        state_file = self.workflow_dir / "native-state.json"
        candidates = [
            path
            for path in [
                state_file,
                *sorted(self.workflow_dir.glob("preflight-*.json")),
            ]
            if path.is_file()
        ]
        for artifact in candidates:
            try:
                payload = json.loads(artifact.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            recorded_sha = payload.get("plan_sha256")
            if isinstance(recorded_sha, str) and recorded_sha != self.plan_sha256:
                raise ValueError(
                    f"Workflow directory {self.workflow_dir} belongs to plan_sha256 "
                    f"{recorded_sha[:8]}, not current plan {self.plan_sha256[:8]}. "
                    f"Use a fresh workflow ID such as {recommended_id}."
                )
            if artifact == state_file and recorded_sha is None:
                raise ValueError(
                    f"Workflow directory {self.workflow_dir} contains legacy state without "
                    f"plan_sha256. Use a fresh workflow ID such as {recommended_id}."
                )

    def _next_attempt_dir(self, prefix: str) -> tuple[Path | None, Path | None]:
        """Allocate the next non-overlapping artifact path and log directory."""
        if self.workflow_dir is None:
            return None, None
        self.workflow_dir.mkdir(parents=True, exist_ok=True)
        index = 1
        while (self.workflow_dir / f"{prefix}-{index}.json").exists():
            index += 1
        json_path = self.workflow_dir / f"{prefix}-{index}.json"
        log_dir = self.workflow_dir / f"{prefix}-{index}"
        log_dir.mkdir(parents=True, exist_ok=True)
        return json_path, log_dir

    def _run_check(
        self,
        name: str,
        command: list[str],
        timeout_seconds: int,
        log_dir: Path | None,
    ) -> CheckOutcome:
        """Execute one deterministic check command and persist separate logs."""
        started = time.monotonic()
        stdout_path = log_dir / f"{name}.stdout" if log_dir is not None else None
        stderr_path = log_dir / f"{name}.stderr" if log_dir is not None else None
        try:
            completed = subprocess.run(
                command,
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            elapsed = round(time.monotonic() - started, 3)
            if stdout_path is not None:
                stdout_path.write_text(completed.stdout, encoding="utf-8")
            if stderr_path is not None:
                stderr_path.write_text(completed.stderr, encoding="utf-8")
            status = "PASS" if completed.returncode == 0 else "FAIL"
            return CheckOutcome(
                name=name,
                command=command,
                required=True,
                status=status,
                exit_code=completed.returncode,
                duration_seconds=elapsed,
                stdout_log=str(stdout_path) if stdout_path is not None else None,
                stderr_log=str(stderr_path) if stderr_path is not None else None,
            )
        except (subprocess.TimeoutExpired, OSError) as error:
            elapsed = round(time.monotonic() - started, 3)
            if stderr_path is not None:
                stderr_path.write_text(str(error), encoding="utf-8")
            return CheckOutcome(
                name=name,
                command=command,
                required=True,
                status="BLOCKED",
                exit_code=None,
                duration_seconds=elapsed,
                stdout_log=str(stdout_path) if stdout_path is not None else None,
                stderr_log=str(stderr_path) if stderr_path is not None else None,
            )

    def _build_commands(
        self,
        mode: str,
        changed_files: list[str],
        explicit_files: list[str],
    ) -> list[tuple[str, list[str], int]]:
        """Assemble the check command list for the selected validation tier."""
        if mode in {"fingerprint", "preflight"}:
            return []
        active = explicit_files or changed_files
        py_files = [path for path in active if path.endswith(".py")]
        sh_files = [path for path in active if path.endswith(".sh")]
        commands: list[tuple[str, list[str], int]] = []

        if mode == "scoped":
            if py_files:
                commands.append(
                    ("ruff_check", ["uv", "run", "ruff", "check", *py_files], 300)
                )
                commands.append(
                    (
                        "ruff_format",
                        ["uv", "run", "ruff", "format", "--check", *py_files],
                        300,
                    )
                )
                commands.append(
                    ("ty_check", ["uv", "run", "ty", "check", *py_files], 300)
                )
            if sh_files:
                commands.append(("shell_syntax", ["bash", "-n", *sh_files], 120))
            test_targets = self.inspector.select_test_targets(active)
            if test_targets:
                commands.append(
                    ("pytest_scoped", ["uv", "run", "pytest", "-q", *test_targets], 600)
                )
            return commands

        # Final mode: check changed file formatting (avoiding unrelated legacy format diffs),
        # full lint, full type check, changed shell syntax, and one full pytest suite.
        commands.append(("ruff_check", ["uv", "run", "ruff", "check", "."], 300))
        if py_files:
            commands.append(
                (
                    "ruff_format_changed",
                    ["uv", "run", "ruff", "format", "--check", *py_files],
                    300,
                )
            )
        commands.append(("ty_check", ["uv", "run", "ty", "check", "."], 300))
        if sh_files:
            commands.append(("shell_syntax", ["bash", "-n", *sh_files], 120))
        commands.append(("pytest_full", ["uv", "run", "pytest", "-q"], 900))
        return commands

    def run(
        self, mode: str, explicit_files: list[str]
    ) -> tuple[ValidationReport, Path | None]:
        """Run the requested mode, verify worktree stability, and write artifacts."""
        self.verify_plan_isolation()
        before = self.inspector.fingerprint()
        prefix = "preflight" if mode == "preflight" else "validation"
        json_path, log_dir = (
            (None, None) if mode == "fingerprint" else self._next_attempt_dir(prefix)
        )
        specs = self._build_commands(mode, before.changed_files, explicit_files)
        outcomes = [
            self._run_check(name, cmd, timeout_seconds, log_dir)
            for name, cmd, timeout_seconds in specs
        ]
        after = self.inspector.fingerprint()
        stable = before == after
        if not stable:
            overall = "BLOCKED"
        elif any(item.status == "BLOCKED" for item in outcomes):
            overall = "BLOCKED"
        elif any(item.status == "FAIL" for item in outcomes):
            overall = "FAIL"
        else:
            overall = "PASS"

        report = ValidationReport(
            schema_version=1,
            workflow_id=self.workflow_id,
            timestamp=datetime.now(UTC).isoformat(),
            role="validation",
            mode=mode,
            status=overall,
            worktree_clean_across_run=stable,
            fingerprint_before=before,
            fingerprint_after=after,
            checks=outcomes,
            plan_path=self.plan_path,
            plan_sha256=self.plan_sha256,
        )
        if json_path is not None:
            with json_path.open("w", encoding="utf-8") as handle:
                json.dump(asdict(report), handle, indent=2)
        return report, json_path


class ValidationCLI:
    """Parse CLI arguments and print a compact summary for the parent session."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        """Create the argument parser for workflow validation."""
        parser = argparse.ArgumentParser(
            description="Run deterministic worktree fingerprinting and two-tier checks."
        )
        parser.add_argument(
            "--mode",
            choices=("fingerprint", "preflight", "scoped", "final"),
            required=True,
            help="Select fingerprint-only, preflight snapshot, scoped loop checks, or final full gate.",
        )
        parser.add_argument(
            "--repo-root",
            type=Path,
            default=Path.cwd(),
            help="Repository root path.",
        )
        parser.add_argument(
            "--workflow-id",
            default="local",
            help="Workflow identifier recorded in JSON artifacts.",
        )
        parser.add_argument(
            "--workflow-dir",
            type=Path,
            default=None,
            help="Optional .workflow/<id> directory for versioned JSON and logs.",
        )
        parser.add_argument(
            "--plan-path",
            type=Path,
            default=None,
            help="Optional plan file path used to compute plan_sha256 and enforce run isolation.",
        )
        parser.add_argument(
            "--exclude",
            nargs="*",
            default=(),
            help="Pre-existing user paths excluded from formatting and target selection.",
        )
        parser.add_argument(
            "--files",
            nargs="*",
            default=(),
            help="Explicit relative paths to check instead of auto-detected git changes.",
        )
        return parser

    @classmethod
    def main(cls, argv: list[str] | None = None) -> int:
        """Run the selected mode and emit a token-compact JSON summary."""
        args = cls.build_parser().parse_args(argv)
        repo_root = args.repo_root.resolve()
        try:
            resolved_plan, plan_sha256 = WorkflowValidator.compute_plan_identity(
                args.plan_path
            )
        except FileNotFoundError as error:
            sys.stderr.write(f"{error}\n")
            return 2

        workflow_id = args.workflow_id
        if workflow_id == "local" and plan_sha256 is not None:
            workflow_id = f"plan-{plan_sha256[:8]}"

        if args.workflow_dir is not None:
            workflow_dir: Path | None = args.workflow_dir.resolve()
        elif plan_sha256 is not None and args.mode != "fingerprint":
            workflow_dir = (repo_root / ".workflow" / workflow_id).resolve()
        else:
            workflow_dir = None

        inspector = WorktreeInspector(repo_root, tuple(args.exclude))
        validator = WorkflowValidator(
            repo_root=repo_root,
            workflow_id=workflow_id,
            workflow_dir=workflow_dir,
            inspector=inspector,
            plan_path=resolved_plan,
            plan_sha256=plan_sha256,
        )
        try:
            report, artifact_path = validator.run(args.mode, list(args.files))
        except ValueError as error:
            sys.stderr.write(f"{error}\n")
            return 2

        compact_summary = {
            "workflow_id": report.workflow_id,
            "workflow_dir": str(workflow_dir) if workflow_dir is not None else None,
            "plan_path": report.plan_path,
            "plan_sha256": report.plan_sha256,
            "mode": report.mode,
            "status": report.status,
            "worktree_clean_across_run": report.worktree_clean_across_run,
            "head_commit": report.fingerprint_after.head_commit,
            "staged_diff_sha256": report.fingerprint_after.staged_diff_sha256,
            "unstaged_diff_sha256": report.fingerprint_after.unstaged_diff_sha256,
            "changed_files_count": len(report.fingerprint_after.changed_files),
            "changed_files": report.fingerprint_after.changed_files,
            "artifact": str(artifact_path) if artifact_path is not None else None,
            "checks": [
                {
                    "name": item.name,
                    "status": item.status,
                    "exit_code": item.exit_code,
                    "duration_seconds": item.duration_seconds,
                    "stderr_log": item.stderr_log if item.status != "PASS" else None,
                    "stdout_log": item.stdout_log if item.status != "PASS" else None,
                }
                for item in report.checks
            ],
        }
        sys.stdout.write(json.dumps(compact_summary, indent=2) + "\n")
        return 0 if report.status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(ValidationCLI.main())

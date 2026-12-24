"""Calculate token usage and API-equivalent USD cost for workflow and subagent runs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

WORKFLOW_MENTION_RE = re.compile(r"\.workflow/([A-Za-z0-9_.-]+)")


@dataclass(frozen=True)
class ModelRate:
    """Define USD prices per one million tokens for one model tier."""

    uncached_in_per_1m: float
    cached_in_per_1m: float
    out_per_1m: float
    tier_label: str


DEFAULT_MODEL_RATES: tuple[tuple[str, ModelRate], ...] = (
    ("gpt-6-luna", ModelRate(0.40, 0.04, 1.60, "codex-economy")),
    ("gpt-6.1-terra", ModelRate(1.50, 0.15, 6.00, "codex-balanced")),
    ("gpt-6.1-sol", ModelRate(2.50, 0.25, 10.00, "codex-flagship")),
    ("gpt-6.2-sol", ModelRate(3.00, 0.30, 12.00, "codex-flagship-plus")),
    ("gpt-6.2-astra", ModelRate(5.00, 0.50, 20.00, "codex-frontier")),
    ("o4-mini", ModelRate(1.10, 0.275, 4.40, "openai-o4-mini")),
    ("o3", ModelRate(2.00, 0.50, 8.00, "openai-o3")),
    ("gpt-5-mini", ModelRate(0.25, 0.025, 2.00, "openai-gpt5-mini")),
    ("gpt-5", ModelRate(1.25, 0.125, 10.00, "openai-gpt5")),
    ("gemini-4-hydrogen", ModelRate(0.30, 0.03, 2.50, "agy-hydrogen")),
    ("gemini-4-carbon", ModelRate(1.25, 0.125, 10.00, "agy-carbon")),
    ("gemini-4-neon", ModelRate(2.50, 0.25, 15.00, "agy-neon")),
    (
        "deepseek-v4.1-flash-fast",
        ModelRate(0.30, 0.006, 1.20, "opencode-deepseek-v4.1-flash-fast"),
    ),
    (
        "deepseek-v4.1-flash",
        ModelRate(0.15, 0.003, 0.60, "opencode-deepseek-v4.1-flash"),
    ),
    ("deepseek-v4-pro", ModelRate(0.66, 0.022, 1.98, "opencode-deepseek-v4-pro")),
    ("glm-5.3-flash", ModelRate(0.15, 0.03, 0.50, "opencode-glm-5.3-flash")),
    ("glm-5.4", ModelRate(1.40, 0.26, 4.40, "opencode-glm-5.4")),
    ("kimi-k3.1-pro", ModelRate(2.00, 0.20, 10.00, "opencode-kimi-k3.1-pro")),
    ("qwen4-max", ModelRate(1.50, 0.075, 4.50, "opencode-qwen4-max")),
    ("flash", ModelRate(0.30, 0.03, 2.50, "gemini-flash")),
    ("pro", ModelRate(1.25, 0.125, 10.00, "gemini-pro")),
    ("haiku", ModelRate(1.00, 0.10, 5.00, "claude-haiku")),
    ("sonnet", ModelRate(3.00, 0.30, 15.00, "claude-sonnet")),
    ("opus", ModelRate(5.00, 0.50, 25.00, "claude-opus")),
)
FALLBACK_RATE = ModelRate(2.50, 0.25, 10.00, "fallback-estimate")


class PricingBook:
    """Resolve model names to per-million-token USD pricing rules."""

    def __init__(self, overrides: dict[str, ModelRate] | None = None) -> None:
        """Create a pricing lookup with optional exact or prefix overrides."""
        self.overrides = overrides or {}

    @classmethod
    def from_json_file(cls, path: Path | None) -> PricingBook:
        """Load optional custom pricing rules from a JSON file.

        Expected JSON schema:
            {"model-prefix": {"in": 2.5, "cached": 0.25, "out": 10.0}}
        """
        if path is None:
            return cls()
        with path.open(encoding="utf-8") as handle:
            raw = json.load(handle)
        overrides = {
            str(key).lower(): ModelRate(
                float(val["in"]),
                float(val.get("cached", float(val["in"]) * 0.1)),
                float(val["out"]),
                "custom-override",
            )
            for key, val in raw.items()
        }
        return cls(overrides)

    def resolve(self, model_name: str) -> ModelRate:
        """Match a model identifier to its configured rate or the fallback rate."""
        lowered = model_name.lower()
        for prefix, rate in self.overrides.items():
            if lowered == prefix or prefix in lowered:
                return rate
        for prefix, rate in DEFAULT_MODEL_RATES:
            if prefix in lowered:
                return rate
        return FALLBACK_RATE

    def cost_usd(
        self, model_name: str, uncached_in: int, cached_in: int, output: int
    ) -> float:
        """Compute USD cost for one token bucket."""
        rate = self.resolve(model_name)
        return (
            uncached_in * rate.uncached_in_per_1m
            + cached_in * rate.cached_in_per_1m
            + output * rate.out_per_1m
        ) / 1_000_000.0


@dataclass(frozen=True)
class TurnUsage:
    """Record one billable LLM response step."""

    timestamp: float | None
    model: str
    effort: str | None
    uncached_in: int
    cached_in: int
    output: int
    reasoning_out: int


@dataclass
class AgentThread:
    """Hold metadata and turn-level token events for one parent or child session."""

    host: str
    thread_id: str
    log_path: str
    parent_id: str | None = None
    role: str = "session"
    is_subagent: bool = False
    cwd: str | None = None
    touches_repo: bool = False
    mentioned_workflows: set[str] = field(default_factory=set)
    turns: list[TurnUsage] = field(default_factory=list)


@dataclass(frozen=True)
class WorkflowWindow:
    """Capture the filesystem time span and saved subagent count for one .workflow run."""

    workflow_id: str
    start_ts: float
    end_ts: float
    saved_worker_artifacts: int
    saved_review_artifacts: int


@dataclass
class BucketSummary:
    """Accumulate token and USD totals for a workflow, thread, or model."""

    turns: int = 0
    uncached_in: int = 0
    cached_in: int = 0
    output: int = 0
    reasoning_out: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Return total prompt plus output tokens processed."""
        return self.uncached_in + self.cached_in + self.output

    def add_turn(self, turn: TurnUsage, pricing: PricingBook) -> None:
        """Add one turn's tokens and USD cost into this summary."""
        self.turns += 1
        self.uncached_in += turn.uncached_in
        self.cached_in += turn.cached_in
        self.output += turn.output
        self.reasoning_out += turn.reasoning_out
        self.cost_usd += pricing.cost_usd(
            turn.model, turn.uncached_in, turn.cached_in, turn.output
        )


class TimestampParser:
    """Convert ISO-8601 timestamps into POSIX seconds."""

    @staticmethod
    def parse(value: Any) -> float | None:
        """Return UTC epoch seconds for an ISO timestamp string or numeric epoch."""
        if isinstance(value, (int, float)):
            return float(value)
        if not isinstance(value, str) or not value:
            return None
        normalized = value.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()


class WorkflowDirectoryScanner:
    """Discover .workflow/<id> run directories and their active UTC windows."""

    IGNORED_SUBDIRS = ("calibration-tree", "signals-tree")

    def __init__(self, workflow_root: Path) -> None:
        """Store the .workflow directory path."""
        self.workflow_root = workflow_root

    def scan(self) -> dict[str, WorkflowWindow]:
        """Return workflow windows keyed by workflow directory name."""
        windows: dict[str, WorkflowWindow] = {}
        if not self.workflow_root.is_dir():
            return windows
        for entry in sorted(self.workflow_root.iterdir()):
            if not entry.is_dir():
                continue
            files = [
                path
                for path in entry.rglob("*")
                if path.is_file()
                and path.name != "cost.json"
                and not any(ignored in path.parts for ignored in self.IGNORED_SUBDIRS)
            ]
            if not files:
                continue
            mtimes = [path.stat().st_mtime for path in files]
            timestamps = list(mtimes)
            for json_file in entry.glob("*.json"):
                if json_file.name == "cost.json":
                    continue
                try:
                    payload = json.loads(json_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(payload, dict):
                    for key in ("timestamp", "started", "finished"):
                        parsed = TimestampParser.parse(payload.get(key))
                        if parsed is not None:
                            timestamps.append(parsed)
            workers = sum(
                1
                for path in entry.iterdir()
                if path.name.startswith(("worker-", "fix-", "docs-fix-"))
            )
            reviews = sum(
                1
                for path in entry.iterdir()
                if "review" in path.name and path.suffix == ".json"
            )
            state_path = entry / "native-state.json"
            if state_path.exists():
                state = json.loads(state_path.read_text())
                start = TimestampParser.parse(state.get("started_at"))
                end = TimestampParser.parse(state.get("finished_at"))
                if start is not None:
                    timestamps = [start, end or datetime.now(UTC).timestamp()]
            windows[entry.name] = WorkflowWindow(
                workflow_id=entry.name,
                start_ts=min(timestamps),
                end_ts=max(timestamps),
                saved_worker_artifacts=workers,
                saved_review_artifacts=reviews,
            )
        return windows


class CodexLogParser:
    """Parse Codex CLI rollout-*.jsonl session and subagent transcripts."""

    def __init__(
        self, sessions_root: Path, repo_root: Path, known_workflows: set[str]
    ) -> None:
        """Configure the parser with ~/.codex/sessions and the target repository root."""
        self.sessions_root = sessions_root
        self.repo_str = str(repo_root)
        self.known_workflows = known_workflows

    @staticmethod
    def _extract_subagent_link(
        source: Any, payload: dict[str, Any]
    ) -> tuple[bool, str | None, str]:
        """Extract subagent status, parent thread ID, and role label from session_meta."""
        parent_id = payload.get("parent_thread_id")
        role = str(payload.get("agent_role") or payload.get("role") or "session")
        if isinstance(source, dict) and "subagent" in source:
            sub = source["subagent"]
            if isinstance(sub, dict):
                spawn = sub.get("thread_spawn", sub)
                if isinstance(spawn, dict):
                    parent_id = spawn.get("parent_thread_id", parent_id)
                    role = str(
                        spawn.get("agent_role") or spawn.get("agent_nickname") or role
                    )
            return True, str(parent_id) if parent_id else None, role
        if parent_id:
            return True, str(parent_id), role
        return False, None, role

    def parse_all(self) -> tuple[list[AgentThread], list[str]]:
        """Parse all accessible Codex rollout files and return threads plus warnings."""
        threads: list[AgentThread] = []
        warnings: list[str] = []
        try:
            if not self.sessions_root.exists():
                return threads, warnings
            rollout_files = sorted(self.sessions_root.rglob("rollout-*.jsonl"))
        except OSError as error:
            warnings.append(
                f"Cannot scan Codex sessions at {self.sessions_root}: {error}"
            )
            return threads, warnings

        for path in rollout_files:
            thread = self._parse_file(path, warnings)
            if thread is not None and thread.turns:
                threads.append(thread)
        return threads, warnings

    def _parse_file(self, path: Path, warnings: list[str]) -> AgentThread | None:
        """Parse one Codex rollout-*.jsonl file using cumulative token deltas."""
        thread = AgentThread(host="codex", thread_id=path.stem, log_path=str(path))
        current_model = "codex-unknown"
        current_effort: str | None = None
        prev_totals = (0, 0, 0, 0)

        try:
            with path.open(encoding="utf-8") as handle:
                for raw_line in handle:
                    if not raw_line.strip():
                        continue
                    if self.repo_str in raw_line:
                        thread.touches_repo = True
                    for match in WORKFLOW_MENTION_RE.findall(raw_line):
                        if match in self.known_workflows:
                            thread.mentioned_workflows.add(match)
                    try:
                        record = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    rec_type = record.get("type")
                    payload = (
                        record.get("payload")
                        if isinstance(record.get("payload"), dict)
                        else record
                    )
                    ts = TimestampParser.parse(
                        record.get("timestamp") or payload.get("timestamp")
                    )

                    if rec_type == "session_meta":
                        thread.thread_id = str(payload.get("id") or thread.thread_id)
                        cwd = payload.get("cwd")
                        if isinstance(cwd, str):
                            thread.cwd = cwd
                            if cwd.startswith(self.repo_str):
                                thread.touches_repo = True
                        is_sub, parent_id, role = self._extract_subagent_link(
                            payload.get("source"), payload
                        )
                        thread.is_subagent = is_sub
                        thread.parent_id = parent_id
                        thread.role = role
                    elif rec_type == "turn_context":
                        if payload.get("model"):
                            current_model = str(payload["model"])
                        effort = payload.get("effort") or payload.get(
                            "reasoning_effort"
                        )
                        if not effort and isinstance(
                            payload.get("collaboration_mode"), dict
                        ):
                            settings = payload["collaboration_mode"].get("settings", {})
                            if isinstance(settings, dict):
                                effort = settings.get("reasoning_effort")
                        if effort:
                            current_effort = str(effort)
                    elif (
                        rec_type == "event_msg" or payload.get("type") == "token_count"
                    ):
                        if payload.get("type") != "token_count":
                            continue
                        info = payload.get("info")
                        if not isinstance(info, dict):
                            continue
                        totals = info.get("total_token_usage")
                        last = info.get("last_token_usage")
                        if isinstance(totals, dict):
                            t_in = int(totals.get("input_tokens", 0))
                            t_cache = int(totals.get("cached_input_tokens", 0))
                            t_out = int(totals.get("output_tokens", 0))
                            t_reason = int(totals.get("reasoning_output_tokens", 0))
                            d_in = t_in - prev_totals[0]
                            d_cache = t_cache - prev_totals[1]
                            d_out = t_out - prev_totals[2]
                            d_reason = t_reason - prev_totals[3]
                            prev_totals = (t_in, t_cache, t_out, t_reason)
                            if d_in == 0 and d_out == 0:
                                continue
                            if d_in < 0 or d_out < 0:
                                source_usage = (
                                    last if isinstance(last, dict) else totals
                                )
                                d_in = int(source_usage.get("input_tokens", 0))
                                d_cache = int(
                                    source_usage.get("cached_input_tokens", 0)
                                )
                                d_out = int(source_usage.get("output_tokens", 0))
                                d_reason = int(
                                    source_usage.get("reasoning_output_tokens", 0)
                                )
                        elif isinstance(last, dict):
                            d_in = int(last.get("input_tokens", 0))
                            d_cache = int(last.get("cached_input_tokens", 0))
                            d_out = int(last.get("output_tokens", 0))
                            d_reason = int(last.get("reasoning_output_tokens", 0))
                        else:
                            continue
                        uncached = max(0, d_in - max(0, d_cache))
                        thread.turns.append(
                            TurnUsage(
                                timestamp=ts,
                                model=current_model,
                                effort=current_effort,
                                uncached_in=uncached,
                                cached_in=max(0, d_cache),
                                output=max(0, d_out),
                                reasoning_out=max(0, d_reason),
                            )
                        )
        except OSError as error:
            warnings.append(f"Cannot read Codex log {path}: {error}")
            return None
        return thread


class AntigravityLogParser:
    """Parse Antigravity brain/<id>/.system_generated/logs/transcript.jsonl files."""

    SENDER_RE = re.compile(r"sender=([0-9a-fA-F-]{36})")

    def __init__(
        self, brain_root: Path, repo_root: Path, known_workflows: set[str]
    ) -> None:
        """Configure the parser with the Antigravity brain directory and repository path."""
        self.brain_root = brain_root
        self.repo_str = str(repo_root)
        self.known_workflows = known_workflows

    def parse_all(self) -> tuple[list[AgentThread], list[str]]:
        """Parse all accessible Antigravity conversation transcripts."""
        threads: list[AgentThread] = []
        warnings: list[str] = []
        try:
            if not self.brain_root.exists():
                return threads, warnings
            conv_dirs = sorted(
                path for path in self.brain_root.iterdir() if path.is_dir()
            )
        except OSError as error:
            warnings.append(
                f"Cannot list Antigravity brain dir {self.brain_root}: {error}"
            )
            return threads, warnings

        role_by_child: dict[str, tuple[str, str]] = {}
        for conv_dir in conv_dirs:
            transcript = conv_dir / ".system_generated/logs/transcript.jsonl"
            try:
                if not transcript.is_file():
                    continue
            except OSError as error:
                warnings.append(f"Cannot stat {transcript}: {error}")
                continue
            thread = self._parse_transcript(
                conv_dir.name, transcript, role_by_child, warnings
            )
            if thread is not None and thread.turns:
                threads.append(thread)

        for thread in threads:
            if thread.thread_id in role_by_child:
                parent_id, role = role_by_child[thread.thread_id]
                thread.is_subagent = True
                thread.parent_id = thread.parent_id or parent_id
                thread.role = role
        return threads, warnings

    def _parse_transcript(
        self,
        conv_id: str,
        path: Path,
        role_by_child: dict[str, tuple[str, str]],
        warnings: list[str],
    ) -> AgentThread | None:
        """Parse one Antigravity transcript.jsonl file."""
        thread = AgentThread(host="antigravity", thread_id=conv_id, log_path=str(path))
        pending_roles: list[str] = []
        try:
            with path.open(encoding="utf-8") as handle:
                for index, raw_line in enumerate(handle):
                    if not raw_line.strip():
                        continue
                    if self.repo_str in raw_line:
                        thread.touches_repo = True
                    for match in WORKFLOW_MENTION_RE.findall(raw_line):
                        if match in self.known_workflows:
                            thread.mentioned_workflows.add(match)
                    try:
                        record = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue

                    if index == 0 and record.get("type") == "SYSTEM_MESSAGE":
                        content = str(record.get("content", ""))
                        sender_match = self.SENDER_RE.search(content)
                        if sender_match:
                            thread.is_subagent = True
                            thread.parent_id = sender_match.group(1)
                            thread.role = "subagent"

                    for call in record.get("tool_calls", []) or []:
                        if (
                            isinstance(call, dict)
                            and call.get("name") == "invoke_subagent"
                        ):
                            args = call.get("args", {})
                            if isinstance(args, dict):
                                role = str(args.get("Role", "subagent")).strip('"')
                                pending_roles.append(role)

                    content = record.get("content")
                    if isinstance(content, str) and '"conversationId"' in content:
                        for cid_match in re.findall(
                            r'"conversationId"\s*:\s*"([0-9a-fA-F-]{36})"', content
                        ):
                            assigned_role = (
                                pending_roles.pop(0) if pending_roles else "subagent"
                            )
                            role_by_child[cid_match] = (conv_id, assigned_role)

                    if "input_tokens" in record or "output_tokens" in record:
                        ts = TimestampParser.parse(record.get("created_at"))
                        model = str(record.get("model") or "agy-unknown")
                        # In Antigravity transcript.jsonl, input_tokens is already uncached input.
                        uncached = int(record.get("input_tokens", 0))
                        cached = int(record.get("cache_read_tokens", 0))
                        out = int(record.get("output_tokens", 0))
                        thread.turns.append(
                            TurnUsage(
                                timestamp=ts,
                                model=model,
                                effort=None,
                                uncached_in=max(0, uncached),
                                cached_in=max(0, cached),
                                output=max(0, out),
                                reasoning_out=0,
                            )
                        )
        except OSError as error:
            warnings.append(f"Cannot read Antigravity transcript {path}: {error}")
            return None
        return thread


class ClaudeLogParser:
    """Parse Claude Code ~/.claude/projects/<slug>/*.jsonl transcripts when present."""

    def __init__(
        self, claude_root: Path, repo_root: Path, known_workflows: set[str]
    ) -> None:
        """Configure the parser with ~/.claude/projects and the repository path."""
        self.claude_root = claude_root
        self.repo_str = str(repo_root)
        self.known_workflows = known_workflows

    def parse_all(self) -> tuple[list[AgentThread], list[str]]:
        """Parse accessible Claude Code project and subagent JSONL transcripts."""
        threads: list[AgentThread] = []
        warnings: list[str] = []
        try:
            if not self.claude_root.exists():
                return threads, warnings
            jsonl_files = sorted(self.claude_root.rglob("*.jsonl"))
        except OSError as error:
            warnings.append(f"Cannot scan Claude logs at {self.claude_root}: {error}")
            return threads, warnings

        for path in jsonl_files:
            thread = self._parse_file(path, warnings)
            if thread is not None and thread.turns:
                threads.append(thread)
        return threads, warnings

    def _parse_file(self, path: Path, warnings: list[str]) -> AgentThread | None:
        """Parse one Claude Code transcript JSONL file."""
        is_sub = "subagents" in path.parts
        parent_id = path.parent.parent.name if is_sub else None
        thread = AgentThread(
            host="claude",
            thread_id=path.stem,
            log_path=str(path),
            parent_id=parent_id,
            role="subagent" if is_sub else "session",
            is_subagent=is_sub,
        )
        try:
            with path.open(encoding="utf-8") as handle:
                for raw_line in handle:
                    if not raw_line.strip():
                        continue
                    if self.repo_str in raw_line:
                        thread.touches_repo = True
                    for match in WORKFLOW_MENTION_RE.findall(raw_line):
                        if match in self.known_workflows:
                            thread.mentioned_workflows.add(match)
                    try:
                        record = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    cwd = record.get("cwd")
                    if isinstance(cwd, str) and cwd.startswith(self.repo_str):
                        thread.cwd = cwd
                        thread.touches_repo = True
                    msg = record.get("message")
                    if not isinstance(msg, dict):
                        continue
                    usage = msg.get("usage")
                    if not isinstance(usage, dict):
                        continue
                    ts = TimestampParser.parse(record.get("timestamp"))
                    model = str(msg.get("model") or "claude-unknown")
                    uncached = int(usage.get("input_tokens", 0)) + int(
                        usage.get("cache_creation_input_tokens", 0)
                    )
                    cached = int(usage.get("cache_read_input_tokens", 0))
                    out = int(usage.get("output_tokens", 0))
                    thread.turns.append(
                        TurnUsage(
                            timestamp=ts,
                            model=model,
                            effort=None,
                            uncached_in=max(0, uncached),
                            cached_in=max(0, cached),
                            output=max(0, out),
                            reasoning_out=0,
                        )
                    )
        except OSError as error:
            warnings.append(f"Cannot read Claude log {path}: {error}")
            return None
        return thread


class PiLogParser:
    """Parse Pi coding agent ~/.pi/agent/sessions/**/*.jsonl transcripts."""

    def __init__(
        self, pi_root: Path, repo_root: Path, known_workflows: set[str]
    ) -> None:
        """Configure the parser with ~/.pi/agent/sessions and the repository path."""
        self.pi_root = pi_root
        self.repo_str = str(repo_root)
        self.known_workflows = known_workflows

    def parse_all(self) -> tuple[list[AgentThread], list[str]]:
        """Parse all accessible Pi session JSONL files and return threads plus warnings."""
        threads: list[AgentThread] = []
        warnings: list[str] = []
        try:
            if not self.pi_root.exists():
                return threads, warnings
            jsonl_files = sorted(self.pi_root.rglob("*.jsonl"))
        except OSError as error:
            warnings.append(f"Cannot scan Pi sessions at {self.pi_root}: {error}")
            return threads, warnings

        for path in jsonl_files:
            thread = self._parse_file(path, warnings)
            if thread is not None and thread.turns:
                threads.append(thread)
        return threads, warnings

    def _parse_file(self, path: Path, warnings: list[str]) -> AgentThread | None:
        """Parse one Pi session JSONL file."""
        thread = AgentThread(host="pi", thread_id=path.stem, log_path=str(path))
        current_model = "pi-unknown"
        current_provider: str | None = None
        current_effort: str | None = None

        try:
            with path.open(encoding="utf-8") as handle:
                for raw_line in handle:
                    if not raw_line.strip():
                        continue
                    if self.repo_str in raw_line:
                        thread.touches_repo = True
                    for match in WORKFLOW_MENTION_RE.findall(raw_line):
                        if match in self.known_workflows:
                            thread.mentioned_workflows.add(match)
                    try:
                        record = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    rec_type = record.get("type")
                    if rec_type == "session":
                        if record.get("id"):
                            thread.thread_id = str(record["id"])
                        cwd = record.get("cwd")
                        if isinstance(cwd, str):
                            thread.cwd = cwd
                            if cwd.startswith(self.repo_str):
                                thread.touches_repo = True
                    elif rec_type == "model_change":
                        if record.get("provider"):
                            current_provider = str(record["provider"])
                        if record.get("modelId"):
                            current_model = str(record["modelId"])
                    elif rec_type == "thinking_level_change":
                        if record.get("thinkingLevel"):
                            current_effort = str(record["thinkingLevel"])
                    elif rec_type == "message":
                        msg = record.get("message")
                        if not isinstance(msg, dict) or msg.get("role") != "assistant":
                            continue
                        usage = msg.get("usage")
                        if not isinstance(usage, dict):
                            continue
                        ts = TimestampParser.parse(
                            record.get("timestamp") or msg.get("timestamp")
                        )
                        provider = str(msg.get("provider") or current_provider or "")
                        model_id = str(msg.get("model") or current_model)
                        model = f"{provider}/{model_id}" if provider else model_id
                        effort = (
                            str(msg["thinkingLevel"])
                            if msg.get("thinkingLevel")
                            else current_effort
                        )
                        uncached = int(usage.get("input", 0)) + int(
                            usage.get("cacheWrite", 0)
                        )
                        cached = int(usage.get("cacheRead", 0))
                        out = int(usage.get("output", 0))
                        reasoning = int(usage.get("reasoning", 0))
                        thread.turns.append(
                            TurnUsage(
                                timestamp=ts,
                                model=model,
                                effort=effort,
                                uncached_in=max(0, uncached),
                                cached_in=max(0, cached),
                                output=max(0, out),
                                reasoning_out=max(0, reasoning),
                            )
                        )
        except OSError as error:
            warnings.append(f"Cannot read Pi log {path}: {error}")
            return None
        return thread


@dataclass
class WorkflowCostRow:
    """Summarize total token usage and USD cost for one .workflow/<id> run."""

    workflow_id: str
    hosts: set[str] = field(default_factory=set)
    parent_threads: set[str] = field(default_factory=set)
    subagent_threads: set[str] = field(default_factory=set)
    saved_worker_artifacts: int = 0
    saved_review_artifacts: int = 0
    summary: BucketSummary = field(default_factory=BucketSummary)
    thread_details: list[dict[str, Any]] = field(default_factory=list)


class WorkflowCostAggregator:
    """Attribute repository sessions and nested subagents to .workflow/<id> runs."""

    PRE_START_MARGIN_SECONDS = 600.0
    POST_END_MARGIN_SECONDS = 180.0

    def __init__(
        self,
        windows: dict[str, WorkflowWindow],
        pricing: PricingBook,
    ) -> None:
        """Initialize the aggregator with scanned workflow windows and pricing."""
        self.windows = windows
        self.pricing = pricing

    def _filter_repo_threads(self, threads: list[AgentThread]) -> list[AgentThread]:
        """Keep threads that touch the repository or descend from a repository parent."""
        by_id = {thread.thread_id: thread for thread in threads}
        kept: list[AgentThread] = []
        for thread in threads:
            if thread.touches_repo or thread.mentioned_workflows:
                kept.append(thread)
                continue
            parent = by_id.get(thread.parent_id or "")
            if parent is not None and (
                parent.touches_repo or parent.mentioned_workflows
            ):
                kept.append(thread)
        return kept

    def _match_subagent_workflow(self, thread: AgentThread) -> str | None:
        """Assign a subagent thread to a single workflow by mention or timestamp overlap."""
        if len(thread.mentioned_workflows) == 1:
            return next(iter(thread.mentioned_workflows))
        timed_turns = [
            turn.timestamp for turn in thread.turns if turn.timestamp is not None
        ]
        if not timed_turns:
            return next(iter(sorted(thread.mentioned_workflows)), None)
        mid_ts = (min(timed_turns) + max(timed_turns)) / 2.0
        candidates = (
            [
                self.windows[wid]
                for wid in thread.mentioned_workflows
                if wid in self.windows
            ]
            if thread.mentioned_workflows
            else list(self.windows.values())
        )
        best_id: str | None = None
        best_distance = float("inf")
        for window in candidates:
            low = window.start_ts - self.PRE_START_MARGIN_SECONDS
            high = window.end_ts + self.POST_END_MARGIN_SECONDS
            if low <= mid_ts <= high:
                distance = (
                    0.0
                    if window.start_ts <= mid_ts <= window.end_ts
                    else min(abs(mid_ts - window.start_ts), abs(mid_ts - window.end_ts))
                )
                if distance < best_distance:
                    best_distance = distance
                    best_id = window.workflow_id
        if best_id is not None:
            return best_id
        return next(iter(sorted(thread.mentioned_workflows)), None)

    def _match_turn_workflow(
        self,
        turn: TurnUsage,
        candidate_ids: set[str],
    ) -> str | None:
        """Match a parent turn timestamp to the closest active workflow window."""
        if turn.timestamp is None:
            return (
                next(iter(sorted(candidate_ids))) if len(candidate_ids) == 1 else None
            )
        pool = (
            [self.windows[wid] for wid in candidate_ids if wid in self.windows]
            if candidate_ids
            else list(self.windows.values())
        )
        best_id: str | None = None
        best_key = (float("inf"), float("inf"))
        for window in pool:
            if (
                window.start_ts - self.PRE_START_MARGIN_SECONDS
                <= turn.timestamp
                <= window.end_ts + self.POST_END_MARGIN_SECONDS
            ):
                outside_dist = (
                    0.0
                    if window.start_ts <= turn.timestamp <= window.end_ts
                    else min(
                        abs(turn.timestamp - window.start_ts),
                        abs(turn.timestamp - window.end_ts),
                    )
                )
                span = max(1.0, window.end_ts - window.start_ts)
                rank = (outside_dist, span)
                if rank < best_key:
                    best_key = rank
                    best_id = window.workflow_id
        return best_id

    def aggregate(
        self, all_threads: list[AgentThread]
    ) -> tuple[
        dict[str, WorkflowCostRow],
        WorkflowCostRow,
        dict[str, BucketSummary],
        BucketSummary,
    ]:
        """Group every repository turn into workflow rows, unattributed repo work, and model totals."""
        repo_threads = self._filter_repo_threads(all_threads)
        rows = {
            wid: WorkflowCostRow(
                workflow_id=wid,
                saved_worker_artifacts=win.saved_worker_artifacts,
                saved_review_artifacts=win.saved_review_artifacts,
            )
            for wid, win in sorted(self.windows.items())
        }
        other_row = WorkflowCostRow(workflow_id="<non-workflow-repo-sessions>")
        by_model: dict[str, BucketSummary] = {}
        grand_total = BucketSummary()

        # Propagate child workflow mentions up to their parent candidate set.
        parent_candidates: dict[str, set[str]] = {}
        subagent_assignment: dict[str, str | None] = {}
        for thread in repo_threads:
            if thread.is_subagent:
                wid = self._match_subagent_workflow(thread)
                subagent_assignment[thread.thread_id] = wid
                if wid and thread.parent_id:
                    parent_candidates.setdefault(thread.parent_id, set()).add(wid)

        for thread in repo_threads:
            if thread.is_subagent:
                wid = subagent_assignment.get(thread.thread_id)
                target = rows[wid] if wid and wid in rows else other_row
                target.hosts.add(thread.host)
                target.subagent_threads.add(thread.thread_id)
                thread_bucket = BucketSummary()
                models_seen: set[str] = set()
                efforts_seen: set[str] = set()
                for turn in thread.turns:
                    target.summary.add_turn(turn, self.pricing)
                    thread_bucket.add_turn(turn, self.pricing)
                    by_model.setdefault(turn.model, BucketSummary()).add_turn(
                        turn, self.pricing
                    )
                    grand_total.add_turn(turn, self.pricing)
                    models_seen.add(turn.model)
                    if turn.effort:
                        efforts_seen.add(turn.effort)
                target.thread_details.append(
                    {
                        "host": thread.host,
                        "thread_id": thread.thread_id,
                        "role": thread.role,
                        "is_subagent": True,
                        "models": sorted(models_seen),
                        "efforts": sorted(efforts_seen),
                        **asdict(thread_bucket),
                    }
                )
                continue

            # Parent session: attribute turns individually so multi-run chat sessions split cleanly.
            candidates = thread.mentioned_workflows | parent_candidates.get(
                thread.thread_id, set()
            )
            per_wf_buckets: dict[str, BucketSummary] = {}
            per_wf_models: dict[str, set[str]] = {}
            per_wf_efforts: dict[str, set[str]] = {}
            for turn in thread.turns:
                wid = self._match_turn_workflow(turn, candidates)
                key = wid if wid and wid in rows else other_row.workflow_id
                target = rows[wid] if wid and wid in rows else other_row
                target.hosts.add(thread.host)
                target.parent_threads.add(thread.thread_id)
                target.summary.add_turn(turn, self.pricing)
                per_wf_buckets.setdefault(key, BucketSummary()).add_turn(
                    turn, self.pricing
                )
                per_wf_models.setdefault(key, set()).add(turn.model)
                if turn.effort:
                    per_wf_efforts.setdefault(key, set()).add(turn.effort)
                by_model.setdefault(turn.model, BucketSummary()).add_turn(
                    turn, self.pricing
                )
                grand_total.add_turn(turn, self.pricing)

            for key, bucket in per_wf_buckets.items():
                target = rows[key] if key in rows else other_row
                target.thread_details.append(
                    {
                        "host": thread.host,
                        "thread_id": thread.thread_id,
                        "role": "parent",
                        "is_subagent": False,
                        "models": sorted(per_wf_models.get(key, set())),
                        "efforts": sorted(per_wf_efforts.get(key, set())),
                        **asdict(bucket),
                    }
                )

        return rows, other_row, by_model, grand_total


class CostReportFormatter:
    """Format workflow and model token costs as human-readable tables, compact lines, or JSON."""

    @staticmethod
    def resolve_workflow_status(
        rows: dict[str, WorkflowCostRow],
        grand_total: BucketSummary,
        warnings: list[str],
        workflow_filter: str | None,
    ) -> str:
        """Determine the report status for the selected workflow or repository summary."""
        if workflow_filter is not None:
            row = rows.get(workflow_filter)
            target_turns = row.summary.turns if row is not None else 0
            if warnings and target_turns == 0:
                return "sandbox_blocked_logs"
            if row is None:
                return "unknown_workflow"
            return "ok" if target_turns else "unavailable"
        if warnings and grand_total.turns == 0:
            return "sandbox_blocked_logs"
        return "ok"

    @classmethod
    def format_compact(
        cls,
        rows: dict[str, WorkflowCostRow],
        grand_total: BucketSummary,
        warnings: list[str],
        workflow_filter: str | None,
        json_out: Path | None,
    ) -> str:
        """Render a single-line cost summary that rtk will not deduplicate."""
        label = workflow_filter or "all"
        json_label = str(json_out) if json_out is not None else "none"
        status = cls.resolve_workflow_status(
            rows=rows,
            grand_total=grand_total,
            warnings=warnings,
            workflow_filter=workflow_filter,
        )
        if status in {"unavailable", "unknown_workflow"}:
            return f"COST workflow={label} status={status} json={json_label}\n"
        if status == "sandbox_blocked_logs":
            flag = f" --workflow-id {workflow_filter}" if workflow_filter else ""
            terminal_cmd = (
                "rtk proxy uv run python "
                f".agents/skills/orchestrator/scripts/cost_report.py{flag} --details"
            )
            return (
                f"COST workflow={label} status={status} json={json_label} "
                f'run_in_terminal="{terminal_cmd}"\n'
            )

        if workflow_filter is not None:
            row = rows.get(workflow_filter)
            summary = row.summary if row is not None else BucketSummary()
            hosts = ",".join(sorted(row.hosts)) if row and row.hosts else "none"
            parents = len(row.parent_threads) if row is not None else 0
            subagents = len(row.subagent_threads) if row is not None else 0
        else:
            summary = grand_total
            all_hosts = sorted({host for item in rows.values() for host in item.hosts})
            hosts = ",".join(all_hosts) or "none"
            parents = sum(len(item.parent_threads) for item in rows.values())
            subagents = sum(len(item.subagent_threads) for item in rows.values())

        return (
            f"COST workflow={label} status={status} hosts={hosts} "
            f"parents={parents} subagents={subagents} turns={summary.turns} "
            f"uncached_in={summary.uncached_in} cached_in={summary.cached_in} "
            f"output={summary.output} reasoning_out={summary.reasoning_out} "
            f"total_tokens={summary.total_tokens} "
            f"api_est_usd=${summary.cost_usd:.4f} json={json_label}\n"
        )

    @staticmethod
    def format_table(
        rows: dict[str, WorkflowCostRow],
        other_row: WorkflowCostRow,
        by_model: dict[str, BucketSummary],
        grand_total: BucketSummary,
        pricing: PricingBook,
        warnings: list[str],
        workflow_filter: str | None,
        show_details: bool,
    ) -> str:
        """Render aligned text tables for terminal inspection."""
        lines: list[str] = []
        if warnings:
            lines.append(
                "Warnings (run outside sandbox in your terminal for full ~/.codex and brain/ access):"
            )
            for item in warnings[:8]:
                lines.append(f"  - {item}")
            if len(warnings) > 8:
                lines.append(f"  - ... and {len(warnings) - 8} more paths skipped")
            lines.append("")

        lines.append("=== 1. WORKFLOW RUN TOKEN & USD COST SUMMARY ===")
        header = (
            f"{'Workflow ID':28s} | {'Hosts':17s} | {'Par/Sub':7s} | {'Saved W/R':9s} | "
            f"{'Turns':5s} | {'Uncached In':>12s} | {'Cached In':>13s} | "
            f"{'Output':>10s} | {'Reason Out':>10s} | {'API Est ($)':>11s}"
        )
        lines.append(header)
        lines.append("-" * len(header))

        display_rows = [
            row
            for wid, row in rows.items()
            if workflow_filter is None or wid == workflow_filter
        ]
        if workflow_filter is None and other_row.summary.turns > 0:
            display_rows.append(other_row)

        for row in display_rows:
            s = row.summary
            hosts = ",".join(sorted(row.hosts)) or "-"
            par_sub = f"{len(row.parent_threads)}/{len(row.subagent_threads)}"
            saved_wr = f"{row.saved_worker_artifacts}/{row.saved_review_artifacts}"
            lines.append(
                f"{row.workflow_id:28s} | {hosts:17s} | {par_sub:>7s} | {saved_wr:>9s} | "
                f"{s.turns:5d} | {s.uncached_in:12,d} | {s.cached_in:13,d} | "
                f"{s.output:10,d} | {s.reasoning_out:10,d} | ${s.cost_usd:10.4f}"
            )

        if workflow_filter is None:
            lines.append("-" * len(header))
            lines.append(
                f"{'GRAND TOTAL (REPO)':28s} | {'all':17s} | {'-':>7s} | {'-':>9s} | "
                f"{grand_total.turns:5d} | {grand_total.uncached_in:12,d} | "
                f"{grand_total.cached_in:13,d} | {grand_total.output:10,d} | "
                f"{grand_total.reasoning_out:10,d} | ${grand_total.cost_usd:10.4f}"
            )

        if show_details:
            for row in display_rows:
                if not row.thread_details:
                    continue
                lines.append(f"\n--- Threads in {row.workflow_id} ---")
                for item in sorted(
                    row.thread_details,
                    key=lambda entry: float(entry["cost_usd"]),
                    reverse=True,
                ):
                    models = ",".join(item["models"]) or "-"
                    efforts = ",".join(item["efforts"]) or "-"
                    lines.append(
                        f"  [{item['host']}] {item['role']:18s} id={str(item['thread_id'])[:16]:16s} "
                        f"model={models:28s} effort={efforts:6s} turns={item['turns']:3d} "
                        f"uncached={item['uncached_in']:9,d} cached={item['cached_in']:11,d} "
                        f"out={item['output']:8,d} (reason={item['reasoning_out']:7,d}) "
                        f"${item['cost_usd']:.4f}"
                    )

        if workflow_filter is None and by_model:
            lines.append(
                "\n=== 2. PER-MODEL BREAKDOWN & RATE TABLE (USD per 1M tokens) ==="
            )
            m_header = (
                f"{'Model':32s} | {'Rate (In / Cache / Out)':24s} | {'Turns':5s} | "
                f"{'Uncached In':>12s} | {'Cached In':>13s} | {'Output':>10s} | {'API Est ($)':>11s}"
            )
            lines.append(m_header)
            lines.append("-" * len(m_header))
            for model_name, bucket in sorted(
                by_model.items(), key=lambda pair: pair[1].cost_usd, reverse=True
            ):
                rate = pricing.resolve(model_name)
                rate_str = (
                    f"${rate.uncached_in_per_1m:.2f} / "
                    f"${rate.cached_in_per_1m:.3f} / "
                    f"${rate.out_per_1m:.2f}"
                )
                lines.append(
                    f"{model_name:32s} | {rate_str:24s} | {bucket.turns:5d} | "
                    f"{bucket.uncached_in:12,d} | {bucket.cached_in:13,d} | "
                    f"{bucket.output:10,d} | ${bucket.cost_usd:10.4f}"
                )
        if warnings and grand_total.turns == 0:
            flag = f" --workflow-id {workflow_filter}" if workflow_filter else ""
            lines.append(
                "\nHost sandbox blocked session logs. Run outside sandbox to view exact cost:\n"
                f"  rtk proxy uv run python .agents/skills/orchestrator/scripts/cost_report.py{flag} --details"
            )
        return "\n".join(lines) + "\n"


class CostReportCLI:
    """Command-line entry point for workflow token and USD cost reporting."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        """Build the CLI parser."""
        home = Path.home()
        parser = argparse.ArgumentParser(
            description="Calculate total tokens and API-equivalent USD cost across .workflow runs."
        )
        parser.add_argument(
            "--repo-root",
            type=Path,
            default=Path.cwd(),
            help="Repository root path used to match sessions and .workflow/<id> runs.",
        )
        parser.add_argument(
            "--workflow-dir",
            type=Path,
            default=None,
            help="Path to .workflow directory (defaults to <repo-root>/.workflow).",
        )
        parser.add_argument(
            "--codex-dir",
            type=Path,
            default=home / ".codex/sessions",
            help="Path to Codex CLI sessions root.",
        )
        parser.add_argument(
            "--agy-brain-dir",
            type=Path,
            default=home / ".gemini/antigravity-cli/brain",
            help="Path to Antigravity CLI brain transcripts root.",
        )
        parser.add_argument(
            "--claude-dir",
            type=Path,
            default=home / ".claude/projects",
            help="Path to Claude Code project transcripts root.",
        )
        parser.add_argument(
            "--pi-dir",
            type=Path,
            default=home / ".pi/agent/sessions",
            help="Path to Pi coding agent sessions root.",
        )
        parser.add_argument("--host", choices=["codex", "agy", "claude", "pi", "all"])
        parser.add_argument(
            "--attempt", help="Select an archived attempt of --workflow-id."
        )
        parser.add_argument(
            "--pricing-json",
            type=Path,
            default=None,
            help="Optional JSON file overriding per-1M USD model prices.",
        )
        parser.add_argument(
            "--workflow-id",
            default=None,
            help="Filter report to one specific .workflow/<id> run.",
        )
        parser.add_argument(
            "--details",
            action="store_true",
            help="Show individual parent and nested subagent threads per workflow.",
        )
        parser.add_argument(
            "--compact",
            action="store_true",
            help="Emit a single-line token-compact summary that survives rtk line filtering.",
        )
        parser.add_argument(
            "--json-out",
            type=Path,
            default=None,
            help="Optional path to export the full structured JSON cost report.",
        )
        return parser

    @classmethod
    def main(cls, argv: list[str] | None = None) -> int:
        """Scan workflow runs and host logs, then emit the cost report."""
        args = cls.build_parser().parse_args(argv)
        repo_root = args.repo_root.resolve()
        wf_root = (args.workflow_dir or (repo_root / ".workflow")).resolve()
        pricing = PricingBook.from_json_file(args.pricing_json)

        windows = WorkflowDirectoryScanner(wf_root).scan()
        known_ids = set(windows.keys())

        state: dict[str, Any] = {}
        if args.workflow_id in windows:
            folder = wf_root / args.workflow_id
            path = folder / "native-state.json"
            if args.attempt:
                if not args.attempt.isdigit():
                    raise ValueError("Invalid attempt")
                archived = folder / f"attempt-{args.attempt}.json"
                if archived.exists():
                    path = archived
            if path.exists():
                state = json.loads(path.read_text())
        if args.attempt and state.get("attempt") != args.attempt:
            raise ValueError("Unknown attempt")
        host = args.host or state.get("host") or "all"
        threads: list[AgentThread] = []
        warnings: list[str] = []
        for name, reader in [
            ("codex", CodexLogParser(args.codex_dir, repo_root, known_ids)),
            ("agy", AntigravityLogParser(args.agy_brain_dir, repo_root, known_ids)),
            ("claude", ClaudeLogParser(args.claude_dir, repo_root, known_ids)),
            ("pi", PiLogParser(args.pi_dir, repo_root, known_ids)),
        ]:
            if host in {"all", name}:
                found, issues = reader.parse_all()
                threads.extend(found)
                warnings.extend(issues)
        stages: dict[str, BucketSummary] = {}
        expected = set(state.get("threads", {}).values())
        expected.update(state.get("previous_threads", []))
        start = TimestampParser.parse(state.get("started_at"))
        end = (
            TimestampParser.parse(state.get("finished_at"))
            or datetime.now(UTC).timestamp()
        )
        matched = set()
        estimated = False
        if start is not None and args.workflow_id:
            # Attribute each turn separately when an agent spans attempts.
            selected = []
            events = [
                (TimestampParser.parse(e["at"]), e["action"])
                for e in state.get("events", [])
            ]
            for thread in threads:
                direct = thread.thread_id in expected
                if not direct and (
                    expected or args.workflow_id not in thread.mentioned_workflows
                ):
                    continue
                turns = [
                    t
                    for t in thread.turns
                    if t.timestamp is not None and start <= t.timestamp <= end
                ]
                if not turns:
                    continue
                matched.add(thread.thread_id)
                estimated |= not direct
                thread.turns = turns
                thread.mentioned_workflows = {args.workflow_id}
                selected.append(thread)
                for turn in turns:
                    stage = "implementation"
                    for at, action in events:
                        if at is None or turn.timestamp is None or at > turn.timestamp:
                            continue
                        if action == "validate":
                            stage = (
                                "review"
                                if state.get("mode") != "direct"
                                else "finalization"
                            )
                        elif action == "worker-exit":
                            stage = "recovery"
                        elif action == "review":
                            stage = "fixes"
                        elif action in {"complete-phase", "reconcile"}:
                            stage = "implementation"
                    stages.setdefault(stage, BucketSummary()).add_turn(turn, pricing)
            threads = selected
            windows = {
                args.workflow_id: WorkflowWindow(
                    args.workflow_id,
                    start,
                    end,
                    windows[args.workflow_id].saved_worker_artifacts,
                    windows[args.workflow_id].saved_review_artifacts,
                )
            }
        aggregator = WorkflowCostAggregator(windows, pricing)
        rows, other_row, by_model, grand_total = aggregator.aggregate(threads)
        target = rows.get(args.workflow_id)
        turns = target.summary.turns if target else grand_total.turns
        required_roles = {"parent"}
        if state.get("mode") in {"reviewed", "delegated"}:
            required_roles.add("reviewer")
        if state.get("mode") == "delegated":
            required_roles.add("worker")
        quality = (
            "unavailable"
            if not turns
            else "partial"
            if warnings
            or expected - matched
            or (expected and required_roles - set(state.get("threads", {})))
            else "estimated"
            if estimated or not expected
            else "exact"
        )
        status = CostReportFormatter.resolve_workflow_status(
            rows=rows,
            grand_total=grand_total,
            warnings=warnings,
            workflow_filter=args.workflow_id,
        )

        if args.json_out is not None:
            selected_row = rows.get(args.workflow_id) if args.workflow_id else None
            selected_summary = (
                selected_row.summary
                if selected_row is not None
                else (BucketSummary() if args.workflow_id else grand_total)
            )
            payload = {
                "attempt": state.get("attempt"),
                "attribution": quality,
                "estimated_stages": {
                    name: asdict(bucket) for name, bucket in stages.items()
                },
                "repo_root": str(repo_root),
                "generated_at": datetime.now(UTC).isoformat(),
                "status": status,
                "selected_workflow": (
                    {
                        "workflow_id": args.workflow_id,
                        "status": status,
                        "hosts": sorted(selected_row.hosts) if selected_row else [],
                        "parent_threads": (
                            len(selected_row.parent_threads) if selected_row else 0
                        ),
                        "subagent_threads": (
                            len(selected_row.subagent_threads) if selected_row else 0
                        ),
                        **asdict(selected_summary),
                        "total_tokens": selected_summary.total_tokens,
                    }
                    if args.workflow_id is not None
                    else None
                ),
                "grand_total": {
                    **asdict(grand_total),
                    "total_tokens": grand_total.total_tokens,
                },
                "workflows": {
                    wid: {
                        "hosts": sorted(row.hosts),
                        "parent_threads": len(row.parent_threads),
                        "subagent_threads": len(row.subagent_threads),
                        "saved_worker_artifacts": row.saved_worker_artifacts,
                        "saved_review_artifacts": row.saved_review_artifacts,
                        **asdict(row.summary),
                        "total_tokens": row.summary.total_tokens,
                        "threads": row.thread_details,
                    }
                    for wid, row in rows.items()
                },
                "non_workflow_repo_sessions": {
                    **asdict(other_row.summary),
                    "total_tokens": other_row.summary.total_tokens,
                    "threads": other_row.thread_details,
                },
                "models": {
                    model_name: {
                        **asdict(bucket),
                        "total_tokens": bucket.total_tokens,
                        "rate": asdict(pricing.resolve(model_name)),
                    }
                    for model_name, bucket in by_model.items()
                },
                "warnings": warnings,
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            with args.json_out.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)

        if args.compact:
            output_text = CostReportFormatter.format_compact(
                rows=rows,
                grand_total=grand_total,
                warnings=warnings,
                workflow_filter=args.workflow_id,
                json_out=args.json_out,
            )
        else:
            output_text = CostReportFormatter.format_table(
                rows=rows,
                other_row=other_row,
                by_model=by_model,
                grand_total=grand_total,
                pricing=pricing,
                warnings=warnings,
                workflow_filter=args.workflow_id,
                show_details=args.details,
            )
        if args.compact:
            output_text = output_text.rstrip() + f" attribution={quality}\n"
        sys.stdout.write(output_text)
        return 0


if __name__ == "__main__":
    raise SystemExit(CostReportCLI.main())

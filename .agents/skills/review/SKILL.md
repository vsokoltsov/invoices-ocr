---
name: review
description: Review an explicit OCR code scope and return stable, evidence-based findings without editing files.
---

# Review

Audit an explicit OCR code and documentation scope without editing files. Read the workflow contracts in [orchestrator README](../orchestrator/README.md), the domain/ML invariants in [code-review](../code-review/SKILL.md), and CLI documentation accuracy rules in [documentation](../documentation/SKILL.md) when `docs/` files are in scope.

## Token-Efficient Review Rules

1. **Zero Duplicate Test or Lint Runs**:
   - When a current `validation-N.json` artifact is supplied by the orchestrator, **do not** run `ruff`, `ty`, or `pytest` commands. Inspect only the scoped diff (`git diff`) and the changed sections of affected files.
2. **Combined Code, Docs, and Plan-Matrix Verification**:
   - Review code, tests, scripts, and `docs/` changes together in a single pass. Do not trust worker summaries as evidence.
   - When a plan file is supplied, include `verified_plan_items` in the output JSON mapping every in-scope plan item to `completed`, `incomplete`, or `excluded` with exact file and line evidence. Do not raise a blocking finding for items explicitly excluded by the workflow scope (such as training runs or host-protected `.agents/` paths).
3. **Delta-Only Repeat Reviews**:
   - When messaged on an existing reviewer thread after a worker fix (or given prior finding IDs with a delta diff), inspect **only** the delta diff since the previous review and verify whether open finding IDs are resolved without introducing regressions in the touched lines. Do not re-read unchanged files.
4. **Stable Findings and Verdict**:
   - Use stable finding IDs (`severity`: `critical`, `high`, `medium`, `low`, `info`; `status`: `open`, `fixed`, `accepted`, `not_applicable`, `unverified`; `blocking`: boolean; `file`, `line`, `title`, `evidence`, `suggested_action`).
   - Return `verdict`: `APPROVED`, `CHANGES_REQUESTED`, or `BLOCKED` (any open blocking finding requires `CHANGES_REQUESTED` or `BLOCKED`).
   - Save `.workflow/<id>/review-N.json` when a writable workflow directory is available; otherwise return the JSON payload directly and state that it was not saved.

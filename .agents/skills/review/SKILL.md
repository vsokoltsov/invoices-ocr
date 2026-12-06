---
name: review
description: Review an explicit OCR code scope and return stable, evidence-based findings without editing files.
---

# Review

Review can run by itself or as a workflow stage. Read the shared workflow rules in [the workflow guide](../orchestrator/README.md). For OCR and ML invariants, also read the relevant review criteria in [code-review](../code-review/SKILL.md); do not rerun its test commands when validation results are supplied.

Determine the requested scope from an explicit diff, commit, branch, file list, project request, or saved workflow. If no scope is supplied, use current uncommitted changes and state that exact scope. If the target cannot be determined, ask before reviewing. A plan or validation report is useful context but is not required for standalone review.

Check the current source and compare it with the requested baseline. Record the commit/base and worktree fingerprint when available. Do not trust worker summaries as evidence. Do not edit files. A review by itself does not authorize fixes. Do not report validation as passed unless its current result is available and matches the reviewed input.

Use stable finding IDs. Each finding must include severity (`critical`, `high`, `medium`, `low`, or `info`), status (`open`, `fixed`, `accepted`, `not_applicable`, or `unverified`), file and line when known, title, observed evidence and impact, and a suggested action. Do not invent evidence or line numbers. Give a clear verdict: `approved`, `changes_requested`, or `blocked`.

Save a versioned `.workflow/review-N.json` artifact when the filesystem is available. Include schema version, workflow ID when supplied, timestamp, input references, exact scope, status, role, summary, findings, and related artifacts. Do not overwrite earlier results. If no writable artifact path is available, return the same data in the response and state that it was not saved.

When running in review-fix mode, the orchestrator may pass findings to the worker only if it explicitly enabled fixes. Report unresolved and new findings after re-review.

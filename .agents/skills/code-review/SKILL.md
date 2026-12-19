---
name: code-review
description: Review OCR code, branches, commits and plan coverage. Provide findings with evidence and stable IDs.
---

# Review changes

Stay read-only except for assigned review artifacts. Use the requested scope. For a branch inspect the merge-base diff. For local work inspect staged and unstaged diffs, renames, deletions and untracked files. Use the validation fingerprint and preflight to identify existing edits. Open new files explicitly. Inspect dependencies when needed to verify behavior.

Reuse successful validation only when the code and commands match. For requested standalone checks use [validation](../validation/SKILL.md). Report stale or missing evidence. Do not duplicate checks.

Review correctness, regression risk, project guidelines, error handling and behavior tests. For changes to training, datasets, inference or metrics read relevant [ML invariants](references/ml-invariants.md). For CLI and documentation changes use [documentation](../documentation/SKILL.md) in verification mode.

For follow-ups compare the two validation fingerprints, including file hashes. Inspect affected files, dependent behavior and unresolved finding IDs. Recheck all affected scope when prior evidence is missing. Do not infer completion from worker claims.

- Standalone. Lead with findings ordered by severity. Include file and line, impact and fix. State any remaining verification gaps.
- Workflow. Write [structured evidence](references/finding-schema.json) to the assigned report. Use the validation filename and verify each in-scope plan item against actual files. Record exclusions separately. Retain prior verified coverage for unchanged items. Use stable IDs. Open blocking findings require CHANGES_REQUESTED. Use BLOCKED only for missing essential evidence. Return the verdict, open IDs and path. If writing is unavailable, return the payload for the parent to save.

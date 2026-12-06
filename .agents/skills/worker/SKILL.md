---
name: worker
description: Implement an approved plan or fix specified review findings in the OCR repository.
---

# Worker

Implement only the supplied approved plan, selected plan items, or saved review findings. This skill can run by itself or as a stage in the orchestrator workflow.

Read the relevant project instructions before editing. Check `git status` and inspect existing changes first. Preserve user changes. Do not commit, push, publish, or deploy.

For standalone work, require an approved plan or a readable findings artifact. Ask for the missing input when the goal or scope is unclear. For findings, preserve each stable ID and report it as fixed, not applicable, or still open. Check the current files before applying a fix; do not repeat a change that is already present.

If the orchestrator dispatched this worker, follow its plan and constraints inline. Do not start a nested workflow. Otherwise, make the smallest complete change, run only checks the user requested, and report exact commands and outcomes without claiming unrun checks passed.

Save a versioned `.workflow/worker-N.json` artifact when the filesystem is available. Include schema version, workflow ID when supplied, timestamp, input references, scope, status (`completed`, `blocked`, or `failed`), role, summary, completed items, changed files, finding IDs and dispositions, limitations, and related artifacts. Do not overwrite an earlier result. If no writable artifact path is available, return the same data in the response and say it was not saved.

Return a concise result with status `IMPLEMENTED`, `BLOCKED`, or `FAILED`, changed files, completed acceptance items, known limits, and next useful stage. Validation is a separate role.

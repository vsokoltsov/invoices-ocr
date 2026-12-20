# Recovery and state

Use the same workflow.py command and ID. Check `next` for the pending phase or `status` for paths. Use `--role worker|reviewer --thread ID` with an operation to record a host thread.

- On worker failure run `worker-exit`. For `parent_takeover`, read the affected files and finish the pending item. Do not retry an empty assignment.
- For `reconcile`, inspect staged, unstaged and untracked changes against saved evidence. Preserve user work. Run `reconcile --evidence TEXT [--reopen ID ...]` to invalidate affected tasks. If HEAD changed, inspect the new baseline and use `start --plan PATH --fresh`. A changed plan has a new ID.
- For `fix_validation`, read the failed log excerpt, fix the cause and reconcile edits. For `fix_findings`, address open IDs, reconcile and validate. Use the same independent reviewer with updated evidence. Two review fix passes are allowed by default. Finalize a failed run after the configured limit.
- For a locked task use `exclude --item ID --evidence TEXT`. Finish writable work. Use `block --reason permission|dependency|external|decision --evidence TEXT` only when no authorized next action remains. Include the exact error or decision. Finalize the blocked attempt. Reconcile after resolution.
- An absent or unreadable cost log does not invalidate completed work. Report the attribution quality. Keep artifacts for resume.

- For implement_item use the returned item ID and plan_line. Record each item separately. For verify_item inspect the isolated worker's diff and report, then run complete-item yourself.
- A new user prompt or interrupt disarms automatic retries. To resume, run start for the same plan with the appropriate continuation mode. For a paused retry budget, inspect the cause first. Switch to manual mode and complete the remaining work directly.
- A Stop hook can request another turn. It cannot change the active parent model. Use authorized isolated routing for fresh context and different effort. Never treat a retry limit as proof that implementation is blocked.

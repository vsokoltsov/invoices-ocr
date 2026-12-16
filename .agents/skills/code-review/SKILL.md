---
name: code-review
description: >-
  Review code changes, diffs, and implementations in this invoice OCR
  repository for coding standards, ML and data-pipeline correctness, metric
  contracts, and evaluation hygiene. Use this skill when the user asks to
  review changes, audit a branch or commit, or check edits made by Codex.
---

# OCR Code and ML Review

Audit repository changes against both software design rules (`AGENTS.md`) and
document-extraction ML invariants.

## 1. Gather Evidence and Run Checks (Sandboxed)

When invoked inside an orchestrator workflow with a supplied `validation-N.json` artifact, skip running `ruff`, `ty`, and `pytest` and inspect only `rtk git status` and the scoped `rtk git diff`. For standalone reviews without a validation artifact, run these checks first with `BypassSandbox: false`:

```bash
rtk git status
rtk git diff
rtk uv run ruff check .
rtk uv run ty check .
rtk uv run pytest -q
```

When reviewing a committed branch, inspect `rtk git diff main...HEAD`.

## 2. Check Domain and ML Invariants

Verify every changed module against these repository rules:

1. **No Reference Leakage in Inference**:
   - Decoders, candidate selectors, and reconstructors (`prediction.py`,
     `address.py`, `decoding.py`) must use model outputs, OCR words, and page
     geometry only—never `reference_json`, `source_values`, or gold boxes.
2. **Split and Validation Hygiene**:
   - Reconstruction gaps, confidence thresholds, and selection rules must be
     chosen on validation data, never tuned on `test`.
   - Preprocessing changes that alter document acceptance must report accepted
     and rejected counts and preserve explicit split manifests (`split.py`,
     `prepared.py`).
3. **Token Supervision and Loss Scaling**:
   - Special tokens, padding, and continuation subtokens must use
     `IGNORE_INDEX = -100` so each OCR word is supervised once on its first
     subtoken.
   - Batches with zero supervised tokens must skip optimizer updates and
     scheduler steps (`training.py`).
   - Multi-head losses must not silently dilute per-head gradients by the
     number of heads (`batches.py`, `model.py`).
4. **Coordinate and Reading-Order Consistency**:
   - Normalized boxes validate `0 <= x0 < x1 <= 1` and `0 <= y0 < y1 <= 1`;
     LayoutLM token boxes scale to integer `0..1000`.
   - Any step that reorders `text_with_boxes` (`order.py`, `xy_cut.py`) must
     rebuild `ocr_text` and `[start, end)` offsets so
     `ocr_text[w["start"]:w["end"]] == w["text"]`.
5. **Metric and Prediction Contracts**:
   - Changes to label sets, text normalization, IoU thresholds, or selection
     policies must update `metric_contract` or `prediction_contract` strings
     (`metrics.py`, `document_inspection.py`) so incompatible runs are not
     compared silently.

## 3. Check Code and Test Quality (`AGENTS.md`)

- **Structure**: Class-based implementations over standalone functions; flat
  control flow; explicit input/output types.
- **Documentation**: Google-style docstrings in ASD-STE100 Simplified Technical
  English; no historical commentary ("previously", "old behavior") in comments
  or docstrings.
- **Tests**: Test behavior at component boundaries using `pytest.mark.parametrize`,
  `tmp_path`, and `pytest.raises(..., match=...)` rather than brittle
  line-by-line mocks.

## 4. Report Format

Group findings by severity with clickable `file://` line links:
1. **Blocking**: Data leakage, broken supervision/loss, metric corruption,
   failing checks.
2. **Design / Maintainability**: Violations of `AGENTS.md` or tangled component
   boundaries.
3. **Test / Documentation Gaps**: Missing boundary cases or stale docs under
   `docs/`.
If no issues exist, state that explicitly and summarize verified checks.

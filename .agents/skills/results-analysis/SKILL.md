---
name: results-analysis
description: >-
  Analyze training runs, validation curves, held-out test metrics, and field
  diagnostics for BERT and LayoutLM invoice extraction experiments, generate
  diagnostic plots, and write detailed reports under `docs/reports/`. Use this
  skill when the user asks to evaluate run outputs, compare experiments,
  diagnose field matching errors (especially addresses and totals), or produce
  experiment analysis reports.
---

# OCR Experiment Results Analysis

Evaluate model runs rigorously by checking cohort comparability first,
generating diagnostic plots, separating frozen-OCR ceilings from
post-processing/selection and model extraction errors, and writing a
comprehensive report under `docs/reports/<model_name>_<run_date>.md`.

## 1. Run the Diagnostic Summary and Plot Generator

Execute [summarize_run.py](./scripts/summarize_run.py) inside the sandbox on
the target artifact directory (and optional baseline directory) to generate
plots and create or append the report under `docs/reports/`:

```bash
rtk uv run python .agents/skills/results-analysis/scripts/summarize_run.py \
  <run_dir> \
  --reports-dir docs/reports \
  --model-name <model_name> \
  --run-date <YYYY-MM-DD>
```

To compare against a previous run or label one of multiple runs on the same date:

```bash
rtk uv run python .agents/skills/results-analysis/scripts/summarize_run.py \
  <run_dir> \
  --baseline-dir <baseline_dir> \
  --reports-dir docs/reports \
  --model-name <model_name> \
  --run-date <YYYY-MM-DD> \
  --run-label <short_run_label>
```

The script generates PNG charts and a structured planning handoff artifact under
`docs/reports/assets/<model_name>_<run_date>/run_<N>_<slug>/` whenever source
data is present:
- `learning_curves.png` — train/validation loss and validation F1/occurrence/accuracy curves with best-epoch markers.
- `entity_f1.png` — per-entity strict BIO F1 horizontal bar chart with support counts.
- `field_error_decomposition.png` (Invoice Body) or `line_item_errors.png` (Line Items) — error breakdown across extraction, selection/grouping, and OCR layers.
- `analysis_handoff.json` — compact machine-readable Definition of Done gap table, plateau check against `--baseline-dir`, entity error counts, and benchmark constraints consumed directly by [improvement-plan](../improvement-plan/SKILL.md) (can also be exported standalone via `--handoff-json <path>`).

## 2. Verify Experimental Comparability First

Before claiming an improvement or regression, check all four conditions from
the script output:

1. **Epoch Alignment**: Confirm that `test_metrics.json` and `diagnostics/test/`
   were exported from the **selected best validation checkpoint**, not an
   earlier epoch from a prior stage.
2. **Cohort & Split Identity**: Compare `split_manifest.csv` accepted counts
   and document IDs. Same `random_seed` does not produce the same split when
   preprocessing rejects different documents or when `--use-official-split`
   changes.
3. **Contract Identity**: Check `metric_contract` (`test_metrics.json`) and
   `prediction_contract` (`prediction_contract.json`). Multi-head loss and
   `bio_word_accuracy` are not on the same scale as single-head runs.
4. **Support Counts**: Always report `support` / `expected` alongside rare
   fields (`ACCOUNT_NUMBER`, `TAX`). Never draw conclusions from `< 20` spans
   alone.

## 3. Decompose Field Errors into Three Layers

Do not treat low exact/whitespace JSON accuracy as pure model failure. Use the
per-field breakdown and inspect concrete examples in `entity_errors.csv`,
`document_fields.csv`, and `word_predictions.csv` to separate errors into:

1. **Frozen OCR & Reference Formatting Discrepancies**:
   - Cases where `ANLS >= 0.90`, punctuation/word-merge differences
     (`NEWYORKNY` vs `NEW YORK NY`), or canonical numeric values match
     (`$401.50` vs `'401.50'`, `$ 4,965.73` vs `'$4,965.73'`).
   - An extractive BIO model over fixed `ocr_data` tokens cannot alter token
     characters; track spatial IoU and normalized accuracy separately from raw
     string equality.
2. **Candidate Selection & Reconstruction Errors**:
   - `candidate_recovered == True` while `whitespace_match == False` (the right
     value was predicted as a candidate, but confidence ranking, `last_page`
     filtering, or fragment grouping chose another candidate).
   - Tune selection or grouping fixes on **validation** predictions without
     retraining before changing model architecture.
3. **Model Extraction Errors**:
   - `missing` predictions (`predicted_candidates == []`, `O` dominates—check
     gradient scaling, class imbalance, and all O/B/I probabilities) vs. wrong
     competing spans (`amount_total_net` / `amount_due` confused with `total`,
     prefix/suffix line boundary bleed on addresses, or `XYCut` splitting lines).

## 4. Write the Comprehensive Report under `docs/reports/`

Save every completed analysis in:

```text
docs/reports/<model_name>_<run_date>.md
```

Rules for report structure and multi-run days:
- **Naming**: Use lowercase sanitized `<model_name>` (for example
  `layoutlmv3-base_2026-12-06.md` or `bert-base-uncased_2026-12-06.md`) and
  ISO date `YYYY-MM-DD`.
- **Multiple runs on the same date**: Never overwrite an existing report for
  the same `<model_name>` and `<run_date>`. Append each additional run as a
  separate section divided by a horizontal rule (`---`) and numbered heading
  (`## Run 1: <label>`, `## Run 2: <label>`, ...), keeping each run's plots in
  its own `run_<N>_<slug>/` asset folder.
- **Required sections per run**:
  1. **Run Metadata & Comparability**: hyperparameters (`config.json`), split
     manifest counts, baseline split identity, metric/prediction contracts, and
     any epoch-alignment warnings.
  2. **Training & Validation Dynamics**: loss/F1 trajectory, overfitting or
     plateau behavior, and embedded `learning_curves.png`.
  3. **Held-Out Test Metrics**: strict entity precision/recall/F1 (micro +
     per-field with support), occurrence precision/recall/F1, spatial
     occurrence F1, candidate recall, exact vs. whitespace vs. normalized/ANLS
     document accuracy, baseline deltas (when available), and embedded
     `entity_f1.png`.
  4. **Three-Layer Field Error Analysis**: decomposed table, embedded
     `field_error_decomposition.png`, and concrete failure examples from
     `entity_errors.csv` / `document_fields.csv` (highlighting addresses,
     totals, and rare fields).
  5. **Root Causes & Next Actions**: prioritized, evidence-backed next steps
     distinguishing validation-tuned post-processing fixes from training or
     data-pipeline changes.
  6. **Planning Handoff (`improvement-plan` Input)**: link `analysis_handoff.json`,
     list every Definition of Done gate (`Actual`, `Target`, `Deficit`,
     `PASS`/`OPEN`) sorted by deficit, record whether `plateau_triggered` holds
     (`test_entity_f1` gain `< +0.010` vs. the prior architectural run), and
     list structured candidate actions tagged by execution tier
     (`validation_replay`, `control_baseline`, `training_or_pipeline`, or
     `track_freeze`) so [improvement-plan](../improvement-plan/SKILL.md) can
     generate an implementation plan without re-scanning raw diagnostic CSVs.
- Keep validation-replay diagnostics clearly labeled as offline replays; reserve
  the `test` split for one evaluation of the chosen configuration.

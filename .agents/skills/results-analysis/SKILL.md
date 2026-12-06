---
name: results-analysis
description: >-
  Analyze training runs, validation curves, held-out test metrics, and field
  diagnostics for BERT and LayoutLM invoice extraction experiments. Use this
  skill when the user asks to evaluate run outputs, compare experiments,
  diagnose field matching errors (especially addresses and totals), or write
  experiment summaries for `docs/models/`.
---

# OCR Experiment Results Analysis

Evaluate model runs rigorously by checking cohort comparability first, then
separating frozen-OCR ceilings, post-processing/selection errors, and model
extraction errors.

## 1. Run the Diagnostic Summary Script

Execute [summarize_run.py](./scripts/summarize_run.py) inside the sandbox on
the target artifact directory (and optional baseline directory):

```bash
rtk uv run python .agents/skills/results-analysis/scripts/summarize_run.py data/interim/<run_dir>
```

To compare against a previous run:

```bash
rtk uv run python .agents/skills/results-analysis/scripts/summarize_run.py data/interim/<run_dir> --baseline-dir data/interim/<baseline_dir>
```

## 2. Verify Experimental Comparability First

Before claiming an improvement or regression, check all four conditions from
the script output:

1. **Epoch Alignment**: Confirm that `test_metrics.json` and `diagnostics/test/`
   were exported from the **selected best validation checkpoint**, not an
   earlier epoch from a prior stage.
2. **Cohort & Split Identity**: Compare `split_manifest.csv` accepted counts
   and document IDs. Same `random_seed` does not produce the same split when
   preprocessing rejects different documents.
3. **Contract Identity**: Check `metric_contract` (`test_metrics.json`) and
   `prediction_contract` (`prediction_contract.json`). Multi-head loss and
   `bio_word_accuracy` are not on the same scale as single-head runs.
4. **Support Counts**: Always report `support` / `expected` alongside rare
   fields (`ACCOUNT_NUMBER`, `TAX`). Never draw conclusions from `< 20` spans
   alone.

## 3. Decompose Field Errors into Three Layers

Do not treat low exact/whitespace JSON accuracy as pure model failure. Use the
per-field breakdown to separate errors into:

1. **Frozen OCR & Reference Formatting Discrepancies**:
   - Cases where `ANLS >= 0.90`, punctuation/word-merge differences
     (`NEWYORKNY` vs `NEW YORK NY`), or canonical numeric values match
     (`$401.50` vs `'401.50'`, `$ 4,965.73` vs `'$4,965.73'`).
   - An extractive BIO model over fixed `ocr_data` tokens cannot alter token
     characters; track Token/Spatial IoU accuracy separately from raw string
     equality.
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

## 4. Reporting Guidelines

- Report **strict entity F1** (micro + per-field with support), **occurrence
  precision/recall/F1**, **candidate recall**, and **exact vs. normalized/ANLS
  field accuracy** as separate metrics.
- Keep validation-replay diagnostics clearly labeled as offline replays; reserve
  the `test` split for one evaluation of the chosen configuration.

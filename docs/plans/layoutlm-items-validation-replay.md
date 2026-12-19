# LayoutLMv3 line items — Fix validation replay and row failure analysis

## 1. Context and analysis handoff

Use [Dec 18, run 1](../reports/layoutlmv3-base_2026-12-18.md#run-1-layoutlm_items_v3_20261218_120411), its [analysis handoff](../reports/assets/layoutlmv3-base_2026-12-18/run_1_layoutlm_items_v3_20261218_120411/analysis_handoff.json), the [Dec 17 control](../reports/layoutlmv3-base_2026-12-17.md#run-2-layoutlm_items_v3_20261217_193902) and the [benchmark criteria](../definitions_of_done.md#layoutlmv3). All scores below are for line items.

**Decision.** Keep `layoutlm_items_v3_20261217_193902/output/best.pt` at epoch 10 as the declared frozen checkpoint. Keep the current single-anchor description rule enabled. Record `layoutlm_items_v3_20261218_120411` as a repeat trained from the pretrained backbone. Both matched 929/1,778 test rows. The repeat changed the weights, row policy and calibrated cutoff (0.30 → 0.40). Mean test row F1 changed by −0.22 percentage points (pp), paired 95% interval [−2.50, +1.99]. Do not attach either test score to a new combination of weights and policy.

| Open gate for the repeat | Actual | Target | Deficit |
| --- | ---: | ---: | ---: |
| `bipartite_row_f1_2d` | 50.83% | ≥ 73.00% | 22.17 pp |
| `item_description_mean_anls` | 75.08% | ≥ 88.00% | 12.92 pp |
| `spatial_occurrence_f1` | 74.25% | ≥ 83.00% | 8.75 pp |
| `test_entity_f1` | 81.10% | ≥ 83.00% | 1.90 pp |
| `item_description_f1` | 76.22% | ≥ 78.00% | 1.78 pp |
| `numeric_columns_entity_f1` | 83.64% | ≥ 85.00% | 1.36 pp |

Reading order, stride 128 and invalid BIO rate 0 pass. The repeat changed strict F1 by −0.006366. The handoff flags a plateau. V2 triggered the stopping rule and the original v3 used the one allowed tuning iteration. **No further LayoutLM training or test selection.** The defects below affect validation replay and row failure counts. Reopen training only if a separate investigation proves that a pipeline defect invalidated supervision.

The primary deliverable is a reproducible decision on the existing decoder. On both validation exports, preservation recovers 43 rows with no document declines. Yet the standalone CLI rejects both inputs. Fix the replay checks and make the failure audit use the same row assignment as the evaluator.

## 2. Validation gate and invariants

* Require the official manifest SHA-256 `24302c9b58d7d87315e076ec8adbf39857a3956960264dfac7ea7f2738612d4c`. Seed 42 gives 4,007 train, 450 validation and 433 test documents in this manifest. Train and internal validation share zero vendor keys. The official test subset shares 109 keys with train.
* Replay only the 450 distinct accepted validation IDs at epoch 10. Reject unmarked records, duplicates, omissions, unexpected IDs, test input, a changed manifest and inconsistent source rows. Preserve the append-only export and create a new report exclusively. Never pass `reference_json`, `source_values`, `line_item_id`, gold boxes, row membership or evaluator results to inference.
* Use the existing stricter `ValidationReplay` gate. Require a mean document row F1 gain ≥ 0.010 **and** a paired 95% lower bound > 0 (10,000 resamples, seed 42). Require no decrease in complete matches. Each of unit-price recall, gross-amount recall and mean description ANLS may fall by at most 0.005. Keep exact cell and auxiliary equality, spatial equality and unique fragment use. Report `approved` only if all checks pass. An invalid source must fail before selection.
* Freeze row scoring. Use one-to-one assignment that maximizes complete rows first and correct fields second. A complete row requires every public value, no extras, exact decimal equality and description ANLS ≥ 0.85 when present. Keep the empty-pair score of 1. Exclude absent descriptions from the document ANLS mean. Do not repair numeric strings, add language-specific rules or tune on test.
* Limit changes to LayoutLMv3 line-item replay, its row evaluator, tests and documentation. Use synthetic fixtures for automated tests. Section 5 runs the checks on saved validation exports.

## 3. Ordered implementation phases

### Phase 1 — Verify both LayoutLMv3 validation exports

- [ ] **1.1 Separate the source policy from the comparison.** In `app/extraction/layoutlm/validation_replay.py`, extend `ValidationReplayCommand.run` with `--prediction-contract PATH` and `--control {split,saved}` (default `split`). Read the sibling `prediction_contract.json` by default. Accept only the known line-item contracts, v2 for split and v3 for preservation. Verify mode, version and row-grouping description. Fail on missing or inconsistent metadata. Retain the current boolean candidate flags and the CLI default of disabled preservation. The inference default stays enabled.

  In `ValidationReplay.compare`, keep the existing two-argument API for synthetic split controls. Add keyword-only parameters for the source and control policies. Reconstruct the source policy from cells and predicted auxiliary spans, then require exact equality with saved rows for every document. Keep the original rows intact. Use the specified control and candidate on the same cells. A saved v3 source with a split control must be valid. A saved v3 control with the same candidate must have zero gain and fail the selection gate. Store the source version, policy settings, export and manifest hashes, epoch, verified source totals, both score summaries, guardrails and bootstrap result. Distinguish the raw-box spatial equality check from the exported OCR-snapped spatial score.

- [ ] **1.2 Fix the numeric recall check.** In `ValidationReplay.value_recall` preserve one-to-one decimal counts and define `support` as the number of parseable, nonempty references. Add `nonempty_support` and `unparseable_count`. Do not give credit when both parses fail. Preserve duplicate limits. In `ValidationReplayCommand`, validate source totals against the correct contract before comparing the candidate. Replace the single run's unconditional control totals with explicit checks for each recorded source. Use the source contract to select the expected totals for this frozen audit. Record the full export hashes for traceability. The handoff lists them in `validation_replay.validation_export_sha256` (Dec 17 then Dec 18). Keep these dataset checks out of the reusable scorer.

| Epoch 10 source | Complete / predicted / reference | Mean row F1 | Description ANLS (302 docs) | Unit price | Gross amount |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dec 17 v2, split | 1,097 / 2,639 / 2,645 | 0.440543576 | 0.699998100 | 972 / 1,167 | 1,234 / 1,645 |
| Dec 18 v3, preserve | 1,170 / 2,678 / 2,645 | 0.463075417 | 0.726145992 | 968 / 1,167 | 1,315 / 1,645 |

Use exact counts and absolute tolerance 5e−7 for means. Both sources have 1,175 nonempty unit prices and 1,651 amounts. Eight and six respectively fail to parse. The current CLI compares the parseable totals with nonempty totals and fails on `unit_price`. Quantity has 1,319 nonempty values, including six parse failures. Report these separately. Keep the original price guardrails.

### Phase 2 — Align the row failure audit with the evaluator

- [ ] **2.1 Use one row assignment in both reports.** Extract the existing complete-first assignment and field comparison from `LineItemRowEvaluator.evaluate` in `app/extraction/line_item_evaluation.py` into a shared evaluator method. Return matched indices, public reference rows, matching fields and completeness. Call that method in `RowFailureAudit.compare` in `app/extraction/layoutlm/replay_audit.py`. Preserve the existing audit fields and unpaired indices. Update the assignment label. The current field-only objective counts six complete matches instead of seven on validation document `7ca6e58e3cfb48879dfc1005`.

  Count each public reference row once in the replay summary. Use complete, extra fields only, a single failed field with no extras, mixed failures, or unassigned. Count the extra fields separately within extra-only rows. The saved Dec 18 source must give 1,170 complete, 371 extra-only, 209 description, 111 amount, 52 unit price, 14 quantity, 450 mixed and 268 unassigned. The 371 extra-only rows contain 229 extra amounts, 108 descriptions, 96 unit prices and 37 quantities. Keep these counts separate from the box-based grouping estimate.

- [ ] **2.2 Verify the replay and row assignment.** Extend `tests/extraction/layoutlm/test_validation_replay.py`, `tests/extraction/layoutlm/test_replay_audit.py` and `tests/extraction/test_line_item_evaluation.py`. Run the CLI path against compact generated fixtures with injected expected fingerprints and totals. Exercise both source versions, a preserved source with a split control, a no-op, a true gain, a failed companion guardrail, malformed and repeated decimals, empty values, a changed source, invalid input IDs and an existing output file. Adapt the crossed partial-match example to assert identical pairs and counts in scorer and audit. Verify that changing references leaves predicted rows unchanged. Do not read real run data in the unit suite.

| Offline acceptance after implementation | Split → preserve | Complete matches | Paired gain and 95% interval | Documents up / down |
| --- | ---: | ---: | ---: | ---: |
| Dec 17 | 44.05% → 46.66% | 1,097 → 1,140 | +2.61 pp [+1.40, +3.99] | 20 / 0 |
| Dec 18 | 43.73% → 46.31% | 1,127 → 1,170 | +2.57 pp [+1.39, +3.92] | 20 / 0 |

Keep both net omission switches and `--description-geometry` off. On the preserved Dec 18 control, the omissions changed no rows and the geometry option lost 2.20 pp. The 0.40 filter alone gained 0.01 pp and lost one complete match. No new threshold or decoder default is in scope.

### Phase 3 — Document the LayoutLMv3 replay and results

- [ ] **3.1 Update the replay instructions.** In `docs/cli.md`, explain the source contract, control and candidate flags. Give examples for both validation exports. Document the two recall denominators, the checks for changed rows and the difference between a rejected candidate and an invalid source.
- [ ] **3.2 Record the Dec 18 run.** In `docs/models/layoutlm.md`, link the report and handoff. Identify the Dec 17 frozen checkpoint and the Dec 18 repeat by their weight hashes, contract versions and calibration settings. Record the six open metrics, the validation gains, the 371 validation rows with only extra fields and the 44 unparseable test references. Keep validation replay scores separate from held-out scores.

## 4. Verification matrix

Run the targeted tests and project checks after implementation. The parent runs the final gate with the workflow ID and directory from preflight.

| Check | Expected result |
| --- | --- |
| Source verification | Both recorded policies reproduce the saved rows. Altered inputs fail before selection. |
| Numeric recall | Raw and parseable counts reconcile. Repeated predictions cannot inflate recall. |
| Row assignment | The audit and evaluator agree on complete matches. Each public reference row has one outcome. |
| CLI and documentation | Both examples use validation inputs and new output paths. Candidate rejection and invalid source errors are distinct. |

```bash
rtk uv run pytest -q tests/extraction/layoutlm/test_validation_replay.py tests/extraction/layoutlm/test_replay_audit.py tests/extraction/test_line_item_evaluation.py tests/extraction/layoutlm/test_line_items.py
rtk uv run ruff check .
rtk uv run ruff format --check app/extraction/layoutlm/validation_replay.py app/extraction/layoutlm/replay_audit.py app/extraction/line_item_evaluation.py tests/extraction/layoutlm/test_validation_replay.py tests/extraction/layoutlm/test_replay_audit.py tests/extraction/test_line_item_evaluation.py
rtk uv run ty check .
rtk uv run python .agents/skills/orchestrator/scripts/validate.py --mode final --plan-path docs/plans/layoutlm-items-validation-replay.md --workflow-id "${WORKFLOW_ID}" --workflow-dir ".workflow/${WORKFLOW_ID}"
```

## 5. Post-implementation operator runbook — excluded from worker scope

Run from the repository root after implementation and review. Use the two saved LayoutLMv3 validation exports. No training, GPU inference or held-out evaluation is needed.

```bash
set -euo pipefail
audit_dir="$(mktemp -d ./data/interim/items-audit.XXXXXX)"
frozen_dir=./data/interim/layoutlm_items_v3_20261217_193902
repeat_dir=./data/interim/layoutlm_items_v3_20261218_120411
for source_dir in "$frozen_dir" "$repeat_dir"
do
    rtk uv run python -m app.extraction.layoutlm.validation_replay \
        --manifest "$source_dir/output/split_manifest.csv" \
        --export "$source_dir/diagnostics/document_predictions.jsonl" \
        --prediction-contract "$source_dir/diagnostics/prediction_contract.json" \
        --control split --preserve-single-anchor-descriptions \
        --output "$audit_dir/${source_dir##*/}.json"
done
```

Check both JSON reports against the acceptance table in phase 2. Require `selection_status=approved`, 43 additional complete rows, 20 improved documents and zero declines for each run.

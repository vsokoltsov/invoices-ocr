# Frozen LayoutLMv3 line-item improvement plan

The `v4` filename identifies the plan, not a training run. Keep the
`layoutlm_items_v3_20261217_193902` epoch-10 weights frozen. Do not retrain
LayoutLMv3. The single allowed training run after the plateau was `v3`.

## Implementation

1. Preserve multi-line BIO descriptions when at most one preliminary numeric
   band center overlaps the span, with a margin of 0.6 word heights. Use the
   first text line to attach the span to a row. Split spans that overlap two
   numeric anchors. Normal inference enables this rule.
2. Keep the validation replay control exact by disabling preservation. The audit
   CLI enables it only with `--preserve-single-anchor-descriptions`. Check exact
   cell equality and compute spatial F1 before and after prediction. Approve only
   when both invariance checks and all five guardrails pass.
3. Set evaluation script defaults to the frozen `v3` run and
   `docile-layoutlm-items-v3.parquet`. Keep diagnostics, validation calibration,
   environment overrides, and file logging.
4. Test single-anchor preservation, two-anchor splitting, disabled preservation,
   and replay approval and rejection. Update CLI and model documentation. Identify
   the changed row policy with prediction contract version 3.

## Existing validation evidence

On 450 validation documents, preservation raised row F1 from 44.05% to 46.66%
(+2.61 pp; paired bootstrap 95% interval +1.40 to +3.99 pp). Complete rows rose
from 1,097 to 1,140. Twenty documents improved and none declined. Description
ANLS rose from 70.00% to 71.83%. All five replay guardrails passed.

Do not enable net-price omission or description geometry by default. Keep
reference values, line-item IDs, and gold boxes outside inference and row grouping.

## Separate operator work

GPU evaluation, calibration runs, ClearML publication, and results analysis are
outside implementation scope. After review, an operator can replay the frozen
checkpoint and carry the OCR and missed-cell limits into mT5 line-item work.
No benchmark or training run is part of this code change.

---
name: improvement-plan
description: Create an executable OCR improvement plan from an analysis report or handoff.
---

# Plan improvements

Read the selected run's `analysis_handoff.json` and relevant report section first. For raw artifacts use [results-analysis](../results-analysis/SKILL.md) with `--handoff-json PATH`. Read only the active track in [benchmark criteria](../../../docs/definitions_of_done.md) and implicated code, tests and scripts. Before scanning large exports identify the missing fact and select the smallest relevant slice.

Check comparability, split identity, metric support, prior tuning budget and unresolved gates. Keep UNMEASURED and INCOMPARABLE explicit. Separate repeated evaluations from architectural runs. Never infer permission to retrain from an unknown plateau state. Apply the track stopping rule and the one-iteration limit. After a freeze reopen training only for proven invalid supervision.

Prioritize validation replay for recoverable candidates, then missing controls or relevant pipeline defects, then justified training changes. Keep references out of inference. Never tune on test or propose language-specific repairs. Define the metric, control, gain, confidence interval and companion guards. By default require both a positive paired 95% lower bound and at least 1 pp gain with no companion loss over 0.5 pp. Preserve stricter approved gates.

Use [the template](references/plan-template.md). Include only relevant infrastructure work. Check actual command flags and distinguish training from evaluation. Keep protected files out of worker assignments. Save under `docs/plans/<track>-<slug>.md` unless requested otherwise. Return `$implement-plan PATH`. Workflow start generates the execution manifest.

# OCR invariants


Apply the relevant sections to changed behavior. Keep opt-in experiments distinct from published defaults.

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

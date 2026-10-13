# Preregistration: T1 main run

**Status: FROZEN on 13 October 2026** (approved by the student; git tag `prereg-t1`). Do not change the predictions, the primary tests or the configuration. Record any deviation in section 8.

Based on the pilot (`docs/pilot_t1.md`). The main run uses new items only.

## 1. Data

- Task T1: synthetic Indian identifiers in English and Hinglish sentences (`configs/t1_main.yaml`).
- Clean items `t1-00100` to `t1-00999` (900 items). The 100 pilot items are excluded.
- One primary rate per noise type, seed 0. Homoglyph: seeds 0, 1 and 2, because only IDs with letters can change.
- Draws that the noise does not change, and draws that fail the validity filter, are removed before the run. No other items are removed.

## 2. Models and settings

- Bolmo-1B set: OLMo-2 1B (parent), Bolmo-1B-Stage1, Bolmo-1B (final). Revisions as pinned in `configs/models.yaml`.
- Kaggle T4, float32. Greedy decoding, 4 clean shots, copy mode, stop at a newline, output budget 2 × gold bytes + 8.
- If a model gives different revisions or settings, the run is not valid.

## 3. Predictions

Directions come from the pilot. All tests are two-sided.

| ID | Prediction |
|---|---|
| H1a | Final − parent DiD > 0 for antspeak, space_insert, random_case, punct_insert and zero_width. |
| H1b | Final − parent DiD < 0 for repeat. |
| H1c | Final − parent DiD ≈ 0 for drop (no direction predicted). |
| H2 | Stage-1 conditional retention < parent conditional retention, for all noise types. |
| H3 | Final conditional retention > Stage-1 conditional retention, for all noise types. |

Separator_swap, homoglyph and space_delete have no predicted direction. They are tested and reported.

## 4. Primary tests

- **Metric:** strict exact match.
- **Test family A, 10 tests:** final − parent DiD, one per noise type. Paired bootstrap over items (10,000 resamples) with a 95% CI and a two-sided p-value. If an item has several draws, average them per item.
- **Test family B, 10 tests:** Stage-1 − parent conditional retention, on items that both models answer correctly when clean.
- **Test family C, 10 tests:** final − Stage-1 conditional retention.
- Apply the Holm correction within each family, at α = 0.05.

## 5. Secondary analyses (not confirmatory)

- The same tests with the `contains` metric (span-tolerant) and with normalized EM.
- Gold scoring: forced-decoding bits per byte, tf_em, tf_stop.
- Failure types per model and noise type.
- Canonical mode (RQ2): a separate run on 300 clean items (`t1-00100` to `t1-00399`) with the same noise types.
- Input length: subword tokens against bytes for clean and noisy input.

## 6. What counts as support

- H1a: for each noise type, the DiD is positive and its Holm-corrected p < 0.05.
- H1b: the repeat DiD is negative and its Holm-corrected p < 0.05.
- H2 and H3: the retention difference has the predicted sign and Holm-corrected p < 0.05.
- We report every test, also the tests that do not support a prediction.

## 7. Compute plan

- 6,665 items per model. Estimate: approximately 3 hours on Kaggle 2 × T4 (GPU 0: Stage 1; GPU 1: parent, then final).
- If the run stops, it continues from the last record (the runner resumes by key).

## 8. Deviations

- None in the design, the data or the tests. The design check of `scripts/confirmatory.py` passed.
- The run took 4.2 hours, not approximately 3 hours (the estimate did not include gold scoring).
- Results: `docs/main_t1.md` (14 October 2026).

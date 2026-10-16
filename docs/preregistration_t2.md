# Preregistration: T2 Devanagari main run

**Status: FROZEN on 16 October 2026** (approved by the student; git tag `prereg-t2`, together with
`configs/t2_main.yaml` and `scripts/confirmatory_t2.py`). Do not change the predictions, the primary
tests or the configuration. Record any deviation in section 9.

Based on three pilots (`docs/pilot_t2.md`). The main run uses new items only.

## 1. Questions

- RQ1 for Devanagari: under Unicode noise in Devanagari text, does Bolmo-1B lose less copy accuracy
  than its parent OLMo-2 1B?
- RQ3: is the effect from the byte interface (parent → Stage 1) or from the Stage-2 training
  (Stage 1 → final)?
- RQ4 (secondary, section 7): is the effect smaller for Devanagari than for the T1 identifiers?

## 2. Data

- Task T2: slot spans from MASSIVE 1.1 hi-IN (`configs/t2_main.yaml`). The kernel downloads the
  official archive and checks the SHA-256 of the archive (`4cba5faa…1577`) and of `hi-IN.jsonl`
  (`5ec38fdc…700c`).
- The same 1,000-item set as in the pilots (`t2_clean.jsonl`, SHA-256 `9a0c1377…5c07`). Items
  `t2-00100` to `t2-00999` (900 items); the 100 pilot items are excluded.
- The item set oversamples the spans with nukta letters and independent vowels (all such spans in the
  allowed slot types are in it). Results are for this item set, not for a random sample of MASSIVE.
- Format: the span is shown in square brackets in the text, and the shot answers are shown in
  brackets. The brackets are removed from the prediction before scoring.
- One rate per noise type, seed 0 (`t2_main_perturbed.jsonl`, SHA-256 `47d2b892…e1e2`):

| Noise type | Rate | Target | Items |
|---|---|---|---|
| zero_width | 0.1 | answer | 531 |
| joiner_insert | 1.0 | answer | 368 |
| vowel_split | 1.0 | answer | 233 |
| nukta_precompose | 1.0 | answer | 119 |
| nukta_decompose | 1.0 | answer | 78 |
| punct_insert (control) | 0.1 | context | 809 |

- Draws that the noise does not change, and draws that fail the validity filter, are removed before
  the run. No other items are removed.

## 3. Models and settings

- Bolmo-1B set: OLMo-2 1B (parent), Bolmo-1B-Stage1, Bolmo-1B (final). Revisions as pinned in
  `configs/models.yaml`.
- Kaggle T4, float32, batch size 1. Greedy decoding, 4 clean shots of the same slot type, copy mode,
  stop at a newline, output budget 2 × gold bytes + 8. Gold scoring on.
- If a model gives different revisions or settings, the run is not valid.

## 4. Predictions

Directions come from the pilot (100 items) and from the T1 main run. All tests are two-sided.

| ID | Prediction | Source |
|---|---|---|
| H1 | Final − parent DiD > 0 for zero_width. | Pilot +0.145 [−0.016, +0.306]. (T1: +0.012, not significant.) |
| H2 | Stage-1 − parent conditional retention < 0 for zero_width, joiner_insert, vowel_split and nukta_precompose. | Pilot: all four negative (zero_width and joiner_insert with CIs below 0). T1: H2 supported for all 9 testable noise types. |
| H3 | Final − Stage-1 conditional retention > 0 for zero_width, joiner_insert and vowel_split. | Pilot: all three positive (zero_width and joiner_insert with CIs above 0). T1: H3 supported. |

No direction is predicted for the other cells (family A: joiner_insert, vowel_split, both nukta
types, punct_insert; family B: nukta_decompose, punct_insert; family C: both nukta types,
punct_insert). They are tested and reported. The pilot suggests that the final − parent effects in T2
are small; a null result is a possible outcome.

## 5. Primary tests

The same tests as for T1 (`docs/preregistration.md`), with `scripts/confirmatory_t2.py`:

- **Metric:** strict exact match (after the brackets are removed).
- **Family A, 6 tests:** final − parent DiD, one per noise type. Paired bootstrap over items
  (10,000 resamples), 95% CI, two-sided p.
- **Family B, 6 tests:** Stage-1 − parent conditional retention, on the items that both models answer
  correctly when clean.
- **Family C, 6 tests:** final − Stage-1 conditional retention.
- Holm correction within each family, α = 0.05.
- The script also checks the design (models, revisions, copy mode, clean shots, items, noise cells,
  the same number of records per model). Its design check passed on the pilot-3 data.

## 6. What counts as support

- H1: the zero_width DiD is positive and its Holm-corrected p < 0.05.
- H2 and H3: for each named noise type, the retention difference has the predicted sign and its
  Holm-corrected p < 0.05.
- Expected 95% CI half-widths of the final − parent DiD (pilot SD): zero_width ±0.06, joiner_insert
  ±0.05, vowel_split ±0.04, nukta_precompose ±0.11, nukta_decompose ±0.12, punct_insert ±0.03.
  The nukta tests have low power.
- We report every test, also the tests that do not support a prediction.

## 7. Secondary analyses (not confirmatory)

- The same tests with the `contains` metric and with normalized EM.
- Gold scoring: forced-decoding bits per byte, tf_em.
- Failure types per model and noise type; answers that do not start with `[`; broken characters.
- Input length: subword tokens against bytes, for clean and noisy input.
- RQ4: the T2 final − parent DiDs next to the T1 DiDs for the noise type that both tasks have
  (zero_width 0.1) and the control (punct_insert 0.1). Descriptive only: the two tasks use different
  formats (T2 marks the span).

## 8. Compute plan

- 3,038 prompts per model. Estimate: approximately 2.5 hours on Kaggle 2 × T4 (GPU 0: final, then
  the parent; GPU 1: Stage 1).
- If the run stops, it continues from the last record (the runner resumes by key).

## 9. Deviations

None in the design, the data or the tests (results: `docs/main_t2.md`).

- The run took 3.45 hours (estimate in section 8: 2.5 hours).
- Section 3.4 of `docs/main_t2.md` (precomposed nukta letters on the clean items, and the type of error) was not planned. It was added after the results were seen, and it is marked as exploratory.

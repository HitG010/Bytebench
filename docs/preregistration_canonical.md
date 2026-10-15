# Preregistration: T1 canonical mode v2 (RQ2)

**Status: FROZEN on 15 October 2026** (approved by the student; git tag `prereg-canonical`,
together with `configs/t1_canonical.yaml` and `scripts/confirmatory_canonical.py`). Do not change
the predictions, the primary tests or the configuration. Record any deviation in section 10.

Based on two pilots (`docs/pilot_canonical.md`). The main run uses new items only.

## 1. Question

RQ2 (`docs/research_plan.md`): when the gold is the clean (canonical) form of the ID, does the byte
model keep its advantage over its subword parent? Prediction P2 (written before any data): the
advantage is smaller or reversed.

## 2. Data

- Task T1: synthetic Indian identifiers in English and Hinglish sentences.
- Config `configs/t1_canonical.yaml`. New items `t1-01000` to `t1-01899` (900 items). The first
  1,000 items are the T1 items and are not used, except as shots.
- Primary noise types (the noise can be undone from the text and the ID format): homoglyph
  (rate 0.2, seeds 0, 1, 2), random_case (0.5), separator_swap (1.0), space_delete (1.0),
  space_insert (0.1), zero_width (0.1). Control: punct_insert (0.1, context only; the ID does not
  change).
- Not in the main run: antspeak, drop and repeat. They are at the floor in canonical mode in both
  pilots (strict EM 0.00–0.07); their pilot results are reported as they are.
- Draws that the noise does not change, and draws that fail the validity filter, are removed
  before the run. No other items are removed.
- Local build: `t1_canon_clean.jsonl` SHA-256 `d408e719…0277`, `t1_canon_perturbed.jsonl`
  `f2bbba5c…eba7`. The kernel rebuilds the data and prints its SHA-256; it must be the same.

## 3. Models and settings

- Bolmo-1B set: OLMo-2 1B (parent), Bolmo-1B-Stage1, Bolmo-1B (final). Revisions as pinned in
  `configs/models.yaml`.
- Kaggle T4, float32, batch size 1. Greedy decoding, stop at a newline, output budget 2 × gold
  bytes + 8. No gold scoring.
- Prompts: 4 shots of the same slot. All 4 are items that the test item's noise changes; 2 are
  shown with that noise and 2 clean, in a random order that is fixed per item. The clean and the
  noisy version of a test item get the same shots.
- Both modes. Copy mode: the gold and the shot answers are the IDs as shown. Canonical mode: the
  gold and the shot answers are the clean IDs.
- If a model gives different revisions or settings, the run is not valid.

## 4. Measure

**Conditional retention.** For one noise type and one mode: the items that both compared models
answer correctly when clean (strict EM). For each such item: (second model's strict EM on the noisy
version) − (first model's), averaged over seeds. It removes the effect of different clean accuracy,
which distorts the DiD in these data (pilot 2: zero_width DiD +0.200 against retention +0.043).

**Pooled value of an item:** the mean of its values over the six primary noise types in which the
item qualifies.

**RQ2 contrast of an item:** canonical retention difference − copy retention difference, for each
noise type where the item qualifies in both modes, then pooled.

## 5. Predictions

| ID | Prediction | Source |
|---|---|---|
| P2 | RQ2 contrast, final − parent, pooled: < 0 | Research plan (before any data). Both pilots agree in direction: −0.032 and −0.027 (CIs include 0). |

No direction is predicted for the single noise types (family S); they are two-sided.
The control (punct_insert) is expected to be near 0; it is a check of the design, not a test.

The pilots suggest that the effect is small. With about 810 items in the test, the 95% CI
half-width is about 0.03 (item SD about 0.44). A null result is a possible outcome and will be
reported as such.

## 6. Tests

- **Primary (1 test):** the pooled RQ2 contrast, final − parent. Paired bootstrap over items
  (10,000 resamples), 95% CI, two-sided p-value. α = 0.05.
- **Family S (6 tests):** the RQ2 contrast, final − parent, for each primary noise type. Holm
  correction within the family, α = 0.05.
- Script: `scripts/confirmatory_canonical.py`. Its design check passed on the pilot-2 data.

## 7. What counts as support

- P2 is supported if the pooled contrast is negative and p < 0.05.
- If p ≥ 0.05, P2 is not supported; we report the estimate and its CI (a CI within ±0.05 shows that
  any difference is small).
- Family S: a noise type shows a difference if its Holm-corrected p < 0.05.
- We report every test, also the tests that do not support a prediction.

## 8. Secondary analyses (not confirmatory)

- Pooled retention differences in each mode (final − parent).
- Stage 1 against the parent and final against Stage 1 (RQ3), with the same measures. Stage 1 has
  a low clean accuracy (about 0.5), so its results are less reliable.
- Strict EM per model, mode and noise type; the DiD as in the T1 main run.
- In canonical mode: how often a model writes the ID with the noise still in it.
- The pilot results for antspeak, drop and repeat.

## 9. Compute plan

- 14,094 prompts per model. Estimate: about 3.5 hours on Kaggle 2 × T4 (GPU 0: final, then the
  parent; GPU 1: Stage 1).
- If the run stops, it continues from the last record (the runner resumes by key).

## 10. Deviations

None. The main run (15 October 2026) followed the plan; results in `docs/main_canonical.md`.

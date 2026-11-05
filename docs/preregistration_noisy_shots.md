# Preregistration: T1 copy mode with noisy shots (RQ1, shot design)

**Status: FROZEN on 5 November 2026** (approved by the student; git tag `prereg-noisy-shots`, together
with `configs/t1_noisy_shots.yaml`, `scripts/confirmatory_shots.py` and `kaggle/noisy_shots/`). Do not
change the predictions, the primary tests or the configuration. Record any deviation in section 10.

Phase B, run 1 (`docs/research_plan.md`). Reason: the pre-submission review (`docs/exploratory.md`,
section 4).

## 1. Question

In the T1 main run all four shots are clean, so a noisy test item breaks the pattern of the shots.
The 1B byte model lost less accuracy than its parent under several noise types. Does this advantage
depend on the shots? We run the **same items and noise draws** with shots that show the noise, and
compare the two designs item by item.

What we know before this run:

- The T1 main run (clean shots): all results.
- The copy mode of the canonical v2 run (noisy shots, **other** items), final − parent retention:
  homoglyph +0.021, random_case +0.028, separator_swap +0.021. T1 main run: +0.071, +0.106, +0.059.
  That comparison is across items, and antspeak, drop and repeat were not in the run.
- A paired preview on the 100 pilot items (T1 pilot and canonical pilot 2): pooled design contrast
  −0.023 [−0.086, +0.040], 85 items. The result is not clear.

These noisy-shot prompts on items 100–999 have never run.

## 2. Data

- Task T1, config `configs/t1_noisy_shots.yaml`: the items and noise draws of the T1 main run. Items
  `t1-00100` to `t1-00999` (900 items), seed 13; ten noise types, with one rate each (homoglyph:
  three seeds, averaged per item).
- Shot pool: the 1,000 clean T1 items, as in the T1 main run.
- `t1_identifiers.jsonl` SHA-256 `f65874cb…0023`, `t1_main_perturbed.jsonl` `970b674e…9c9b`. The
  kernel rebuilds the data and stops if a SHA-256 is different.
- No item is removed. All 11,260 prompts per model were built without a model before this draft
  (5,765 noisy draws, 5,495 runs of clean items): no prompt fails.

## 3. Models and settings

- Bolmo-1B set: OLMo-2 1B (parent), Bolmo-1B-Stage1, Bolmo-1B (final). Revisions as pinned in
  `configs/models.yaml`.
- Kaggle T4 × 2, float32, batch size 1. Greedy decoding, stop at a newline, output budget 2 × gold
  bytes + 8. No gold scoring. The kernel stops if the GPUs are not two T4s.
- **The only change from the T1 main run is the shots.** 4 shots of the same slot, all items that the
  test item's noise changes; 2 are shown with that noise and 2 clean, in a random order that is fixed
  per item (as in the canonical v2 run). Copy mode: the shot answers are the IDs as shown. The clean
  and the noisy version of a test item get the same shots.
- The clean-shot condition is the T1 main run. It does not run again.
- **Environment check.** The design contrast compares two runs, so a change of the Kaggle image could
  look like an effect of the shots. Before its noisy-shot prompts, each model runs items
  `t1-00100`–`t1-00119` and their noise draws with clean shots, and the script compares the outputs
  with the T1 main run. If fewer than 99% are the same, we run the whole clean-shot condition again in
  the new environment before the analysis (about 2 hours), and use it instead of the T1 main run in
  all tests of this file.

## 4. Measures

Strict EM, copy mode.

**Conditional retention, final − parent.** For one noise type and one shot design: the items that
both models answer correctly when clean, in that design. For each such item: (final model's noisy EM)
− (parent's noisy EM), seeds averaged. We use it because the DiD also shows differences in clean
accuracy (T1 main run, space_insert: DiD +0.035, retention +0.004; space_delete: +0.065, 0.000). The
DiD is reported as a secondary measure.

**Design contrast of an item:** retention difference with noisy shots − with clean shots, for each
noise type where the item qualifies in both designs. A pooled value is the mean over these noise
types, so each item has one value.

## 5. Predictions

| ID | Prediction | Source |
|---|---|---|
| P-S | Design contrast, pooled over antspeak, homoglyph, random_case and separator_swap: < 0 | The cross-item comparison in section 1. The paired preview has the same sign, but its CI includes 0. |

These four noise types change the ID and have a significant family A advantage in the T1 main run. No
direction is predicted for the tests of a single noise type.

**Selection.** We chose the four noise types because they were significant with clean shots, so part
of a negative contrast can be regression to the mean. The contrast pooled over the noise types that
were not selected (section 8) shows the size of this effect, as far as it can.

The preview gives an item SD of about 0.31, so about 750 items give a 95% CI half-width of about 0.02.
A null result is a possible outcome and will be reported as such.

## 6. Tests

- **Primary (1 test):** the pooled design contrast. Paired bootstrap over items (10,000 resamples,
  seed 0), 95% CI, two-sided p-value. α = 0.05.
- **Family S (10 tests):** the design contrast for each noise type. Two-sided. Holm within the family,
  α = 0.05.
- **Family N (10 tests):** final − parent retention with noisy shots for each noise type, on the items
  that qualify with noisy shots. Two-sided. Holm within the family, α = 0.05.
- **Sensitivity (not a second decision rule):** the same tests with a bootstrap over the carrier
  templates (`cluster_bootstrap`), because items with the same template are not independent.
- Items are in sorted order, so the results do not depend on the hash seed of the process.
- Script: `scripts/confirmatory_shots.py`. Its design check and tests passed on the pilot data
  (items 0–99).

## 7. What counts as support

- P-S is supported if the pooled contrast is negative and p < 0.05. If the template-cluster p is also
  below 0.05, we call the result robust to the templates; if not, we say so.
- If p ≥ 0.05, P-S is not supported. A CI within ±0.05 then shows that any difference is small.
- Family S: the shots change the advantage for a noise type if its Holm p < 0.05.
- Family N: the byte model has an advantage (or a disadvantage) with noisy shots for a noise type if
  its Holm p < 0.05 and the estimate is positive (negative).
- We report every test, also the tests that do not support a prediction.

## 8. Secondary analyses (not confirmatory)

- The design contrast pooled over the noise types that were not selected: drop, space_insert,
  zero_width.
- The pooled contrast with normalized EM and with `contains`.
- The DiD, final − parent, in both designs on the same items.
- Stage 1 − parent and final − Stage 1 retention with noisy shots, also with the punct_insert control
  subtracted per item (`docs/exploratory.md`, section 1).
- Strict EM per model, noise type and design, also on the clean items.
- What the parent and the final model write for a noisy ID in each design: as written, the clean form,
  or other.

## 9. Compute plan

- 11,260 prompts per model, plus the environment check (about 150 prompts per model). Estimate: about
  3 hours on Kaggle 2 × T4 (GPU 0: final, then the parent; GPU 1: Stage 1), from the canonical v2 run
  (14,094 prompts per model in 3.5 hours). Account `hiteshfigureout`.
- If the run stops, it continues from the last record (the runner resumes by key).

## 10. Deviations

None. The main run (5 November 2026) followed the plan; results in `docs/main_noisy_shots.md`.

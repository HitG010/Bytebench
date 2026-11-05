# Preregistration: T1 canonical mode at 8B (RQ2)

**Status: FROZEN on 5 November 2026** (approved by the student; git tag `prereg-canonical-8b`, together
with `scripts/confirmatory_canonical_8b.py` and `kaggle/canonical_8b/`). Do not change the predictions,
the primary tests or the settings. Record any deviation in section 10.

Phase B, run 2 (`docs/research_plan.md`). The design is that of the 1B canonical run
(`docs/preregistration_canonical.md`, `docs/main_canonical.md`), with the same config, items, noise
draws and shots. There is no 8B pilot.

## 1. Question

RQ2 for a second model set: when the gold is the clean form of the ID, does Bwen-8B keep less of its
accuracy than its parent Qwen3-8B-Base, relative to copy mode? The paper now says what canonical mode
"would" show at 8B without data. The 8B main run showed that the 8B models often remove the noise in
copy mode, where this is an error. In canonical mode it is the correct answer.

Results known before this run:

- 1B, the same items: RQ2 contrast −0.045 [−0.068, −0.022], final − parent. Family S: homoglyph −0.114
  and separator_swap −0.108 are significant.
- 8B, T1 main run (clean shots, copy mode, **other** items): Qwen3-8B-Base removes the zero-width spaces
  in 277 of 588 draws, Bwen-8B in 134. Under antspeak and space_insert both models remove the inserted
  spaces about equally often.

This is not a clean test of model size: the parent family and its tokenizer are different from the 1B
set (`docs/preregistration_8b.md`, section 1).

## 2. Data

- Task T1, config `configs/t1_canonical.yaml` (frozen with the 1B run; not changed). Items `t1-01000` to
  `t1-01899` (900 items, `--offset 1000`).
- Primary noise types: homoglyph (rate 0.2, seeds 0, 1, 2), random_case (0.5), separator_swap (1.0),
  space_delete (1.0), space_insert (0.1), zero_width (0.1). Control: punct_insert (0.1, context only).
- antspeak, drop and repeat are not in the run. They were excluded from the 1B run because they were at
  the floor there; they could behave differently at 8B, but we keep the design of the 1B run so that the
  two runs compare directly.
- `t1_canon_clean.jsonl` SHA-256 `d408e719…0277`, `t1_canon_perturbed.jsonl` `f2bbba5c…eba7`. The kernel
  rebuilds the data and stops if a SHA-256 is different.
- NFC changes no text in this data (checked for the 900 clean items and 3,664 noise draws: contexts,
  spans and clean forms), so the 8B tokenizers read all of it as written.

## 3. Models and settings

- Qwen3-8B-Base (parent) and Bwen-8B (final). Revisions as pinned in `configs/models.yaml`.
- **Stage 1 does not run.** The question is about final − parent, and Stage 1 would add about 5.7
  GPU-hours.
- Kaggle 2 × T4, float16, batch size 1, as in the Bwen-8B main runs: each model is split over both GPUs
  (`--device split`), loaded one shard at a time, with the local xLSTM layers of the byte model in
  float32. transformers 4.57.3, xlstm 2.0.4. The kernel stops if the GPUs are not two T4s.
- As in the 1B canonical run: 4 shots of the same slot, all items that the test item's noise changes;
  2 shown with that noise and 2 clean, in a random order fixed per item. The clean and the noisy version
  of a test item get the same shots. Both modes. Copy mode: the gold and the shot answers are the IDs as
  shown. Canonical mode: the clean IDs. Greedy decoding, stop at a newline, output budget 2 × gold bytes
  + 8. No gold scoring.
- Command for each model: `scripts/run_eval.py --config configs/t1_canonical.yaml --offset 1000
  --triplets bwen8b --roles <role> --device split --dtype float16 --shard-dir <folder>
  --output-dir results/canonical_8b`.
- The run is not valid if a record has a different revision, a dtype other than float16, or fewer than
  2 GPUs.

## 4. Metric and measures

- **Metric: NFC exact match (`em_nfc`)**, as in the Bwen-8B main runs. The gold is not changed by NFC in
  this data. Strict EM is reported as a secondary metric.
- **Conditional retention, RQ2 contrast and pooled values:** as in the 1B run
  (`docs/preregistration_canonical.md`, section 4). For one noise type and one mode: the items that both
  models answer correctly when clean; per item, (final model's noisy EM) − (parent's), seeds averaged.
  RQ2 contrast of an item: canonical retention difference − copy retention difference, for each noise
  type where the item qualifies in both modes; the pooled value is the mean over these noise types.

## 5. Predictions

| ID | Prediction | Source |
|---|---|---|
| P2-8B | RQ2 contrast, final − parent, pooled over the six primary noise types: < 0 | The 1B result (−0.045). The 8B parent also removes the noise more often than Bwen-8B under zero_width in the main run. |

No direction is predicted for the single noise types (family S); they are two-sided. The control
(punct_insert) is expected to be near 0; it is a check of the design, not a test.

A null result is a possible outcome and will be reported as such: the two 8B models removed spaces
about equally often in the main run, and their clean accuracy is close to the ceiling. On the same items
at 1B, the 95% CI half-width of the pooled contrast was 0.023 (816 items).

## 6. Tests

- **Primary (1 test):** the pooled RQ2 contrast, final − parent. Paired bootstrap over items (10,000
  resamples, seed 0), 95% CI, two-sided p-value. α = 0.05.
- **Family S (6 tests):** the RQ2 contrast, final − parent, for each primary noise type. Holm correction
  within the family, α = 0.05.
- **Sensitivity (not a second decision rule):** the same tests with a bootstrap over the carrier
  templates.
- Items are in sorted order, so the results do not depend on the hash seed of the process (the frozen 1B
  script does not do this; `paper/main.tex`, Appendix "Deviations").
- Script: `scripts/confirmatory_canonical_8b.py`. On the 1B records it gives the 1B values exactly
  (−0.045 [−0.068, −0.022]; homoglyph −0.114, separator_swap −0.108), and its design check passes.

## 7. What counts as support

- P2-8B is supported if the pooled contrast is negative and p < 0.05. If the template-cluster p is also
  below 0.05, we call the result robust to the templates; if not, we say so.
- If p ≥ 0.05, P2-8B is not supported. A CI within ±0.05 then shows that any difference is small.
- Family S: a noise type shows a difference if its Holm p < 0.05.
- We report every test, also the tests that do not support a prediction.

## 8. Secondary analyses (not confirmatory)

- Pooled and per-noise-type retention differences in each mode, final − parent. The canonical-mode
  difference is reported, but a negative value alone is not called a reversal.
- The punct_insert control. The primary contrast with strict EM.
- EM per model, mode and noise type; the DiD as in the T1 main run.
- In canonical mode: how often a model writes the clean form, the ID with the noise still in it, or
  another answer.
- The same measures of the 1B run next to the 8B values. Descriptive only (section 1).

## 9. Compute plan

- 14,094 prompts per model. From the speed of the Bwen-8B main runs (1.17 s and 1.41 s per prompt):
  `bytebench-canonical-8b-parent` about 4.6 hours, `bytebench-canonical-8b-final` about 5.5 hours, plus
  about 5 minutes to load each model. Total: about 10.3 GPU-hours. Account `hiteshfigureout`.
- One model per kernel, because each model uses both GPUs. The kernels can run in any order. No new
  prompt starts after 11 hours; if a kernel does not finish, a new kernel continues from its records
  (`kaggle/canonical_8b/prepare.py --resume`).
- The tests run when both kernels have finished.

## 10. Deviations

None. The main run (5–6 November 2026) followed the plan; results in `docs/main_canonical_8b.md`.

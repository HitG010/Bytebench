# Preregistration: string probe (digit strings) and bfloat16 check of the Bolmo-7B set

**Status: FROZEN on 13 November 2026** (approved by the student; git tag `prereg-digits`, together with
`configs/strings_main.yaml`, `src/bytebench/data/strings.py`, `scripts/confirmatory_digits.py`,
`scripts/dtype_check_7b.py` and `kaggle/strings/`). Do not change the predictions, the primary tests or the settings.
Record any deviation in section 11.

Based on the exploratory analysis of 13 November 2026 (`docs/exploratory_segmentation.md`).

## 1. Questions

The exploratory analysis found that the copy errors of the byteified models follow the digit segmentation of the
parent tokenizer. OLMo-2 and Olmo 3 group digits (mostly three digits per token); Qwen3 has one token per digit. On
the 49 clean T1 order IDs with 18 digits, Bolmo-7B is correct once (parent: 49), Bolmo-1B scores 0.69 (parent 0.88),
and Bwen-8B scores 1.00. This result has three weak points: it was found after the results were known, it has 49 items
of one format, and the 7B set ran in float16.

- **Q1 (probe):** on new plain digit strings, do the Bolmo models copy long strings less accurately than their
  parents, and does Bwen-8B not?
- **Q2 (probe):** do separators remove the deficit?
- **Q3 (precision):** do the 7B results that the paper uses hold in bfloat16, the dtype of the released models?

Not in this preregistration: noise on the probe strings, canonical mode, the Blama-8B set.

## 2. Data

Config `configs/strings_main.yaml`, generator `src/bytebench/data/strings.py`, seed 13. No noise.

- Lengths: 6, 10, 14, 18 and 22 characters. Formats: `digits` (plain digit string, first digit not 0), `grouped` (the
  same digits with a hyphen after every 4 digits), `letters` (plain uppercase letters).
- 70 items for each of the 15 cells: 1,050 items. Items `tp-00000`–`tp-00149` (10 per cell) are smoke items. **The
  main run uses `tp-00150`–`tp-01049`: 60 items per cell, 900 prompts per model.**
- Each string is in one of six carrier sentences (three English, three Hinglish) with the slot name "reference code".
- File `data/processed/tp_strings.jsonl`, SHA-256
  `7462fca1dc35d813e2f3482fd223fdebc7496b36b167f28e1ac89349af19fa19`. The kernels build the file and stop if the
  SHA-256 is different.

## 3. Models and settings

| Set | Models | Dtype and device |
|---|---|---|
| Bolmo-1B | OLMo-2 1B, Bolmo-1B-Stage1, Bolmo-1B | float32, one T4 |
| Bolmo-7B | Olmo-3-1025-7B, Bolmo-7B-Stage1, Bolmo-7B | float16, split over two T4s |
| Bwen-8B | Qwen3-8B-Base, Bwen-8B-Stage1, Bwen-8B | float16, split over two T4s |

- Revisions as pinned in `configs/models.yaml`. The settings of each set are the settings of its main runs
  (`docs/preregistration.md`, `docs/preregistration_7b.md`, `docs/preregistration_8b.md`).
- Prompt: the copy instruction, 4 clean shots, the test text. The shots have the format of the test item and any
  length (`meta.shot_group`; shot seed 13). Copy mode, greedy decoding, batch size 1, stop at a newline, output budget
  2 × gold bytes + 8, gold scoring on.
- Command for each model: `scripts/run_eval.py --config configs/strings_main.yaml --offset 150 --triplets <set>
  --roles <role> --dtype <dtype> --device <device> --output-dir results/strings_main`.
- The run is not valid if a record has a different revision, another dtype, or (7B, 8B) fewer than 2 GPUs.

## 4. Metric

**Strict exact match (`em_strict`)** for all three sets. The strings are ASCII, so NFC changes nothing.

## 5. Predictions and primary tests

"Long" strings have 14, 18 or 22 characters (180 items per format). "Short" strings have 6 or 10 (120 items).

| ID | Set | Contrast on the long plain digit strings | Prediction |
|---|---|---|---|
| H1 | Bolmo-7B | final − parent exact match | < 0 |
| H2 | Bolmo-1B | final − parent exact match | < 0 |
| H3 | Bolmo-7B | (final − parent, grouped) − (final − parent, digits), pairs with the same digits | > 0 |
| H4 | Bolmo-1B | the same | > 0 |
| H5 | Bolmo-7B and Bwen-8B | (final − parent, Bolmo-7B) − (final − parent, Bwen-8B), the same items | < 0 |
| H6 | Bolmo-1B and Bwen-8B | (final − parent, Bolmo-1B) − (final − parent, Bwen-8B), the same items | < 0 |
| H7 | Bwen-8B | final − parent exact match | 95% CI inside [−0.05, +0.05] |

- Script: `scripts/confirmatory_digits.py --results results/strings_main`.
- H1 to H6: paired bootstrap over items or pairs (10,000 resamples, seed 0), 95% CI, two-sided p, **Holm correction
  over the six tests**, α = 0.05. A prediction is supported if the estimate has the predicted sign and its Holm
  p < 0.05.
- H7 is an equivalence test with the margin 0.05. It is not in the Holm family.
- We report every test, also the tests that do not support a prediction.

**Why these predictions.** T1, 18-digit order IDs: final − parent −0.980 at 7B and −0.184 [−0.367, −0.020] at 1B;
0.000 at 8B. T1 order IDs with separators: Bolmo-7B 1.00. **H2 and H4 can fail:** the 1B effect in T1 is small and its
interval is wide. The probe is not the T1 format: the strings have no `OD` prefix, the carrier sentences are new, and
the shots have mixed lengths. A null result is a possible outcome, and we will report it.

## 6. Secondary analyses (not confirmatory)

- Exact match per set, model, format and length; final − parent per cell with 95% CI (the accuracy curve by length).
- Stage 1 in every cell.
- Letter strings: no prediction. All three parents merge letters into tokens of more than one letter, so a deficit
  can occur in all three sets.
- Short strings: final − parent per set and format.
- The kinds of wrong answers on the long plain digit strings: shorter, longer, the same length.

## 7. Precision check of the Bolmo-7B set (bfloat16)

The released Bolmo models have the dtype bfloat16. The 7B runs used float16, because float32 does not fit on two T4s
and bfloat16 is 2.3 times slower (`docs/smoke_7b.md`). On 20 smoke prompts, float16 and bfloat16 gave the same answer
on 16 (Stage 1) and 18 (final).

The kernel `7b-bf16` runs these prompts again in bfloat16, with all other settings the same:

| Cell | Prompts per model | Float16 records |
|---|---|---|
| T1: items `t1-00100`–`t1-00399` that have a repeat draw, clean and repeat | about 408 | `results/main_7b` |
| T2: main items that have a nukta_precompose draw, clean and nukta_precompose | 238 | `results/main_7b` |
| Probe: plain digit strings, all lengths | 300 | `results/strings_main` |

Script: `scripts/dtype_check_7b.py`. For each cell and model it gives the share of prompts with the same answer and
the exact match in both dtypes. **Decision rule:** a 7B result holds in bfloat16 if the bfloat16 estimate on these
items has the same sign as the float16 estimate and its 95% interval does not contain 0. The three results:

- P1: final − parent retention under repeat < 0 (T1);
- P2: final − parent DiD under nukta_precompose < 0 (T2);
- P3: final − parent exact match on the long plain digit strings < 0 (probe; only if H1 is supported in float16).

If a result does not hold in bfloat16, the paper must say so and must not use the float16 result as a finding.
A float32 reference is still not possible on this hardware; the paper keeps this limit.

## 8. Smoke test

Date: 13 November 2026, before the freeze. The three 1B models ran the 150 smoke items (`tp-00000`–`tp-00149`,
10 per cell) on the Mac GPU (MPS, float32; `results/strings_smoke`, not in git). No main item ran on any model, and no
7B or 8B model ran the probe.

- All 450 prompts gave a record; `scripts/confirmatory_digits.py --smoke` reported no design problem.
- Speed: 0.6 to 0.9 s per prompt at 1B.
- **We saw these smoke results before the freeze** (30 long plain digit strings; not a result): parent 1.00,
  Bolmo-1B 0.70, Bolmo-1B-Stage1 0.00; with groups Bolmo-1B 1.00. The wrong answers of Bolmo-1B drop or repeat digits
  after about 14 digits, as in T1. The predictions of section 5 were written before the smoke test, from the T1
  result, and the smoke test did not change them.

## 9. Compute plan

| Kernel | Jobs | Estimate |
|---|---|---|
| `bytebench-strings-1b` | probe, three 1B models | about 1 h |
| `bytebench-strings-7b` | probe, three 7B models | about 2.5 h |
| `bytebench-strings-8b` | probe, three 8B models | about 3 h |
| `bytebench-strings-7b-bf16` | bfloat16 check, three 7B models, three cells | about 6 h |

About 12.5 GPU-hours with the time to load the models. Account `devyashb` (code dataset `devyashb/bytebench-code`). Each 7B and 8B kernel runs one model at a time. No new prompt
starts after 11 hours; `kaggle/strings/prepare.py --resume` continues from the records of an earlier kernel.

## 10. What we will report

- The seven tests with estimates, intervals and verdicts; the accuracy curves by length for all nine models.
- The bfloat16 check: the agreement table and the three results in both dtypes.
- The exploratory T1 result (49 items) stays marked as exploratory. The probe is its confirmatory test.

## 11. Deviations

Written on 14 November 2026, after the runs. Results: `docs/main_digits.md`.

- No change of the predictions, the primary tests, the items or the settings.
- 8B kernel: the first kernel stopped when the download of Bwen-8B failed, after the parent had run. A second kernel
  (`bytebench-strings-8b-resume`) ran the same three commands from the start, because Kaggle did not accept the failed
  kernel as an input. The parent gave the same answer on 900 of 900 prompts in the two kernels. The analysis uses the
  records of the second kernel.

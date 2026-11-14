# Preregistration: string probe on the Blama-8B set

**Status: FROZEN (15 November 2026).** Git tag `prereg-blama`, together with `scripts/confirmatory_blama.py`,
`scripts/digit_tokens.py` and `kaggle/strings/`. The student approved the document before the freeze. The
tokenizer check (section 2) and the smoke test (section 9) were done before the freeze. At the time of the freeze,
no Blama model and no Llama 3 model has run a string of 14 or more characters in this project. Code build of the
main kernel: `f9017699cac4`.

Based on the string probe of the three other sets (`docs/preregistration_digits.md`, results in
`docs/main_digits.md`). We know all results of that probe.

## 1. Question

The first probe found that Bolmo-1B and Bolmo-7B cannot copy long plain digit strings that their parents copy, and
that Bwen-8B can. The OLMo tokenizers split digit strings into tokens of three digits; Qwen3 has one token per digit.
But the two Bolmo sets also have parents of one family (OLMo), so the probe cannot separate the tokenizer from the
parent family. The Bolmo sets and the Bwen set also differ in size.

The Blama-8B set has a parent of a third family (Llama 3) and the size of the Bwen-8B set.

- **Q1:** does Blama-8B copy long plain digit strings less accurately than its parent?
- **Q2:** do separators remove the deficit?
- **Q3:** is the deficit larger than in the Bwen-8B set, which has the same size?

Not in this preregistration: noise, canonical mode, the T1 and T2 tasks on the Blama-8B set.

## 2. Tokenizer check (before the freeze, no model runs)

Command: `python scripts/digit_tokens.py`. It gives, for each parent tokenizer at its pinned revision, the number
of digits in each token of the 300 plain digit strings of the main items.

| Parent | Digits per token | Split of 18 digits |
|---|---|---|
| OLMo-2 1B, Olmo 3 7B | 2.80 | 3-3-3-3-3-3 (all strings) |
| Qwen3-8B-Base | 1.00 | one token per digit (all strings) |
| Meta-Llama-3-8B | 2.80 | 3-3-3-3-3-3 (all strings) |

Result (15 November 2026): the Llama 3 tokenizer splits each of the 300 strings as the OLMo tokenizers do, in
tokens of three digits from the left (6 digits: 3-3; 10: 3-3-3-1; 14: 3-3-3-3-2; 22: 3-3-3-3-3-3-3-1). The
condition that we wrote before this check (more than 2 digits per token) is true, so the predictions of section 6
apply.

## 3. Data

The items of the first probe, with no change: config `configs/strings_main.yaml`, file
`data/processed/tp_strings.jsonl`, SHA-256 `7462fca1dc35d813e2f3482fd223fdebc7496b36b167f28e1ac89349af19fa19`.
The main run uses `tp-00150`–`tp-01049` (60 items per cell, 900 prompts per model). The kernel builds the file and
stops if the SHA-256 is different.

## 4. Models and settings

| Role | Model | Revision |
|---|---|---|
| parent | `meta-llama/Meta-Llama-3-8B` | `8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920` |
| Stage 1 | `allenai/Llama-3-Blama-8B-Stage1` | `7a0850645208bb3109db9bd4a480517d89b655af` |
| final | `allenai/Llama-3-Blama-8B` | `1349fc101b0c25b060e2912b9cc6a7ce82c50be3` |

- The settings of the Bwen-8B set in the first probe: float16, one model split over two T4s, the mLSTM layers of the
  byte models in float32, checkpoint loaded one shard at a time. Prompt, shots, decoding and output budget as in
  `docs/preregistration_digits.md`, section 3.
- Command for each model: `scripts/run_eval.py --config configs/strings_main.yaml --offset 150 --triplets blama8b
  --roles <role> --dtype float16 --device split --output-dir results/strings_blama`.
- The run is not valid if a record has a different revision, another dtype, or fewer than 2 GPUs.
- The parent and the tokenizer of the byte models are gated. The kernel reads a Hugging Face token from a private
  Kaggle dataset (`scripts/kaggle_token.py`); the token is not in the code or in the logs.

## 5. Metric

Strict exact match (`em_strict`). The strings are ASCII.

## 6. Predictions and primary tests

On the long plain digit strings (14, 18 and 22 digits; 180 items):

| ID | Contrast | Prediction |
|---|---|---|
| B1 | final − parent exact match in the Blama-8B set | < 0 |
| B2 | (final − parent, with hyphens) − (final − parent, plain digits), pairs with the same digits | > 0 |
| B3 | (final − parent, Blama-8B set) − (final − parent, Bwen-8B set), the same items | < 0 |

- Script: `scripts/confirmatory_blama.py`. The Bwen-8B records are those of the first probe (`results/strings_main`).
- Paired bootstrap over items or pairs (10,000 resamples, seed 0), 95% CI, two-sided p, **Holm correction over the
  three tests**, α = 0.05. A prediction is supported if the estimate has the predicted sign and its Holm p < 0.05.
- We report every test, also the tests that do not support a prediction.

**Why these predictions.** In the first probe, the two sets whose parents group digits have a deficit (final − parent
−0.689 and −0.433), and the set with one token per digit has none (0.000). If the digit tokens of the parent are the
cause, Blama-8B has a deficit too.

**The predictions can fail.** Blama-8B has another parent family and possibly other training data. Bwen-8B, of the
same size, makes no error on these strings; size alone can be sufficient to copy them.

## 7. What each result will mean

We write this before the run, so that the result cannot change the reading.

- **B1 and B3 supported:** a deficit on long digit strings occurs in two parent families whose tokenizers group
  digits, and not in the family with one token per digit; at 8B it occurs with one tokenizer and not with the
  other. The paper can then say that parent family and size do not explain the deficit. Tokenizer and Stage-2 data
  of each set stay confounded: one set has one token per digit.
- **B1 not supported, and the 95% interval of final − parent inside [−0.05, +0.05]:** the segmentation explanation
  is not sufficient. The paper must then say that the deficit is a property of the Bolmo sets, and must not give
  the parent's digit tokens as its explanation.
- **Any other result** (a small deficit, or a wide interval): the paper reports the estimate and says that the
  evidence for the segmentation explanation is mixed.

## 8. Secondary analyses (not confirmatory)

- Exact match per model, format and length; final − parent per cell with 95% CI.
- Stage 1 in every cell. In the first probe, the Stage-1 models copy 0 (7B), 1 (1B) and 179 (8B) of the 180 long
  plain digit strings.
- Letter strings: no prediction.
- The kinds of wrong answers on the long plain digit strings, and the index of the first wrong digit.

## 9. Smoke test (before the freeze)

Kernel `bytebench-strings-blama-smoke`: the three Blama-8B models run the **short** strings of the smoke items
(`tp-00000`–`tp-00149`, lengths 6 and 10: 60 prompts per model) with the settings of section 4. The purpose is to
check that the models load and give records. The smoke test has no string of 14 or more digits, so it gives no
information on the primary tests.

Result (15 November 2026, kernel version 1, code build `257b0496b2fe`): the three models loaded with the pinned
revisions in float16 on two GPUs and gave 60 records each; the data file had the SHA-256 of section 3;
`scripts/confirmatory_blama.py --smoke` found no design problem. The kernel ran for 20 minutes.

We saw these exact-match values before the freeze (10 items per cell):

| Format | Length | Parent | Stage 1 | Final |
|---|---|---|---|---|
| digits | 6 | 10 | 10 | 10 |
| digits | 10 | 10 | 0 | 10 |
| grouped | 6 | 10 | 10 | 10 |
| grouped | 10 | 10 | 10 | 10 |
| letters | 6 | 10 | 5 | 10 |
| letters | 10 | 10 | 1 | 8 |

The final model and the parent copy all 20 short plain digit strings, so the smoke test shows no deficit of the
final model. The Stage-1 model fails on all 10 plain strings of 10 digits (it writes the last digits two times).
This tells us that the interface alone has a problem with digits in this set; it does not tell us the result of
B1, B2 or B3, which compare the final model with the parent on strings of 14 or more digits. The predictions of
section 6 were written before the smoke test and did not change after it.

## 10. Precision check (bfloat16)

Kernel `bytebench-strings-blama-bf16`: the three models run the 300 plain digit strings again in bfloat16, with all
other settings the same (records in `results/dtype_blama`). Rule, as in `docs/preregistration_digits.md`, section 7:
B1 holds in bfloat16 if the bfloat16 estimate on the 180 long strings has the same sign as the float16 estimate and
its 95% interval does not contain 0. This check runs only if B1 is supported. If the GPU quota does not permit it,
the paper says that the Blama-8B result has no bfloat16 check.

## 11. Compute plan

| Kernel | Jobs | Estimate |
|---|---|---|
| `bytebench-strings-blama-smoke` | 60 smoke prompts, three models | done: 0.34 h |
| `bytebench-strings-blama` | probe, three models | about 2.5 h |
| `bytebench-strings-blama-bf16` | 300 prompts in bfloat16, three models | about 2 h |

Account `devyashb`. One kernel at a time. No new prompt starts after 11 hours; a second kernel can continue from
the records of an earlier kernel.

## 12. What we will report

- The three tests with estimates, intervals and verdicts; the accuracy by length for the three models.
- The reading of section 7 that applies.
- The tokenizer check and the smoke result.

## 13. Deviations

Written after the freeze.

- **Code build (15 November 2026, before the main kernel started).** The header gives the code build
  `f9017699cac4`. We uploaded the code one more time after the tag, and the main kernel uses build `7b6151ec5300`.
  The code is the same (the files of the tag `prereg-blama`); the build number is the hash of the archive, which
  contains the time of the upload.

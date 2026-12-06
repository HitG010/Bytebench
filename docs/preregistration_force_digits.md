# Preregistration: forced patch boundaries on digit strings

**Status: ABANDONED before the freeze, 6 December 2026.** The smoke test (section 8) showed that the conditions of section 4 are not a valid test. No main item ran. The causal test continues with a patch-vector swap: `docs/preregistration_patch_swap.md`. This file stays as the record of the design and of the smoke results.
git tag `prereg-force-digits`, together with `src/bytebench/digits.py`, the forcing code in `src/bytebench/models.py`
and `src/bytebench/runner.py`, `scripts/run_eval.py`, `scripts/confirmatory_force_digits.py` and
`kaggle/force_digits/`. After the freeze, do not change the predictions, the primary tests or the settings. Record
each deviation in section 12.

The predictions in section 6 were written on 6 December 2026, before any run with forced boundaries on any model.

## 1. Background and question

The string probe (`docs/main_digits.md`, `docs/main_blama.md`; tags `prereg-digits`, `prereg-blama`) found:

- On 180 plain digit strings with 14, 18 and 22 digits, each parent copies all 180. Bolmo-1B copies 102, Bolmo-7B
  56 and Blama-8B 117. Bwen-8B copies 180.
- The parents of these three sets split digit strings into tokens of three digits from the left. Qwen3, the parent
  of Bwen-8B, has one token per digit. A byteified model learns to put its patch boundaries where its parent's tokens
  end: Bolmo makes patches of three digits.
- With a hyphen after every four digits, the deficit goes away.
- The first wrong digit is mostly at the start of a parent token (exploratory): Bolmo-7B at index 12 in 104 of 124
  wrong answers, Blama-8B at index 15 in 55 of 63.
- The Stage-1 models show the split most clearly: Bolmo-1B-Stage1 copies 1, Bolmo-7B-Stage1 0, Blama-8B-Stage1 0
  and Bwen-8B-Stage1 179 of the 180 strings.

Thus the deficit follows the parent's digit segmentation, but only one set has one token per digit, so the paper
calls segmentation "a supported explanation, not a proven cause". This study changes only the patch boundaries of
the same models on the same inputs.

- **Q1 (primary):** if a patch ends after every digit, do the final models copy long digit strings better than with
  their own patches?
- **Q2:** does the same hold for the Stage-1 models?
- **Q3:** does the effect come from the patches of the input (the prompt) or of the output?
- **Q4:** with patches of three digits that start one digit later, do the errors move with the patches?

## 2. Data

The items of the string probe: config `configs/strings_main.yaml`, generator `src/bytebench/data/strings.py`, file
`data/processed/tp_strings.jsonl`, SHA-256 `7462fca1dc35d813e2f3482fd223fdebc7496b36b167f28e1ac89349af19fa19`. No
noise. The kernels build the file and stop if the SHA-256 is different.

- **Main items:** the plain digit strings of the main range `tp-00150`–`tp-01049` (format `digits`): 60 strings for
  each length 6, 10, 14, 18 and 22, so 300 items. "Long" strings have 14, 18 or 22 digits (180 items); "short"
  strings have 6 or 10 (120 items).
- **Smoke items:** the plain digit strings of `tp-00000`–`tp-00149` (50 items). The main run does not use them.

## 3. Models and settings

| Set | Models | Dtype and device |
|---|---|---|
| Bolmo-1B | OLMo-2 1B, Bolmo-1B-Stage1, Bolmo-1B | float32, one T4 |
| Bolmo-7B | Olmo 3 7B, Bolmo-7B-Stage1, Bolmo-7B | float16, split over two T4s |
| Blama-8B | Llama 3 8B, Blama-8B-Stage1, Blama-8B | float16, split over two T4s |

- Revisions as pinned in `configs/models.yaml`. All other settings are those of the probe runs of each set: the copy
  instruction, 4 clean shots of plain digit strings of any length (shot seed 13), greedy decoding, batch size 1, stop
  at a newline, output budget 2 × gold bytes + 8. The byte models compute their mLSTM layers in float32.
- **Change from the probe runs:** no gold scoring (`--no-score-gold`). The outcome is free generation.
- The Bwen-8B set is not in this study: its patches already have one digit.

## 4. Conditions

The forcing changes only the patch boundaries on maximal runs of ASCII digits. All other bytes, and the byte before
each digit run, stay the model's own choice. In the prompt the forcing applies to every digit run: the four shots
and the test text. Prompt bytes are forced in Bolmo's prefill boundary mask; output bytes in the decoder's choice
between the plain and the boundary id of the byte that greedy decoding selects (`bytebench.digits`,
`LoadedModel.generate(output_rule=...)`). The selected byte is the model's own greedy choice; only its boundary flag
is forced.

| Condition | Prompt (input) | Output |
|---|---|---|
| `own` | the model's own boundaries | the model's own boundaries |
| `digit1` | a patch ends after every digit | a patch ends after every digit |
| `digit1_in` | a patch ends after every digit | the model's own boundaries |
| `digit1_out` | the model's own boundaries | a patch ends after every digit |
| `shift` | patches of three digits that start one digit later: a patch ends after digits 1, 4, 7, … of each run (1-based) and at the last digit, nowhere else in the run | the same count rule: a patch ends after output digits 1, 4, 7, … of each run, nowhere else (the rule cannot know which digit is the last one) |

Runs per set (300 main items per run):

| Model | Conditions | Prompts |
|---|---|---|
| Parent | its normal run (no patches) | 300 |
| Stage 1 | `own`, `digit1` | 600 |
| Final | `own`, `digit1`, `digit1_in`, `digit1_out`, `shift` | 1,500 |

Command for each byte model: `scripts/run_eval.py --config configs/strings_main.yaml --offset 150 --where
format=digits --triplets <set> --roles <role> --dtype <dtype> --device <device> --no-score-gold --digit-patches
<conditions> --output-dir results/force_digits`. Each condition writes to `results/force_digits/<condition>/`. The
parent runs without `--digit-patches` and writes to `results/force_digits/own/`.

**Checks.**

1. Before each byte model, on the first 20 prompts: free generation, generation with the model's own prefill
   boundaries forced, and generation with an output rule that forces nothing give the same output. Otherwise the
   run stops (`check_digit_forcing`).
2. Each record of a forced condition holds the patch ends over the test string in the prompt and over the output
   bytes. The analysis checks that they follow the condition (for example, `digit1`: every digit of the test string
   and every output digit ends a patch).
3. The `own` records of the final models are compared with the probe runs on the same items. We report the share of
   equal answers. The tests use the records of this run, because all conditions of one model then run in one
   environment.
4. The run is not valid if a record has another revision, another dtype, or (7B, 8B) fewer than 2 GPUs.

## 5. Metric

Strict exact match (`em_strict`). The strings are ASCII.

## 6. Predictions and tests

All tests: paired bootstrap over items (10,000 resamples, seed 0), 95% percentile interval, two-sided bootstrap p.
A prediction is supported if the estimate has the predicted sign and its Holm-adjusted p < 0.05.

### 6.1 Primary family (Holm over three tests)

| ID | Model | Contrast on the 180 long strings | Prediction |
|---|---|---|---|
| P1 | Bolmo-7B | EM(`digit1`) − EM(`own`) | > 0 |
| P2 | Bolmo-1B | EM(`digit1`) − EM(`own`) | > 0 |
| P3 | Blama-8B | EM(`digit1`) − EM(`own`) | > 0 |

### 6.2 Secondary family (Holm over three tests)

| ID | Model | Contrast on the 180 long strings | Prediction |
|---|---|---|---|
| S1 | Bolmo-7B-Stage1 | EM(`digit1`) − EM(`own`) | > 0 |
| S2 | Bolmo-1B-Stage1 | EM(`digit1`) − EM(`own`) | > 0 |
| S3 | Blama-8B-Stage1 | EM(`digit1`) − EM(`own`) | > 0 |

### 6.3 Position of the first error under `shift` (one test per final model, not corrected)

For each final model with at least 20 wrong answers on the long strings under `shift`: the share of wrong answers
whose first wrong digit (0-based index) is the first digit of a shifted patch (index 1, 4, 7, …: index mod 3 = 1).

| ID | Model | Prediction |
|---|---|---|
| L1 | Bolmo-7B | share > 0.5: the lower end of the 95% bootstrap interval is above 0.5 |
| L2 | Bolmo-1B | the same |
| L3 | Blama-8B | the same |

A model with fewer than 20 wrong answers under `shift` has no test for this prediction; we report its numbers.

### 6.4 Analyses without a prediction

- Q3: EM(`digit1_in`) − EM(`own`) and EM(`digit1_out`) − EM(`own`) for each final model, long strings.
- **Gap closure** for each final model: (EM(`digit1`) − EM(`own`)) / (EM(parent) − EM(`own`)) on the long strings,
  with a bootstrap interval.
- EM of every model and condition by length; EM(`shift`) − EM(`own`).
- Short strings: EM(`digit1`) − EM(`own`) for each byte model. We expect a change near 0; a large loss shows that
  one-digit patches disturb the model in general.
- The position of the first wrong digit in every condition (share at index mod 3 = 0 and = 1), and the kinds of
  wrong answers (shorter, longer, same length).

### 6.5 Why these predictions, and how they can fail

- Bwen-8B-Stage1 has the same kind of byte interface and a frozen parent Transformer, and its patches have one
  digit. It copies 179 of the 180 strings; the Stage-1 models with patches of three digits copy 0 or 1.
- The first wrong digit of the final models is mostly the first digit of a patch.
- Separators, which change the patches, remove the deficit.
- In the repeat analysis, forced boundaries changed the errors of the same models on the same inputs
  (`docs/repeat_mechanism.md`).
- **The predictions can fail.** The global models of these sets saw one-digit units only at the end of a digit run,
  and the final models trained for 39.3B tokens with three-digit patches. One-digit patches can thus be unfamiliar
  and can lower EM. The `shift` patches have three digits, like the patches that the models know, so L1 to L3 test
  the position of the errors without this problem.

## 7. How we will read the results (written before the run)

For each final model:

1. P supported and gap closure ≥ 0.5 (point estimate): the paper may say that in this model the three-digit
   patches cause most of the deficit on long digit strings.
2. P supported and gap closure < 0.5: the paper may say that the patches cause a part of the deficit.
3. P not supported: the paper must not say that the patches cause the deficit in this model. It keeps "a supported
   explanation". If EM(`digit1`) is lower than EM(`own`), the test cannot separate the cause from the unfamiliar
   patches; then L decides only whether the errors follow the patches.
4. L supported: the paper may say that the first errors move with the patch boundaries, so they follow the patches,
   not the position in the string.

The result of Q3 is descriptive; the paper reports it without a causal claim about the input or the output.

## 8. Smoke test (before the freeze)

The Bolmo-1B set runs all conditions of section 4 on the 50 smoke items on the Mac GPU (MPS, float32;
`results/force_digits_smoke`, not in git). Purpose: check the forcing code, the checks of section 4 and the run
time. No main item runs on any model before the freeze, and no 7B or 8B model runs with forced boundaries. We will
see the smoke results and record them here before the freeze; they are not a result.

**Smoke results, 6 December 2026** (MPS, float32, 50 smoke items per run, 6.5 min for the final model; not a
result). The checks of section 4 passed: forcing nothing gave the free outputs on 20 prompts per model, and all
flags followed their conditions. Bolmo's own patches on the test strings were three digits from the left in 40 of
50 strings (final) and 30 of 50 (Stage 1).

| Model | Condition | Correct | Only the first digit, then stop | First digit right, then wrong |
|---|---|---|---|---|
| Final | `own` | 41 | 0 | 9 |
| Final | `digit1` | 0 | 3 | 47 |
| Final | `digit1_in` | 0 | 3 | 47 |
| Final | `digit1_out` | 0 | 49 | 1 |
| Final | `shift` | 0 | 1 | 49 |
| Stage 1 | `own` | 15 | 0 | 35 |
| Stage 1 | `digit1` | 0 | 0 | 50 |

- Every forced condition breaks copying at the first forced boundary, also for strings of 6 digits (final, `own`:
  20 of 20 short strings correct; every forced condition: 0 of 20).
- With a patch end after the first output digit (`digit1_out`), the final model writes this digit and stops in 49
  of 50 strings. In the parent's tokenization, a number whose first token has one digit is a one-digit number. Thus
  the model reads a patch boundary as a token boundary of its parent, and the boundary tells it the length of the
  number.
- Consequence for the design: a forced boundary that differs from the parent's grouping is not a neutral change. It
  gives the model false information, so P1 to P3 would fail and L1 to L3 would pass (first error at index 1) for a
  reason that does not concern the deficit. The conditions of section 4 cannot test the cause of the deficit.

## 9. Compute plan

| Kernel | Jobs | Estimate |
|---|---|---|
| `bytebench-force-1b` | the three 1B models, one T4, float32 | about 0.7 h |
| `bytebench-force-7b` | the three 7B models, two T4s, float16 | about 2 h |
| `bytebench-force-blama` | the three Blama-8B models, two T4s, float16 (needs a Hugging Face token with access to Llama 3) | about 2 h |

Each kernel loads one model at a time and runs all its conditions. No new prompt starts after 11 hours; a kernel
with the output of an earlier kernel as input continues from its records. Before an upload, check the active Kaggle
account.

## 10. Analysis

`scripts/confirmatory_force_digits.py --results results/force_digits` writes all tests, the checks of section 4 and
the tables of section 6.4.

## 11. What we will report

- The six tests of 6.1 and 6.2 and the three of 6.3, also the tests that do not support a prediction.
- EM for every model, condition and length; the gap closure; the position of the first wrong digit.
- The checks of section 4 and the agreement of the `own` records with the probe runs.

## 12. Deviations

None yet.

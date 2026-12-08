# Preregistration: string probe on the TFree-HAT models (generality test)

**Status: FROZEN on 8 December 2026** (approved by the student; annotated git tag `prereg-hat`, together with
`scripts/confirmatory_hat.py`, `scripts/digit_tokens.py`, `src/bytebench/hat.py`, the HAT path of
`scripts/run_eval.py` and `kaggle/hat_strings/`). Do not change the predictions, the primary tests or the settings.
Record any deviation in section 13.

The tokenizer and splitter check (section 2) and the smoke test (section 9) were done before the freeze. **Unlike the
earlier probes, we wrote the predictions after the smoke test of the two byte models, and that smoke test included
long strings** (section 9). At the time of the freeze, the parent (`meta-llama/Llama-3.1-8B`) has run no prompt in
this project, and no model has run a main item of this preregistration.

Based on the string probe of the four Bolmo-recipe sets (`docs/preregistration_digits.md`,
`docs/preregistration_blama.md`; results in `docs/main_digits.md` and `docs/main_blama.md`) and on the patch-vector
swap (`docs/main_patch_swap.md`). We know all results of these studies.

## 1. Question

All four byteified sets of the project come from one recipe (Bolmo): a byte encoder, learned patch boundaries, the
parent's Transformer, and a byte decoder. The models read a patch boundary as a token boundary of the parent
(`docs/preregistration_force_digits.md`). In the three sets whose parents split digit strings into tokens of three
digits, the final model cannot copy long plain digit strings (final − parent −0.350 to −0.689 on 180 strings). In the
set with one token per digit (Bwen-8B), it can. The swap study found that the patch vectors of the digits do not cause
the failure of the final models on long strings, and that their first wrong digit is at a token boundary of the parent.

Because all four sets use one recipe, these probes cannot say if the deficit belongs to byte-level models in general,
or to the recipe. TFree-HAT is a different recipe:

- A fixed rule (the HAT splitter) cuts the text into words. A whole digit string is one word (section 2).
- A byte encoder makes one vector for each word. The backbone reads one vector for each word. A byte decoder writes
  the bytes.
- There are no learned boundaries, and the units do not follow the tokens of a parent.

Two TFree-HAT models are available:

- **TFree-HAT 8B** (`Aleph-Alpha/llama-3_1-8b-tfree-hat-base`): Llama 3.1 8B base, converted to HAT and trained
  further on English and German text. Its backbone comes from a model whose tokenizer splits digit strings into
  tokens of three digits, as in Blama-8B (section 2).
- **TFree-HAT 7B** (`Aleph-Alpha-Research/tfree-hat-pretrained-7b-base`): trained from the start as a HAT model. It
  has no parent.

Questions:

- **Q1:** does TFree-HAT 8B copy long plain digit strings as accurately as its parent?
- **Q2:** is the deficit of TFree-HAT 8B smaller than the deficit of Blama-8B, whose parent has the same digit tokens?
- **Q3:** does TFree-HAT 7B copy long plain digit strings as accurately as the parents of the project?

Not in this preregistration: noise, canonical mode, the T1 and T2 tasks, a patch swap (HAT has no patch vectors of
parent tokens), and a Stage-1 model (none is released).

## 2. Tokenizer and splitter check (before the freeze, no model runs)

Main items only (`tp-00150` and higher), each string inside its carrier sentence.

| Model | Unit | Split of the 300 plain digit strings |
|---|---|---|
| `meta-llama/Llama-3.1-8B` (parent) | tokens | tokens of three digits from the left (2.80 digits per token; 18 digits: 3-3-3-3-3-3), all strings |
| `meta-llama/Meta-Llama-3-8B` (Blama-8B parent) | tokens | the same split as Llama 3.1, all strings |
| TFree-HAT 8B and 7B | HAT words (`hat-splitter` 0.1.10, `max_word_size` 100 in both configs) | **one word per string at all lengths**, all strings; the word also holds the space before the string |

- Command for the tokens: `python scripts/digit_tokens.py --triplets hat8b blama8b`.
- Command for the HAT words: `python scripts/digit_tokens.py --triplets hat8b hat7b --roles final`. It reads
  `max_word_size` from the pinned `config.json` of each model (both: 100, no special tokens). Result: 14.00 digits
  per word; each of the 300 strings is one word (6, 10, 14, 18 and 22 digits: 60 strings each).
- The strings with hyphens are words of five characters (four digits and the hyphen), and a last word of two digits.
  Letter strings are one word each.

Thus the backbone of TFree-HAT 8B reads one unit for a digit string, where its parent reads one token for each three
digits, and where Blama-8B reads patches that the model treats as the parent's tokens.

## 3. Data

The items of the first probe, with no change: config `configs/strings_main.yaml`, file
`data/processed/tp_strings.jsonl`, SHA-256 `7462fca1dc35d813e2f3482fd223fdebc7496b36b167f28e1ac89349af19fa19`.
The main run uses `tp-00150`–`tp-01049` (60 items per cell, 900 prompts per model). The kernel builds the file and
stops if the SHA-256 is different.

## 4. Models and settings

| Set | Role | Model | Revision |
|---|---|---|---|
| `hat8b` | parent | `meta-llama/Llama-3.1-8B` | `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` |
| `hat8b` | final | `Aleph-Alpha/llama-3_1-8b-tfree-hat-base` | `fd7ab04c27be33baea22d7ec5921ec2fa9b673d3` |
| `hat7b` | final | `Aleph-Alpha-Research/tfree-hat-pretrained-7b-base` | `c4797ee9ad934afd5adb27b490d0a3b1d84e4895` |

- **Dtype: bfloat16 for all three models.** This is the released dtype. The HAT code sets some parameters to
  bfloat16, so the HAT models cannot run in float16 without changes to their code. The parent also runs in bfloat16,
  so that the dtype does not differ inside the pair.
- One model at a time, split over two T4s, checkpoint loaded one shard at a time.
- Prompt, shots and output budget as in `docs/preregistration_digits.md`, section 3: the copy instruction, 4 clean
  shots, the test text; copy mode, greedy decoding, batch size 1, output budget 2 × gold bytes + 8, stop at a newline.
  No chat template.
- **Gold scoring off** for all three models (`--no-score-gold`). No test of this preregistration uses it, and the HAT
  wrapper does not have it.
- **HAT generation.** The HAT models use their own `generate` with the KV cache (`src/bytebench/hat.py`, class
  `HATModel`). The budget counts bytes. The model checks the stop after each complete word; the wrapper cuts the
  text at the first newline, so the prediction is the text before the newline, as for the other models.
- **Attention.** The released HAT code needs the `flash_attn` package, which does not run on a T4.
  `src/bytebench/hat.py` replaces its attention calls with PyTorch attention with the same masks (causal, sliding
  window, word segments; tests in `tests/test_hat_attention.py`). The loader stops if the replacement is not in place.
- Commands (the kernel runs them in this order):
  - `scripts/run_eval.py --config configs/strings_main.yaml --offset 150 --triplets hat8b --roles parent --dtype
    bfloat16 --device split --no-score-gold --output-dir results/strings_hat`
  - `scripts/run_eval.py --config configs/strings_main.yaml --offset 150 --triplets hat8b --roles final --dtype
    bfloat16 --device split --no-score-gold --check 10 --output-dir results/strings_hat`
  - the same for `--triplets hat7b --roles final`.
- The run is not valid if a record has a different revision, another dtype, or fewer than 2 GPUs.
- The parent is gated. The kernel reads a Hugging Face token from a private Kaggle dataset (`scripts/kaggle_token.py`);
  the token is not in the code or in the logs. We delete the dataset after the runs.

## 5. Metric

Strict exact match (`em_strict`). The strings are ASCII.

## 6. Predictions and primary tests

On the long plain digit strings (14, 18 and 22 digits; 180 items):

| ID | Contrast | Prediction |
|---|---|---|
| G1 | TFree-HAT 8B − Llama 3.1 8B exact match | 95% CI inside [−0.05, +0.05] |
| G2 | (TFree-HAT 8B − Llama 3.1 8B) − (Blama-8B − Meta-Llama-3-8B), all in bfloat16, the same items | > 0 |
| G3 | TFree-HAT 7B exact match | lower bound of the 95% CI ≥ 0.95 |

- Script: `scripts/confirmatory_hat.py --results results/strings_hat`. The Blama-8B records for G2 are the bfloat16
  records of the Blama precision check (`results/dtype_blama`: the 300 plain digit strings of the main items, the same
  items and prompts).
- Design check of the script: pinned revisions; bfloat16 on 2 GPUs; kind `subword` for the parent and `hat` for the
  HAT models; copy mode, clean shots, no noise; 900 main items per model, one record per item, no smoke item; for the
  Blama-8B records, 300 plain digit strings per model in bfloat16 on 2 GPUs, with a record for each of the 180 long
  strings. The analysis is not valid if the design check reports a problem.
- Paired bootstrap over items (10,000 resamples, seed 0), 95% percentile CI.
- G1 is an equivalence test with the margin 0.05, as H7 in `docs/preregistration_digits.md`.
- G2 is the only test of a direction. It is supported if the estimate is > 0 and its two-sided p < 0.05. There is no
  Holm correction, because the family has one test.
- G3 uses the same margin: the parents of all four earlier sets copy all 180 strings, so G3 asks if TFree-HAT 7B is
  within 0.05 of them. There is no parent of TFree-HAT 7B in the test. With this bootstrap, G3 is supported if
  TFree-HAT 7B copies 176 or more of the 180 strings (175: lower bound 0.944).
- We report every test, also the tests that do not support a prediction.

**Why these predictions.**

- In the smoke test, both HAT models copied all 30 long plain digit strings of the smoke items (section 9).
- The HAT splitter puts a digit string into one word, so the backbone does not read the parent's digit tokens or
  units that it treats as such.
- Meta-Llama-3-8B copies all 180 strings in float16 and in bfloat16. Llama 3.1 8B has the same digit tokens.
- In bfloat16, Blama-8B − parent is −0.383 [−0.456, −0.317] on these items (`docs/main_blama.md`, section 5). If G1
  is supported, G2 is very probably supported too. G2 is in the table so that the difference between the two recipes
  has an estimate and an interval on the same items.

**The predictions can fail.**

- 30 smoke strings per model cannot show a low error rate: with an error rate of 5%, 30 strings have no error in
  21% of samples. The main run has 180 new strings.
- The parent has not run. If Llama 3.1 8B fails on some strings, G1 can fail in the other direction.
- TFree-HAT 8B was trained further on other data. Its copy ability can differ from its parent's for reasons that have
  no relation to the units.

## 7. What each result will mean

We write this before the run, so that the result cannot change the reading.

- **G1, G2 and G3 supported:** two byte-level models of another recipe copy long plain digit strings as well as the
  parents. One of them has a backbone that comes from a model with digit tokens of three digits, as Blama-8B. The
  deficit is thus not a property of byte-level models in general, and the backbone's training on tokens of three
  digits does not cause it alone. The paper can then say that the deficit belongs to the Bolmo recipe. It must not say
  which part of the recipe causes it: TFree-HAT 8B and Blama-8B differ in their units, their decoder, their further
  training data and its length. This is not a controlled test of the units.
- **G1 and G2 supported, G3 not supported:** the conversion of a Llama 3.1 model to HAT keeps the copy ability, but a
  HAT model trained from the start does not reach the level of the parents. The paper reports both results and says
  that the 7B result has no parent to compare.
- **G1 not supported, and the estimate < −0.05:** TFree-HAT 8B also has a deficit, with units that do not follow the
  parent's tokens. The segmentation explanation of the Bolmo sets is then weaker. The paper must say that a deficit
  occurs after the conversion of a subword model to bytes in two recipes, and must not give the parent's digit tokens
  as its only explanation.
- **Any other result** (an interval that crosses the margin, or G2 not supported): the paper reports the estimates and
  says that the evidence is mixed.

## 8. Secondary analyses (not confirmatory)

- Exact match per model, format and length; TFree-HAT 8B − parent per cell with 95% CI.
- TFree-HAT 8B and Blama-8B (bfloat16) per length on the plain digit strings.
- Strings with hyphens and letter strings: no prediction.
- The kinds of wrong answers on the long plain digit strings, and the index of the first wrong digit.
- The cache check of each HAT model: cached and uncached output on the first 10 main prompts.
- Time per prompt for each model.

## 9. Smoke test (before the freeze)

Kernel `bytebench-hat-smoke`, version 1, code build `build-893f6e3c513c` (commit `afa07c5`), 8 December 2026, account
`devyashb`. The two HAT models ran **all** 150 smoke items (`tp-00000`–`tp-00149`, all five lengths, 10 items per
cell) in bfloat16 on two T4s, with `--no-score-gold --check 10`. The parent did not run. Records:
`results/hat_smoke` (not in git).

- Both models loaded with the pinned revisions and gave 150 records each. The data file had the SHA-256 of section 3.
- Model-card example ("When was Rome founded?", chat template, no stop): both models answer "Rome was founded in
  753 BC." and then write more chat turns, as base models do.
- Cache check: cached and uncached output are the same on the card prompt and on the first 10 smoke prompts, for both
  models. Largest logit difference: 0.25 on the smoke prompts; 0.69 (8B) and 1.19 (7B) on the card prompt, which has
  300 output bytes.
- Speed: about 1.5 s per prompt. Each job took 0.3 h with the download and the load.
- `scripts/confirmatory_hat.py --results results/hat_smoke --smoke` found no design problem (note: the parent has no
  smoke records). On synthetic main records together with the real Blama-8B bfloat16 records, the script gives
  G2 = +0.383 when TFree-HAT 8B and its parent copy all strings, which is the Blama-8B bfloat16 deficit of
  `docs/main_blama.md`, section 5.

**We saw these exact-match values before we wrote the predictions** (10 items per cell):

| Format | Length | TFree-HAT 8B | TFree-HAT 7B |
|---|---|---|---|
| digits | 6, 10, 14, 18, 22 | 10 at each length | 10 at each length |
| with hyphens | 6, 10, 14, 18, 22 | 10 at each length | 10 at each length |
| letters | 6, 10, 14, 18, 22 | 10 at each length | 10 at each length |

On the same smoke items, Bolmo-1B copies 0.91 of all items and Bolmo-1B-Stage1 0.49 (`results/strings_smoke`).

## 10. Precision

All three models run in bfloat16, the released dtype. There is no float16 check: the HAT code does not run in float16
without changes. There is no float32 reference: an 8B model in float32 does not fit on two T4s. G2 compares bfloat16
records with bfloat16 records.

## 11. Compute plan

| Kernel | Jobs | Estimate |
|---|---|---|
| `bytebench-hat-smoke` | 150 smoke prompts, two HAT models | done: 0.6 h |
| `bytebench-strings-hat` | probe, three models | about 2 to 2.5 h |

- Estimates: Llama 3.1 8B in bfloat16 about 0.8 h (the Blama bfloat16 check: 1.15 h for 900 prompts over three
  models); each HAT model about 0.6 h (1.5 s per prompt and the load).
- Account `devyashb` (code dataset `devyashb/bytebench-code`). One kernel. No new prompt starts after 11 hours; a
  second kernel can continue from the records of an earlier kernel.

## 12. What we will report

- The three tests with estimates, intervals and verdicts; the accuracy by length for the three models, next to the
  four earlier sets.
- The reading of section 7 that applies.
- The tokenizer and splitter check, and the smoke result, with the note that the predictions came after the smoke
  test.

## 13. Deviations

Written after the freeze.

- **Code build (8 December 2026, before the main kernel started).** The main kernel
  (`devyashb/bytebench-strings-hat`, version 1) uses code build `bf2bae989264`, uploaded after the tag from the files
  of the tag `prereg-hat`. This is a record, not a change of the design.

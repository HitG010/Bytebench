# String probe on the TFree-HAT models: results

Design and predictions: `docs/preregistration_hat.md` (frozen, git tag `prereg-hat`, commit `9144ef6`).
Kaggle account `devyashb`, code build `build-bf2bae989264` (the code of the tag; preregistration, section 13).
Command: `python scripts/confirmatory_hat.py`. Full tables: `results/strings_hat/confirmatory_hat.md` (not in git;
the records are not in git). The items are those of the first probe (`docs/main_digits.md`).

**Status on 9 December 2026: complete.** All three predictions are supported. TFree-HAT 8B and TFree-HAT 7B copy
long plain digit strings as well as the parents of the earlier sets.

## 1. Checks

| Check | Main kernel (`bytebench-strings-hat`, version 1) |
|---|---|
| Run | Exit code 0 for the three models on two T4s, 1.63 h (0.51 h, 0.55 h and 0.56 h per job) |
| Data | `tp_strings.jsonl` SHA-256 as preregistered (`7462fca1…af19fa19`) |
| Environment | torch 2.11.0+cu130 before and after the pip install; transformers 4.57.3, hat-splitter 0.1.10, einops 0.8.2 |
| Design check | Passed: pinned revisions, bfloat16 on 2 GPUs, kind `subword` for the parent and `hat` for the HAT models, copy mode, clean shots, no noise, 900 main items per model, no smoke items; Blama-8B bfloat16 records: 300 plain digit strings per model, all 180 long strings |
| Token | The Hugging Face token came from a private Kaggle dataset; it is not in the logs. Access to `meta-llama/Llama-3.1-8B` was confirmed before the runs. We deleted the dataset after the runs |

**Tokenizer and splitter check (before the freeze, no model run; preregistration, section 2).** The Llama 3.1 and
Llama 3 tokenizers split each of the 300 plain digit strings of the main items in tokens of three digits from the
left (2.80 digits per token). The HAT splitter of both HAT models makes each string one word at all lengths (14.00
digits per word; `max_word_size` 100).

**Smoke test (before the freeze; preregistration, section 9).** Both HAT models copied all 150 smoke strings. **We
wrote the predictions after we saw this result.** The main run used 900 other items.

## 2. Primary tests

Long plain digit strings: 14, 18 and 22 digits, 180 items. Strict EM, all models in bfloat16, paired bootstrap
(10,000 resamples, seed 0), 95% percentile CI. No Holm correction (one test of a direction).

| Test | Contrast | Predicted | Estimate [95% CI] | n | p | Verdict |
|---|---|---|---|---|---|---|
| G1 | TFree-HAT 8B − Llama 3.1 8B | 95% CI inside [−0.05, +0.05] | −0.006 [−0.017, 0.000] | 180 | – | supported |
| G2 | (TFree-HAT 8B − Llama 3.1 8B) − (Blama-8B − Meta-Llama-3-8B) | > 0 | +0.378 [+0.306, +0.450] | 180 | <0.0001 | supported |
| G3 | TFree-HAT 7B exact match | lower bound of the 95% CI ≥ 0.95 | 1.000 [1.000, 1.000] | 180 | – | supported |

- Llama 3.1 8B copies all 180 strings. TFree-HAT 8B copies 179, and TFree-HAT 7B copies all 180.
- G2 is the Blama-8B deficit in bfloat16 (−0.383, `docs/main_blama.md`, section 5) less the one error of
  TFree-HAT 8B.
- The three models are at the ceiling. Thus the probe cannot show a small difference between TFree-HAT 8B and its
  parent below the margin of 0.05.

The seven sets on the long plain digit strings (strings copied of 60 per length). The parents of all sets copy all
strings.

| Set | Recipe | Parent tokenizer, digits per token | dtype | 14 digits | 18 digits | 22 digits | Final − parent [95% CI] |
|---|---|---|---|---|---|---|---|
| Bolmo-1B | Bolmo | OLMo-2, 3 | float32 | 57 | 45 | 0 | −0.433 [−0.506, −0.361] |
| Bolmo-7B | Bolmo | Olmo 3, 3 | float16 | 55 | 1 | 0 | −0.689 [−0.756, −0.622] |
| Blama-8B | Bolmo | Llama 3, 3 | float16 | 60 | 57 | 0 | −0.350 [−0.422, −0.283] |
| Blama-8B | Bolmo | Llama 3, 3 | bfloat16 | 60 | 51 | 0 | −0.383 [−0.456, −0.317] |
| Bwen-8B | Bolmo | Qwen3, 1 | float16 | 60 | 60 | 60 | 0.000 [0.000, 0.000] |
| TFree-HAT 8B | HAT, from Llama 3.1 8B | Llama 3.1, 3 | bfloat16 | 60 | 59 | 60 | −0.006 [−0.017, 0.000] |
| TFree-HAT 7B | HAT, trained from the start | – (no parent) | bfloat16 | 60 | 60 | 60 | – |

## 3. Exact match per cell (secondary)

60 items per cell.

| Format | Length | Llama 3.1 8B (parent) | TFree-HAT 8B | TFree-HAT 7B | TFree-HAT 8B − parent [95% CI] |
|---|---|---|---|---|---|
| digits | 6, 10, 14, 22 (each) | 1.000 | 1.000 | 1.000 | 0.000 |
| digits | 18 | 1.000 | 0.983 | 1.000 | −0.017 [−0.050, 0.000] |
| with hyphens | 6 to 22 (each) | 1.000 | 1.000 | 1.000 | 0.000 |
| letters | 6, 10, 14, 22 (each) | 1.000 | 1.000 | 1.000 | 0.000 |
| letters | 18 | 0.983 | 1.000 | 1.000 | +0.017 [0.000, +0.050] |

The three models give 2,698 correct answers of 2,700. There are two wrong answers:

- TFree-HAT 8B, 18 digits: `768289967774899680` → `768289967777489680`. The answer has the correct length. It
  writes four 7s in place of three and drops one of the two 9s. The first wrong digit is at index 11, which is not the
  start of a parent token. The parent copies this string.
- Llama 3.1 8B, letters, 18 characters: `OGCAONKSLBMFGHPXQJ` → `OGCAONKSLBMFGHPXJ` (it drops the `Q`). Both HAT models
  copy this string.

On the long plain digit strings, Blama-8B (bfloat16) has 69 wrong answers: 64 are shorter than the gold, 1 is
longer and 4 have the same length. The most frequent index of the first wrong digit is 15 (44 answers), as in float16.

## 4. Cache check and time (secondary)

| Model | Cached and uncached output agree (first 10 main prompts) | Model-card example | Largest logit difference | Median s per prompt |
|---|---|---|---|---|
| Llama 3.1 8B | – | – | – | 1.76 |
| TFree-HAT 8B | 10 of 10 | same | 0.250 | 1.46 |
| TFree-HAT 7B | 10 of 10 | same | 0.406 | 1.54 |

## 5. What the result means (preregistration, section 7)

G1, G2 and G3 are supported. The reading that we wrote before the run applies:

- Two byte-level models of another recipe copy long plain digit strings as well as the parents. One of them,
  TFree-HAT 8B, has a backbone that comes from a model with digit tokens of three digits, as Blama-8B.
- Thus the deficit is not a property of byte-level models in general, and the training of the backbone on tokens of
  three digits does not cause it alone.
- The paper can say that the deficit belongs to the Bolmo recipe. It must not say which part of the recipe causes
  it. TFree-HAT 8B and Blama-8B differ in their units, their decoder, their further training data and its length.
  This is not a controlled test of the units.

## 6. Deviations

There is one record in section 13 of the preregistration: the code build `bf2bae989264` was uploaded after the tag,
from the files of the tag. There is no change of the design, the data, the models or the analysis.

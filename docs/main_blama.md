# String probe on the Blama-8B set: results

Design and predictions: `docs/preregistration_blama.md` (frozen, git tag `prereg-blama`, commit `8ab0360`).
Kaggle account `devyashb`, code build `build-7b6151ec5300` (the code of the tag; preregistration, section 13).
Command: `python scripts/confirmatory_blama.py`. Full tables: `results/strings_blama/confirmatory_blama.md` (not
in git; the records are not in git). The items are those of the first probe (`docs/main_digits.md`).

**Status on 15 November 2026: complete.** All three predictions are supported, and the deficit of Blama-8B holds in
bfloat16.

## 1. Checks

| Check | Main kernel (`bytebench-strings-blama`) |
|---|---|
| Run | Exit code 0 for the three models on two T4s, 1.49 h |
| Data | `tp_strings.jsonl` SHA-256 as preregistered |
| Environment | torch 2.11.0+cu130 before and after the pip install |
| Design check | Passed: pinned revisions, float16 on 2 GPUs, copy mode, clean shots, no noise, 900 main items per model, no smoke items |
| Token | The Hugging Face token came from a private Kaggle dataset; it is not in the logs. We deleted the dataset after the runs |

**Tokenizer check (before the freeze, no model run).** `python scripts/digit_tokens.py`: the Llama 3 tokenizer
splits each of the 300 plain digit strings of the main items in tokens of three digits from the left, as the two
OLMo tokenizers do (2.80 digits per token; 18 digits: 3-3-3-3-3-3). Qwen3 has one token per digit.

## 2. Primary tests

Long plain digit strings: 14, 18 and 22 digits, 180 items. Strict EM, paired bootstrap (10,000 resamples), Holm over
the three tests.

| Test | Contrast | Predicted | Estimate [95% CI] | n | Holm p | Verdict |
|---|---|---|---|---|---|---|
| B1 | Blama-8B − parent | < 0 | −0.350 [−0.422, −0.283] | 180 | <0.0001 | supported |
| B2 | (final − parent, with hyphens) − (final − parent, plain), pairs with the same digits | > 0 | +0.350 [+0.283, +0.422] | 180 | <0.0001 | supported |
| B3 | (final − parent, Blama-8B set) − (final − parent, Bwen-8B set) | < 0 | −0.350 [−0.422, −0.283] | 180 | <0.0001 | supported |

The parent copies all 180 strings, and Blama-8B copies 117. With hyphens Blama-8B copies all 180, and Bwen-8B and
its parent copy all 180 plain strings (first probe). Thus B2 and B3 have the size of B1.

The four sets on the 180 long plain digit strings (the parents copy all 180):

| Set | Parent tokenizer, digits per token | Final model, strings copied | Final − parent [95% CI] | Stage 1, strings copied |
|---|---|---|---|---|
| Bolmo-1B | OLMo-2, 3 | 102 | −0.433 [−0.506, −0.361] | 1 |
| Bolmo-7B | Olmo 3, 3 | 56 | −0.689 [−0.756, −0.622] | 0 |
| Blama-8B | Llama 3, 3 | 117 | −0.350 [−0.422, −0.283] | 0 |
| Bwen-8B | Qwen3, 1 | 180 | 0.000 [0.000, 0.000] | 179 |

## 3. Exact match per cell (secondary)

60 items per cell.

| Format | Length | Meta-Llama-3-8B (parent) | Blama-8B-Stage1 | Blama-8B | Final − parent [95% CI] |
|---|---|---|---|---|---|
| digits | 6 | 1.000 | 1.000 | 1.000 | 0.000 |
| digits | 10 | 1.000 | 0.000 | 0.983 | −0.017 [−0.050, 0.000] |
| digits | 14 | 1.000 | 0.000 | 1.000 | 0.000 |
| digits | 18 | 1.000 | 0.000 | 0.950 | −0.050 [−0.117, 0.000] |
| digits | 22 | 1.000 | 0.000 | 0.000 | −1.000 |
| with hyphens | 6 to 22 (each) | 1.000 | 1.000 | 1.000 | 0.000 |
| letters | 6 | 1.000 | 0.300 | 0.917 | −0.083 [−0.167, −0.017] |
| letters | 10 | 1.000 | 0.183 | 0.883 | −0.117 [−0.200, −0.050] |
| letters | 14 | 1.000 | 0.050 | 0.867 | −0.133 [−0.217, −0.050] |
| letters | 18 | 0.983 | 0.000 | 0.850 | −0.133 [−0.233, −0.033] |
| letters | 22 | 1.000 | 0.033 | 0.767 | −0.233 [−0.350, −0.133] |

- The deficit of Blama-8B is at the longest strings: it copies 60 of 60 strings with 14 digits, 57 of 60 with 18
  digits, and 0 of 60 with 22 digits. Bolmo-1B and Bolmo-7B also copy none of the strings with 22 digits; they fail
  earlier (Bolmo-7B at 18 digits).
- Blama-8B-Stage1 copies no plain digit string with 10 or more digits (0 of 240), as Bolmo-7B-Stage1. With hyphens
  it copies all 300.
- Short plain digit strings (6 and 10 digits): −0.008 [−0.025, 0.000].
- Letter strings (no prediction): the gap on long strings is −0.167 [−0.228, −0.111], on short strings −0.100
  [−0.158, −0.050]. This is the pattern of the three other sets.

Wrong answers of Blama-8B on the long plain digit strings (63): 61 are shorter than the gold, 2 have the same
length. Stage 1 (180 wrong): all are shorter.

### Position of the first wrong digit (secondary)

| Model | Wrong answers (14, 18, 22 digits) | Most frequent position of the first wrong digit (0-based) |
|---|---|---|
| Blama-8B-Stage1 | 180 | 9 (153 answers) |
| Blama-8B | 63 | 15 (55 answers) |

- Blama-8B-Stage1 gives the first 9 digits and then the last 3 digits for 172 of the 180 long strings (118 of
  the 120 strings of 18 and 22 digits; all 120 have an answer of 12 digits; for example `888374822449811282` →
  `888374822282`). Bolmo-7B-Stage1 gives the same answer for this string. On strings of 10 digits it writes the
  last digits two times (`5942669642` → `594266964642`).
- Blama-8B copies the first 15 digits of a string with 22 digits, the first five parent tokens, and then drops
  digits (`8072456828341978989062` → `8072456828341970062`).
- The first wrong digit is at a multiple of 3, the start of a parent token, in 154 of the 180 wrong answers of
  Stage 1 (index 9 or 6) and in 57 of the 63 wrong answers of Blama-8B (index 15 or 12). The first probe found
  index 12 (Bolmo-7B) and 15 (Bolmo-1B).

## 4. What the result means (preregistration, section 7)

B1 and B3 are supported. The reading that we wrote before the run applies:

- A deficit on long plain digit strings occurs in two parent families whose tokenizers group digits (OLMo and
  Llama 3), and not in the family with one token per digit (Qwen3).
- At 8B it occurs with one tokenizer and not with the other. Thus the size and the OLMo family do not explain
  the deficit.
- The limit stays: only one set has one token per digit. The tokenizer and the other properties of that set (parent
  family, Stage-2 data) are confounded. The probe supports the segmentation explanation; it does not prove it.
- The size of the deficit is not the same in the three sets with digit groups (−0.350 to −0.689), and the length
  at which a model starts to fail is different (18 digits for Bolmo-7B, 22 for Blama-8B). The tokenizer does not
  explain this difference.

## 5. Bfloat16 check (preregistration, section 10)

Kernel `bytebench-strings-blama-bf16`: exit code 0 for the three models on two T4s, 1.15 h; data hash as
preregistered; torch 2.11.0+cu130; pinned revisions, bfloat16 on 2 GPUs; code build `7b6151ec5300`. No deviation.
The three models ran the 300 plain digit strings of the main items again. Command:
`python scripts/dtype_check_blama.py`; tables: `results/dtype_blama/dtype_check_blama.md`.

| Model | Prompts | Same answer | EM float16 | EM bfloat16 | Correct in one dtype only |
|---|---|---|---|---|---|
| Meta-Llama-3-8B | 300 | 300 | 1.000 | 1.000 | 0 |
| Blama-8B-Stage1 | 300 | 297 | 0.200 | 0.200 | 0 |
| Blama-8B | 300 | 259 | 0.787 | 0.767 | 8 |

| Strings | Final − parent, float16 [95% CI] | Final − parent, bfloat16 [95% CI] |
|---|---|---|
| 14 to 22 digits (B1, n=180) | −0.350 [−0.422, −0.283] | −0.383 [−0.456, −0.317] |
| 6 and 10 digits (n=120) | −0.008 [−0.025, 0.000] | −0.008 [−0.025, 0.000] |

- **B1 holds in bfloat16:** the estimate has the same sign, and its interval does not contain 0.
- The parent gives the same answer on all 300 prompts. Blama-8B gives another answer on 41 prompts; most of these
  answers are wrong in both dtypes with different digits. The correctness changes on 8 prompts: 6 strings with 18
  digits are correct only in float16, and 2 strings with 10 digits change (one in each direction).
- In bfloat16 Blama-8B copies 60, 51 and 0 of the 60 strings with 14, 18 and 22 digits (float16: 60, 57 and 0).
- The limit of the first check stays: there is no float32 reference.

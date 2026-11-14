# String probe and bfloat16 check of the 7B set: results (Phase B2)

Design and predictions: `docs/preregistration_digits.md` (frozen, git tag `prereg-digits`, commit `fd906dd`).
Kaggle account `devyashb`, code build `build-86d4c1e4713d` (the code of the tag). Commands:
`python scripts/confirmatory_digits.py --results results/strings_main` and `python scripts/dtype_check_7b.py`.
Full tables: `results/strings_main/confirmatory_digits.md` (not in git; the records are not in git).

**Status on 14 November 2026: complete.** All seven predictions of the string probe are supported, and the three
7B results hold in bfloat16.

## 1. Checks

| Check | 1B kernel (`bytebench-strings-1b`) | 7B kernel (`bytebench-strings-7b`) | 8B kernel (`bytebench-strings-8b-resume`) |
|---|---|---|---|
| Run | Exit code 0 for the three models on a T4, 0.85 h | Exit code 0 for the three models on two T4s, 1.48 h | Exit code 0 for the three models on two T4s, 2.25 h |
| Data | `tp_strings.jsonl` SHA-256 as preregistered | The same | The same |
| Environment | torch 2.11.0+cu130 before and after the pip install | The same | The same |
| Design check | Passed: pinned revisions, float32 on 1 GPU, copy mode, clean shots, no noise, 900 main items per model, no smoke items | Passed: float16 on 2 GPUs, the other points the same | Passed: float16 on 2 GPUs, the other points the same |

**Restart of the 8B kernel.** The first kernel (`bytebench-strings-8b`) ran the parent (exit code 0, 900 records).
Then the download of Bwen-8B from Hugging Face failed ("Connection broken: IncompleteRead"), and the kernel stopped
before a byte model gave a record. Kaggle did not accept the failed kernel as an input, so the second kernel ran the
same three commands from the start. The parent gave the same answer on 900 of 900 prompts in the two kernels. The
analysis uses the records of the second kernel. The design did not change (preregistration, section 11).

## 2. Primary tests

Long plain digit strings: 14, 18 and 22 digits, 180 items. Strict EM, paired bootstrap (10,000 resamples), Holm over
the six tests H1 to H6.

| Test | Set | Contrast | Predicted | Estimate [95% CI] | n | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| H1 | 7B | Bolmo-7B − parent | < 0 | −0.689 [−0.756, −0.622] | 180 | <0.0001 | supported |
| H2 | 1B | Bolmo-1B − parent | < 0 | −0.433 [−0.506, −0.361] | 180 | <0.0001 | supported |
| H3 | 7B | (final − parent, with hyphens) − (final − parent, plain), pairs with the same digits | > 0 | +0.689 [+0.622, +0.756] | 180 | <0.0001 | supported |
| H4 | 1B | the same | > 0 | +0.411 [+0.333, +0.494] | 180 | <0.0001 | supported |
| H5 | 7B | (final − parent, Bolmo-7B set) − (final − parent, Bwen-8B set) | < 0 | −0.689 [−0.756, −0.622] | 180 | <0.0001 | supported |
| H6 | 1B | (final − parent, Bolmo-1B set) − (final − parent, Bwen-8B set) | < 0 | −0.433 [−0.506, −0.361] | 180 | <0.0001 | supported |
| H7 | 8B | Bwen-8B − parent inside [−0.05, +0.05] | equivalence | 0.000 [0.000, 0.000] | 180 | – | supported |

Bwen-8B and its parent copy all 180 long plain digit strings. Thus the H7 interval has no width, and H5 and H6 have
the estimates of H1 and H2.

## 3. Exact match per cell at 1B (secondary)

60 items per cell.

| Format | Length | OLMo-2 1B (parent) | Bolmo-1B-Stage1 | Bolmo-1B | Final − parent [95% CI] |
|---|---|---|---|---|---|
| digits | 6 | 1.000 | 1.000 | 1.000 | 0.000 |
| digits | 10 | 1.000 | 0.733 | 1.000 | 0.000 |
| digits | 14 | 1.000 | 0.017 | 0.950 | −0.050 [−0.117, 0.000] |
| digits | 18 | 1.000 | 0.000 | 0.750 | −0.250 [−0.367, −0.150] |
| digits | 22 | 1.000 | 0.000 | 0.000 | −1.000 |
| with hyphens | 6 | 0.983 | 0.933 | 0.983 | 0.000 |
| with hyphens | 10 | 0.967 | 0.850 | 0.967 | 0.000 [−0.050, +0.050] |
| with hyphens | 14 | 0.983 | 0.983 | 0.983 | 0.000 |
| with hyphens | 18 | 0.983 | 0.900 | 0.917 | −0.067 [−0.150, 0.000] |
| with hyphens | 22 | 0.967 | 0.900 | 0.967 | 0.000 |
| letters | 6 | 0.933 | 0.367 | 0.933 | 0.000 [−0.067, +0.067] |
| letters | 10 | 0.983 | 0.250 | 0.867 | −0.117 [−0.217, −0.033] |
| letters | 14 | 0.967 | 0.050 | 0.867 | −0.100 [−0.200, −0.017] |
| letters | 18 | 0.983 | 0.050 | 0.767 | −0.217 [−0.333, −0.100] |
| letters | 22 | 1.000 | 0.050 | 0.750 | −0.250 [−0.367, −0.150] |

- The parent copies all 180 long plain digit strings. Bolmo-1B copies 102, and none of the 60 strings with 22 digits.
- Bolmo-1B-Stage1 copies 1 of the 180 long plain digit strings, but 0.90 to 0.98 of the strings with hyphens.
- With hyphens the final − parent gap on long strings is −0.022 [−0.050, 0.000] (plain: −0.433).
- Letter strings (no prediction): the gap on long strings is −0.189 [−0.250, −0.128]; Stage 1 is at 0.05.
- Short plain digit strings (6 and 10 digits): no gap (0.000).

Wrong answers of Bolmo-1B on the long plain digit strings (78): 50 are shorter than the gold, 22 are longer, 6 have
the same length. Stage 1 (179 wrong): 120 shorter, 59 longer.

## 4. Exact match per cell at 7B (secondary)

60 items per cell.

| Format | Length | Olmo 3 7B (parent) | Bolmo-7B-Stage1 | Bolmo-7B | Final − parent [95% CI] |
|---|---|---|---|---|---|
| digits | 6 | 1.000 | 1.000 | 1.000 | 0.000 |
| digits | 10 | 1.000 | 0.000 | 1.000 | 0.000 |
| digits | 14 | 1.000 | 0.000 | 0.917 | −0.083 [−0.167, −0.017] |
| digits | 18 | 1.000 | 0.000 | 0.017 | −0.983 [−1.000, −0.950] |
| digits | 22 | 1.000 | 0.000 | 0.000 | −1.000 |
| with hyphens | 6 | 1.000 | 1.000 | 1.000 | 0.000 |
| with hyphens | 10 | 1.000 | 1.000 | 1.000 | 0.000 |
| with hyphens | 14 | 1.000 | 0.983 | 1.000 | 0.000 |
| with hyphens | 18 | 1.000 | 1.000 | 1.000 | 0.000 |
| with hyphens | 22 | 1.000 | 0.983 | 1.000 | 0.000 |
| letters | 6 | 1.000 | 0.400 | 0.917 | −0.083 [−0.167, −0.017] |
| letters | 10 | 1.000 | 0.217 | 0.900 | −0.100 [−0.183, −0.033] |
| letters | 14 | 1.000 | 0.033 | 0.817 | −0.183 [−0.283, −0.100] |
| letters | 18 | 1.000 | 0.033 | 0.733 | −0.267 [−0.383, −0.167] |
| letters | 22 | 1.000 | 0.000 | 0.650 | −0.350 [−0.467, −0.233] |

- The parent copies all 900 strings. Bolmo-7B copies 56 of the 180 long plain digit strings: 55 of 60 with 14 digits,
  1 of 60 with 18 digits, 0 of 60 with 22 digits. This replicates the T1 result (1 of 49 order IDs with 18 digits).
- With hyphens Bolmo-7B copies all 300 strings, and Stage 1 copies 298.
- Bolmo-7B-Stage1 copies no plain digit string with 10 or more digits (0 of 240).
- Letter strings (no prediction): the gap on long strings is −0.267 [−0.333, −0.206], on short strings −0.092
  [−0.142, −0.042].

Wrong answers of Bolmo-7B on the long plain digit strings (124): 112 are shorter than the gold, 1 is longer, 11 have
the same length. Stage 1 (180 wrong): 177 shorter, 3 longer.

### Position of the first wrong digit (exploratory, not preregistered)

We looked at this after the results. The byte models copy the start of a long plain digit string correctly and
then drop or change digits. The first wrong digit is mostly at a multiple of 3, the size of the parent's digit tokens.

| Model | Wrong answers (14, 18, 22 digits) | Most frequent position of the first wrong digit (0-based) |
|---|---|---|
| Bolmo-1B-Stage1 | 179 | 12 (163 answers) |
| Bolmo-1B | 78 | 15 (60 answers) |
| Bolmo-7B-Stage1 | 180 | 9 (137 answers) |
| Bolmo-7B | 124 | 12 (104 answers) |

Both OLMo tokenizers split every plain digit string of the probe into tokens of three digits from the left (for
example 18 digits: six tokens; checked on the 300 main strings). Qwen3 gives one token per digit. Thus the first
wrong digit of a Bolmo model is mostly the first digit of the fourth, fifth or sixth parent token.
Bolmo-7B-Stage1 mostly gives the first 9 and the last 3 digits (for example `888374822449811282` → `888374822282`).

## 5. Exact match per cell at 8B (secondary)

60 items per cell.

| Format | Length | Qwen3-8B-Base (parent) | Bwen-8B-Stage1 | Bwen-8B | Final − parent [95% CI] |
|---|---|---|---|---|---|
| digits | 6 | 1.000 | 1.000 | 1.000 | 0.000 |
| digits | 10 | 1.000 | 1.000 | 1.000 | 0.000 |
| digits | 14 | 1.000 | 1.000 | 1.000 | 0.000 |
| digits | 18 | 1.000 | 1.000 | 1.000 | 0.000 |
| digits | 22 | 1.000 | 0.983 | 1.000 | 0.000 |
| with hyphens | 6 to 22 (each) | 1.000 | 1.000 | 1.000 | 0.000 |
| letters | 6 | 1.000 | 0.367 | 0.950 | −0.050 [−0.117, 0.000] |
| letters | 10 | 1.000 | 0.167 | 0.967 | −0.033 [−0.083, 0.000] |
| letters | 14 | 1.000 | 0.000 | 0.883 | −0.117 [−0.200, −0.050] |
| letters | 18 | 1.000 | 0.033 | 0.917 | −0.083 [−0.167, −0.017] |
| letters | 22 | 1.000 | 0.000 | 0.883 | −0.117 [−0.200, −0.050] |

- All three 8B models copy the plain digit strings: the parent and Bwen-8B 300 of 300, Bwen-8B-Stage1 299.
- The Stage-1 models show the contrast between the tokenizers most clearly. On the 180 long plain digit strings,
  Bolmo-7B-Stage1 copies 0, Bolmo-1B-Stage1 copies 1, and Bwen-8B-Stage1 copies 179.
- Letter strings (no prediction): Bwen-8B is below its parent on long strings (−0.106 [−0.156, −0.061]) and on short
  strings (−0.042 [−0.083, −0.008]). Bwen-8B-Stage1 copies 2 of the 180 long letter strings. All three parents merge
  letters into longer tokens, and all three byte models lose accuracy on letter strings.

## 6. What the probe shows and what it does not show

- It confirms, with a preregistered test on new items, that the two Bolmo models cannot copy long plain digit strings
  that their parents copy, and that Bwen-8B can.
- It shows that separators remove the deficit.
- It does not prove that the digit tokens of the parent are the cause. The Bolmo sets and the Bwen set differ in
  tokenizer, parent family and training data. The position of the first wrong digit and the letter strings agree
  with the segmentation explanation, but they were not preregistered tests.
- The probe has one slot name, six carrier sentences, no noise, and one set of shots per item.

## 7. Bfloat16 check of the Bolmo-7B set

Kernel `bytebench-strings-7b-bf16`: exit code 0 for the nine jobs on two T4s, 5.23 h; all data hashes as
preregistered; torch 2.11.0+cu130; pinned revisions, bfloat16 on 2 GPUs. No deviation. The mLSTM layers of the byte
models compute in float32 in both dtypes. Tables: `results/dtype_7b/dtype_check_7b.md`.

### Answers in float16 and bfloat16 (the same prompts)

| Cell | Model | Prompts | Same answer | EM float16 | EM bfloat16 | Correct in one dtype only |
|---|---|---|---|---|---|---|
| T1, clean and repeat | Olmo 3 7B | 406 | 406 | 0.978 | 0.978 | 0 |
| T1, clean and repeat | Bolmo-7B-Stage1 | 406 | 371 | 0.232 | 0.236 | 4 |
| T1, clean and repeat | Bolmo-7B | 406 | 392 | 0.800 | 0.808 | 9 |
| T2, clean and nukta_precompose | Olmo 3 7B | 238 | 238 | 0.987 | 0.987 | 0 |
| T2, clean and nukta_precompose | Bolmo-7B-Stage1 | 238 | 238 | 0.672 | 0.672 | 0 |
| T2, clean and nukta_precompose | Bolmo-7B | 238 | 238 | 0.798 | 0.798 | 0 |
| Probe, plain digit strings | Olmo 3 7B | 300 | 300 | 1.000 | 1.000 | 0 |
| Probe, plain digit strings | Bolmo-7B-Stage1 | 300 | 283 | 0.200 | 0.200 | 0 |
| Probe, plain digit strings | Bolmo-7B | 300 | 249 | 0.587 | 0.570 | 5 |

- The parent gives the same answer on all 944 prompts.
- On the Devanagari cell all three models give the same answers in both dtypes (714 prompts).
- The byte models give different answers on some identifiers and digit strings. Most of these answers are wrong
  in both dtypes with different digits: the correctness changes on 18 of 1,412 prompts of the two byte models
  in these two cells.

### The three results (decision rule of the preregistration, section 7)

| Result | Contrast | float16 [95% CI] | bfloat16 [95% CI] | Holds in bfloat16 |
|---|---|---|---|---|
| P1 | T1: final − parent retention under repeat (n=183) | −0.191 [−0.251, −0.137] | −0.175 [−0.235, −0.120] | yes |
| P2 | T2: DiD under nukta_precompose (n=119) | −0.361 [−0.446, −0.277] | −0.361 [−0.446, −0.277] | yes |
| P3 | Probe: final − parent, 14 to 22 digits (n=180) | −0.689 [−0.756, −0.622] | −0.717 [−0.783, −0.650] | yes |

All three bfloat16 estimates have the sign of the float16 estimates, and their intervals do not contain 0. The
probe gap on short digit strings is 0.000 in both dtypes. The limit stays: a float32 reference does not fit on this
hardware, and the check covers three cells, not all 7B runs.

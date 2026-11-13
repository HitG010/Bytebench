# Exploratory analyses: the parent's segmentation and the test scale

Date: 13 November 2026. Command: `python scripts/exploratory_segmentation.py` (about 1 minute; full tables:
`results/exploratory/segmentation.md` and `segmentation.json`, not in git). Paper: Figure 2b, Table 2
(`paper/tables/segmentation.tex`), appendix tables `digits.tex` and `language.tex` (`python scripts/make_figures.py`).

**These analyses are not preregistered.** We planned them on 13 November 2026, after a second pre-submission review,
with all results known. They use the records of the preregistered copy-mode runs with clean shots and the same
bootstrap (10,000 resamples, seed 0). 1B and 7B: strict EM; 8B: NFC EM. A check with separate code gave the same
final − parent estimates as the confirmatory scripts for all cells.

## 1. The parent tokenizers segment digits differently

| Set | Parent | Digits per token | Tokens of ` OD644252611415552699` |
|---|---|---|---|
| 1B | OLMo-2 1B | 2.55 | `ĠOD 644 252 611 415 552 699` |
| 7B | Olmo 3 7B | 2.55 | the same |
| 8B | Qwen3-8B-Base | 1.00 | `ĠOD 6 4 4 2 5 2 6 1 1 4 1 5 5 5 2 6 9 9` |

The byteified models are trained to make patches where the parent makes tokens. So a digit string is a sequence of
3-byte patches in the Bolmo models and a sequence of 1-byte patches in Bwen.

## 2. Long digit strings fail in the Bolmo sets without noise

Clean T1 exact match by the longest digit string of the gold. The 49 items with 11 or more digits are the order IDs
of the format `OD` + 18 digits.

| Set | Longest digit string | n | Parent | Stage 1 | Final |
|---|---|---|---|---|---|
| 1B | 1–6 | 535 | 0.968 | 0.544 | 0.921 |
| 1B | 7–10 | 316 | 0.968 | 0.737 | 0.962 |
| 1B | 11 or more | 49 | 0.878 | 0.000 | 0.694 |
| 7B | 1–6 | 535 | 0.994 | 0.578 | 0.974 |
| 7B | 7–10 | 316 | 0.994 | 0.082 | 0.984 |
| 7B | 11 or more | 49 | 1.000 | 0.000 | **0.020** |
| 8B | 1–6 | 535 | 0.998 | 0.718 | 0.985 |
| 8B | 7–10 | 316 | 0.997 | 0.943 | 1.000 |
| 8B | 11 or more | 49 | 1.000 | 0.980 | 1.000 |

- Bolmo-7B copies 1 of the 49 clean 18-digit order IDs; its parent copies 49. These items give 48 of the 67 clean T1
  errors of Bolmo-7B. On the order IDs with separators (3-7-7 digits) Bolmo-7B scores 1.00.
- Final − parent on the 49 items: 1B −0.184 [−0.367, −0.020]; 7B −0.980 [−1.000, −0.939]; 8B 0.000.
- The wrong answers drop or change digits after about 12 digits (e.g. `OD644252611415552699` → `OD64425261141506699`).
- T2 prompts are longer than these prompts (mean 867 bytes against 597), and Bolmo-7B scores 0.956 on clean T2. So the
  errors do not come from the prompt length alone.

**Limits.** 49 items of one format. Tokenizer and parent family are confounded (two tokenizers in three sets). The 7B
set ran in float16; we have no bfloat16 or float32 reference for these items yet. The string probe and the bfloat16
check test this result (`docs/preregistration_digits.md`).

## 3. The repeat disadvantage follows the segmentation

Repeat cell, items that the parent and the final model copy correctly when clean; noisy exact match by the kind of
the repeated characters.

| Set | Repeated characters | n | Parent | Final | Final − parent [95% CI] |
|---|---|---|---|---|---|
| 1B | digits | 328 | 0.991 | 0.924 | −0.067 [−0.098, −0.037] |
| 1B | letters or other | 130 | 0.931 | 0.692 | −0.238 [−0.315, −0.162] |
| 1B | both | 87 | 0.816 | 0.621 | −0.195 [−0.299, −0.103] |
| 7B | digits | 326 | 1.000 | 0.844 | −0.156 [−0.196, −0.117] |
| 7B | letters or other | 142 | 0.958 | 0.683 | −0.275 [−0.352, −0.197] |
| 7B | both | 79 | 0.810 | 0.658 | −0.152 [−0.241, −0.063] |
| 8B | digits | 361 | 0.997 | 0.997 | 0.000 |
| 8B | letters or other | 154 | 0.974 | 0.773 | −0.201 [−0.266, −0.143] |
| 8B | both | 91 | 0.934 | 0.780 | −0.154 [−0.231, −0.088] |

Where the parent has one token per digit (8B), repeated digits cause no loss. Repeated letters, which all three
parents merge into longer tokens, cause a loss of 0.20 to 0.28 in all three sets. This agrees with the patch-boundary
analysis at 1B (`docs/repeat_mechanism.md`).

## 4. Final − parent as conditional retention, and the scale of the DiD

A DiD is an interaction on the probability scale. When the clean accuracies differ, its sign can change on another
scale. At 7B the repeat interaction on the log-odds scale is +0.19 [−0.48, +1.28], although the DiD is −0.170: the
parent's errors rise from 0.8% to 3.9% and the byte model's from 10.1% to 30.2%, which is a smaller ratio. Most of the
byte model's clean errors are the 18-digit order IDs (section 2), which cannot lose accuracy under noise.

So the paper now shows family A also as conditional retention (final − parent noisy EM on the items that both copy
correctly when clean; Holm within set and task; Figure 2b), and it claims an advantage or a disadvantage only if the
DiD and the retention agree.

| Set | Significant with both measures |
|---|---|
| 1B T1 | + antspeak, random_case, punct_insert, homoglyph, separator_swap; − repeat |
| 1B T2 | + joiner_insert; − nukta_precompose |
| 7B T1 | + homoglyph; − repeat |
| 7B T2 | − nukta_precompose, zero_width |
| 8B T1 | + zero_width (normalization by the parent); − repeat, random_case |
| 8B T2 | − joiner_insert (19 draws; not significant with clusters or with the correction of section 6) |

Retention only: 7B T1 drop (−0.022) and random_case (−0.050); 7B T2 joiner_insert (−0.056). DiD only: 1B space_delete;
7B antspeak, space_insert, zero_width (T1) and nukta_decompose.

## 5. English and Hinglish carrier sentences

The family-A DiD for the items of each carrier language is in `results/exploratory/segmentation.md`, section 6. In
all three sets, every effect that is significant in both languages has the same sign in both (e.g. 1B antspeak +0.127
and +0.118; repeat −0.102 and −0.134). Some effects are significant in one language only (1B homoglyph: English
+0.014, Hinglish +0.142). We did not test the difference between the languages.

## 6. One Holm correction over all family-A tests

46 tests (three sets, two tasks; the two nukta cells at 8B are not tested). One verdict changes: joiner_insert at 8B
(Holm p 0.017 within the family, 0.11 over all tests).

## 7. Precomposed nukta letters in natural text

MASSIVE hi-IN: 611 of 16,521 utterances (3.7%) have a precomposed nukta letter (U+0958–U+095F), 1,215 have a
decomposed one, and 1,811 have a nukta of either kind. Most frequent: U+095C (246), U+095B (199), U+095E (128). So
both encodings occur in natural Hindi text, and the error of section 6.2 of the paper is not limited to synthetic
noise. T2 oversamples these letters: 89 of its 1,000 clean spans have a precomposed letter.

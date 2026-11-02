# Bwen-8B main runs: T1 identifiers and T2 Devanagari

Date: 28 October 2026. Kaggle kernels `hiteshfigureout/bytebench-8b-parent`, `-t2-stage1`, `-t2-final`,
`-t1-stage1` and `-t1-final`, code build `build-8485721117bd` (the code of commit `f13aa09`).
Design and predictions: `docs/preregistration_8b.md` (frozen, git tag `prereg-8b`). The confirmatory script
(`scripts/confirmatory_8b.py`) was committed before the results existed. The secondary analyses
(`scripts/secondary_8b.py`) were written after the results, as planned in section 9 of the preregistration.

## Set-up and checks

| Item | Value |
|---|---|
| Models | `Qwen/Qwen3-8B-Base` (parent), `allenai/Bwen-8B-Stage1`, `allenai/Bwen-8B` (final); pinned revisions |
| Device | Kaggle, 2 × T4, float16, one model split over both GPUs and loaded one shard at a time; the xLSTM layers of the byte models in float32 (`docs/smoke_8b.md`). Batch size 1. |
| Task | The same items and noise draws as the 1B main runs: `t1-00100`–`t1-00999` and `t2-00100`–`t2-00999`, copy mode, 4 clean shots. 6,665 (T1) and 3,038 (T2) records per model. |
| Data check | In each kernel, the SHA-256 of the data files is the preregistered one (T1 `f65874cb…0023`, `970b674e…9c9b`; T2 `9a0c1377…5c07`, `47d2b892…e1e2`). |
| Run check | All six jobs exited with code 0. No job reached the 11-hour limit; no kernel was resumed. |
| Design check | `confirmatory_8b.py`: pinned revisions, float16 on 2 GPUs, copy mode with clean shots, no duplicate records, items 100–999, the preregistered noise cells, the expected number of records per model: **OK** for both tasks. |
| Same answers as the smoke test | On all prompts that the smoke test also ran (T1: 33 per model, T2: 42 per model), each model gives the same prediction and the same gold NLL (difference 0.0000). |
| Download | In `t2-final`, the download of the last checkpoint shard of Bwen-8B timed out, and the download resumed. The same answers as the smoke test show that the weights were complete. |
| Time | `t2-stage1` 3.68 h, `parent` 4.24 h (T2 1.61 h, T1 2.63 h), `t2-final` 3.80 h, `t1-stage1` 5.58 h, `t1-final` 5.44 h. Total 22.7 GPU-hours (estimate: 25.5). |
| Results | `results/main_8b/` (not in git): records, logs, `confirmatory_8b.md` and `secondary_8b.md` in each task folder |

## 1. Clean accuracy (900 items per task)

| Model | T1 NFC EM | T1 gold bits per byte | T2 NFC EM | T2 strict EM | T2 gold bits per byte |
|---|---|---|---|---|---|
| Parent (Qwen3-8B-Base) | 0.998 | 0.003 | 0.998 | 0.911 | 0.096 |
| Stage 1 | 0.811 | 0.394 | 0.944 | 0.868 | 0.024 |
| Final (Bwen-8B) | 0.991 | 0.013 | 0.994 | 0.908 | 0.003 |

- T1: NFC changes no T1 text, so strict EM is the same as NFC EM.
- T2: 78 clean golds have precomposed nukta letters. All three models write the NFC form (section 3.2), so strict EM is lower.
- The new subword tf_em rule works: tf_em is the same as NFC EM on 100% of the clean records of the parent and the final model (Stage 1: 98.8% in T1, 99.8% in T2). In the smoke test, the parent's tf_em was 0 on all T2 prompts.
- The 8B models are near the ceiling on clean items. The 1B values were 0.963 / 0.582 / 0.923 (T1) and 0.894 / 0.818 / 0.858 (T2, strict EM).

## 2. Confirmatory tests

NFC exact match, paired bootstrap over items (10,000 resamples), two-sided, Holm correction within each family at α = 0.05.
Items with several draws (homoglyph) are averaged per item. Full output: `results/main_8b/<task>/confirmatory_8b.md`.

### T1, Family A: DiD, final − parent (T1-H1a, T1-H1b)

DiD > 0 means that the byte model loses less accuracy than the parent.

| Noise type | Rate | n | Parent clean → noisy | Final clean → noisy | DiD [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|
| zero_width | 0.1 | 588 | 0.998 → 0.526 | 0.993 → 0.762 | **+0.241** [+0.202, +0.282] | <0.0001 | no prediction; significant |
| punct_insert (context) | 0.1 | 890 | 0.998 → 1.000 | 0.991 → 0.994 | +0.001 [−0.006, +0.008] | 1 | H1a not supported |
| space_delete | 1.0 | 108 | 0.991 → 1.000 | 0.991 → 1.000 | +0.000 [−0.028, +0.028] | 1 | no prediction |
| separator_swap | 1.0 | 297 | 0.997 → 0.987 | 0.990 → 0.976 | −0.003 [−0.020, +0.013] | 1 | H1a not supported |
| drop | 0.1 | 615 | 0.997 → 0.998 | 0.993 → 0.989 | −0.007 [−0.015, +0.000] | 0.669 | no prediction |
| space_insert | 0.1 | 570 | 0.996 → 0.530 | 0.989 → 0.505 | −0.018 [−0.046, +0.011] | 1 | no prediction |
| antspeak | 1.0 | 900 | 0.998 → 0.596 | 0.991 → 0.569 | −0.020 [−0.043, +0.003] | 0.564 | H1a not supported |
| homoglyph | 0.2 | 401 | 1.000 → 0.902 | 0.995 → 0.859 | −0.038 [−0.077, +0.001] | 0.400 | H1a not supported |
| random_case | 0.5 | 513 | 0.996 → 0.965 | 0.992 → 0.903 | **−0.058** [−0.086, −0.033] | <0.0001 | H1a: opposite, significant |
| repeat | 0.1 | 613 | 0.997 → 0.980 | 0.992 → 0.904 | **−0.072** [−0.095, −0.051] | <0.0001 | H1b supported |

### T1, Family B: conditional retention, Stage 1 − parent (T1-H2)

Only items that both models answer correctly when clean.

| Noise type | n | Difference [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|
| homoglyph | 269 | −0.257 [−0.314, −0.199] | <0.0001 | supported |
| random_case | 360 | −0.225 [−0.272, −0.181] | <0.0001 | supported |
| repeat | 487 | −0.224 [−0.263, −0.187] | <0.0001 | supported |
| antspeak | 729 | −0.071 [−0.099, −0.044] | <0.0001 | supported |
| separator_swap | 238 | −0.059 [−0.088, −0.029] | <0.0001 | supported |
| space_insert | 464 | −0.052 [−0.086, −0.019] | 0.0078 | supported |
| drop | 499 | −0.044 [−0.062, −0.028] | <0.0001 | supported |
| punct_insert | 723 | −0.006 [−0.011, −0.001] | 0.072 | not supported |
| zero_width | 478 | **+0.094** [+0.052, +0.136] | <0.0001 | opposite, significant |
| space_delete | 94 | +0.000 [+0.000, +0.000] | 1 | no prediction |

### T1, Family C: conditional retention, final − Stage 1 (T1-H3)

| Noise type | n | Difference [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|
| repeat | 487 | +0.179 [+0.146, +0.216] | <0.0001 | supported |
| random_case | 359 | +0.173 [+0.125, +0.223] | <0.0001 | supported |
| homoglyph | 269 | +0.172 [+0.124, +0.221] | <0.0001 | supported |
| zero_width | 477 | +0.155 [+0.113, +0.197] | <0.0001 | supported |
| separator_swap | 236 | +0.051 [+0.021, +0.085] | 0.009 | supported |
| drop | 499 | +0.046 [+0.028, +0.064] | <0.0001 | supported |
| antspeak | 727 | +0.040 [+0.014, +0.067] | 0.016 | supported |
| space_insert | 462 | +0.030 [−0.006, +0.067] | 0.346 | not supported |
| punct_insert | 721 | +0.004 [−0.001, +0.011] | 0.5 | not supported |
| space_delete | 93 | +0.000 [+0.000, +0.000] | 1 | no prediction |

Stage 1 clean → noisy, for reference: antspeak 0.811 → 0.538, homoglyph 0.671 → 0.557, random_case 0.704 → 0.645, repeat 0.796 → 0.622, space_insert 0.816 → 0.400, zero_width 0.815 → 0.503.

### T2, Family A: DiD, final − parent (T2-H1)

| Noise type | Rate | n | Parent clean → noisy | Final clean → noisy | DiD [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|
| punct_insert (context) | 0.1 | 809 | 0.999 → 0.998 | 0.995 → 0.996 | +0.002 [+0.000, +0.006] | 0.772 | no prediction |
| vowel_split | 1.0 | 233 | 0.991 → 1.000 | 0.987 → 0.991 | −0.004 [−0.026, +0.013] | 1 | no prediction |
| zero_width | 0.1 | 531 | 0.996 → 0.955 | 0.996 → 0.949 | −0.006 [−0.030, +0.019] | 1 | no prediction |
| joiner_insert | 1.0 | 368 | 1.000 → 0.981 | 0.995 → 0.940 | **−0.035** [−0.060, −0.014] | 0.017 | H1: opposite, significant |

### T2, Families B and C (T2-H2, T2-H3)

| Noise type | Stage 1 − parent [95% CI] (n) | p (Holm) | Verdict | Final − Stage 1 [95% CI] (n) | p (Holm) | Verdict |
|---|---|---|---|---|---|---|
| zero_width | −0.091 [−0.124, −0.061] (493) | <0.0001 | supported | +0.092 [+0.059, +0.124] (491) | <0.0001 | supported |
| joiner_insert | −0.006 [−0.023, +0.012] (342) | 1 | not supported | +0.006 [+0.000, +0.015] (341) | 0.543 | not supported |
| vowel_split | +0.000 [+0.000, +0.000] (221) | 1 | no prediction | −0.005 [−0.014, +0.000] (218) | 0.748 | no prediction |
| punct_insert | −0.003 [−0.008, +0.003] (768) | 1 | no prediction | +0.004 [+0.000, +0.009] (765) | 0.287 | no prediction |

Stage 1 clean → noisy: zero_width 0.928 → 0.817, joiner_insert 0.929 → 0.924.

### T2 check: nukta draws

The two nukta noise types are not tested: after the NFC of the Qwen tokenizer, their prompts are the same as the clean prompts. On all 197 nukta draws, each of the three models gives its clean prediction, with a gold-NLL difference of 0.0000. The check is passed.

### Summary of the predictions

| ID | Result |
|---|---|
| T1-H1a | **Supported for 0 of 5** (antspeak, random_case, punct_insert, homoglyph, separator_swap). random_case is significant in the opposite direction (−0.058). |
| T1-H1b | **Supported.** repeat: −0.072. The byte model loses more accuracy when characters are repeated, as at 1B (−0.117). |
| T1-H2 | **Supported for 7 of 9.** punct_insert: not significant. zero_width: significant in the opposite direction (+0.094; Stage 1 keeps the zero-width characters more often than the parent). |
| T1-H3 | **Supported for 7 of 9.** punct_insert and space_insert: not significant. |
| T2-H1 | **Not supported; significant in the opposite direction.** joiner_insert: −0.035 (1B: +0.092). |
| T2-H2 | **Supported for 1 of 2** (zero_width). |
| T2-H3 | **Supported for 1 of 2** (zero_width). |
| Not predicted | T1 zero_width: DiD +0.241 in favour of the byte model (1B: +0.012, not significant). |

**Main result.** At 8B, the byte model (Bwen-8B) is not more robust than its subword parent in general. Of the six 1B advantages that were predicted to replicate (T1-H1a and T2-H1), none replicates, and two are significant in the opposite direction (T1 random_case, T2 joiner_insert). The 1B disadvantage for repeated characters replicates. One new large advantage appears: Bwen-8B keeps zero-width spaces in identifiers, and its parent removes them (section 3.4).

The two-stage pattern replicates in direction for most noise types: the byte interface alone (Stage 1) makes copying less robust, and the Stage-2 training gives the robustness back. But at 8B the Stage-2 training only brings the final model back to the parent's level, not above it. The sizes are smaller than at 1B (for example repeat: Stage 1 − parent −0.224 at 8B, −0.584 at 1B).

The parent is the main difference. Qwen3-8B-Base is almost immune to most noise types (for example random_case 0.996 → 0.965; OLMo-2 1B: 0.949 → 0.743). Where the parent still loses much accuracy (antspeak, space_insert, zero_width), almost all its errors are "normalizations": it writes the clean form of the ID (section 3.4).

## 3. Secondary analyses (not confirmatory)

The p-values in this section are Holm-corrected within a family where a table repeats the confirmatory families; there is no correction over the analyses. Full output: `results/main_8b/<task>/secondary_8b.md`.

### 3.1 Other metrics: DiD, final − parent

| Task | Noise type | NFC EM | Strict EM | Normalized EM | Contains | tf_em |
|---|---|---|---|---|---|---|
| T1 | zero_width | +0.241* | +0.241* | −0.002 | +0.241* | +0.236* |
| T1 | random_case | −0.058* | −0.058* | −0.002 | −0.058* | −0.057* |
| T1 | repeat | −0.072* | −0.072* | −0.059* | −0.070* | −0.069* |
| T1 | homoglyph | −0.038 | −0.038 | −0.038 | −0.037 | −0.046 |
| T1 | antspeak | −0.020 | −0.020 | −0.020 | −0.021 | −0.022 |
| T2 | joiner_insert | −0.035* | −0.016 | −0.049* | −0.016 | −0.038* |
| T2 | zero_width | −0.006 | −0.008 | −0.036* | −0.008 | −0.006 |

\* Holm p < 0.05 within the family. The other T1 and T2 cells are near 0 with all metrics.

- Normalized EM applies NFKC, removes invisible characters and ignores case. With it, the T1 zero_width and random_case effects are 0. Thus both effects are about whether a model copies the invisible characters and the case exactly, not about whether it finds the ID.
- T2 joiner_insert: with strict EM the DiD is −0.016 (not significant). Strict EM counts all 38 draws where NFC changes the gold as wrong for every model, and 7 of the final model's 20 losses are on these draws (section 3.5). With normalized EM the DiD is larger (−0.049): the final model's errors are in the visible characters, and the parent's 4 normalizations become correct.
- T2 zero_width: with normalized EM, the final model is worse than the parent (−0.036). The parent's errors are mostly removals of the zero-width spaces (18 of its 24 errors), which normalized EM accepts. The final model's errors are mostly in the visible characters (21 of its 27 errors are near misses).
- Verdicts with each metric (all predicted tests of T1 and T2): NFC EM 17 of 29 supported, strict EM 17, normalized EM 17, contains 16, tf_em 14.

### 3.2 T2: strict-EM errors that are only the NFC form of the gold

| Cell | Parent | Stage 1 | Final |
|---|---|---|---|
| clean | 78 of 900 | 69 of 900 | 78 of 900 |
| nukta_precompose | 118 of 119 | 101 of 119 | 116 of 119 |
| joiner_insert | 38 of 368 | 31 of 368 | 31 of 368 |
| punct_insert | 71 of 809 | 64 of 809 | 71 of 809 |
| zero_width | 49 of 531 | 40 of 531 | 50 of 531 |
| vowel_split | 6 of 233 | 5 of 233 | 6 of 233 |

These are the items where NFC changes the gold (the counts of the preregistration, section 3). The models cannot write another form, so strict EM would measure the tokenizer, not the model. This is the reason for NFC EM as the primary metric.

**Precomposed nukta letters (78 clean items).** At 1B, the byte models dropped the mark before a precomposed nukta letter (`docs/main_t2.md` section 3.4). At 8B, the tokenizer changes these letters into the two-character form, and the error does not occur: NFC EM on the 78 items is 1.000 (parent), 0.885 (Stage 1) and 1.000 (final). The 1B values (strict EM) were 0.833, 0.513 and 0.603.

### 3.3 Gold scoring (no generation)

Change in gold bits per byte from the clean to the noisy form, per item. "Parent − final" > 0: the byte model is less affected.

| Task | Noise type | Parent | Stage 1 | Final | Parent − final [95% CI] |
|---|---|---|---|---|---|
| T1 | antspeak | +0.106 | −0.151 | +0.228 | −0.123 [−0.175, −0.074] |
| T1 | space_insert | +0.101 | +0.121 | +0.181 | −0.080 [−0.111, −0.052] |
| T1 | repeat | +0.007 | +0.297 | +0.036 | −0.028 [−0.052, −0.012] |
| T1 | random_case | +0.017 | −0.032 | +0.041 | −0.024 [−0.036, −0.013] |
| T1 | zero_width | +0.074 | +0.049 | +0.095 | −0.021 [−0.046, +0.000] |
| T1 | homoglyph | +0.033 | −0.140 | +0.050 | −0.017 [−0.035, −0.002] |
| T2 | zero_width | −0.003 | +0.016 | +0.013 | −0.016 [−0.021, −0.011] |
| T2 | joiner_insert | −0.004 | +0.015 | +0.009 | −0.013 [−0.017, −0.009] |

- For antspeak, space_insert, repeat, random_case and homoglyph, the noise increases the gold cost more for the byte model than for the parent (CIs below 0). For zero_width the estimate is also negative (−0.021 [−0.046, +0.000]), although the byte model has the large EM advantage: the noise raises the parent's gold cost less, but in greedy decoding the parent selects the clean form more often. The gold scores and EM also disagreed for homoglyph at 1B.
- The T2 changes are very small for all models.
- tf_stop (byte models only): Stage 1 0.956–1.000, final 0.992–1.000 in all cells. The byte models stop after the gold almost always.

### 3.4 Failure types

Wrong answers (NFC EM). "Normalized": the model wrote the clean form of the ID or span, so it removed the noise.

| Task | Noise type | Parent: normalized / wrong | Stage 1 | Final |
|---|---|---|---|---|
| T1 | antspeak | 341 / 364 | 312 / 416 | 342 / 388 |
| T1 | space_insert | 249 / 268 | 205 / 342 | 253 / 282 |
| T1 | zero_width | 277 / 279 | 186 / 292 | 134 / 140 |
| T1 | homoglyph | 59 / 60 | 127 / 329 | 76 / 83 |
| T1 | random_case | 14 / 18 | 44 / 182 | 34 / 50 |
| T1 | repeat | 3 / 12 | 11 / 232 | 7 / 59 |
| T2 | zero_width | 18 / 24 | 37 / 97 | 3 / 27 |
| T2 | joiner_insert | 4 / 7 | 0 / 28 | 0 / 22 |

- **At 8B, most errors of the parent and the final model are normalizations.** For antspeak and space_insert, the two models remove the inserted spaces equally often, so the DiD is near 0.
- **T1 zero_width.** The noise is U+200B (zero-width space) in both tasks. The parent removes it and writes the clean ID in 277 of 588 draws; the final model in 134. The final model keeps the character in 450 of 588 predictions (the parent: 309). This is the +0.241 DiD. In T2, the parent removes the same character much less often (18 times).
- **repeat.** The final model's errors are not normalizations (7 of 59). In the examined errors, it writes a repeated character one time too few or too many (`IIINNNN` → `IIINNN`; 27 near misses), or it writes repeated spaces as one space (13 format only). This is the same type of error as at 1B (`docs/repeat_mechanism.md`).
- **random_case.** The final model writes the clean (original-case) form in 34 of 50 errors, and changes only the case in 11 more. With normalized EM there is no difference (section 3.1).
- Stage 1 makes many errors of all types, also on clean items (170 T1 errors: span errors, dropped prefixes, near misses).

### 3.5 T2 joiner_insert: the virama after a nukta (exploratory, not planned)

This analysis was not in the preregistration. It explains the T2-H1 result.

| Model | Draws where the gold has nukta + virama (n = 19) | Other draws (n = 349) | Errors: virama after the nukta dropped |
|---|---|---|---|
| Parent | 0.895 | 0.986 | 0 of 7 |
| Stage 1 | 0.000 | 0.974 | 3 of 28 |
| Final | 0.053 | 0.989 | 17 of 22 |

- In 19 joiner draws, the gold (after NFC) has a nukta, a virama and the inserted joiner: for example पिज़्‍ज़ा (ज + nukta + virama + ZWJ + ज + nukta + ा). 7 of these golds have a precomposed letter that NFC decomposes; 12 have the two-character form already.
- The final model writes the nukta and the joiner, but drops the virama between them (पिज़‍ज़ा) in 17 of its 22 errors. On the other 349 draws, the final model and the parent have the same accuracy (0.989 and 0.986).
- The clean form of these items has no joiner, and the final model copies it correctly (0.947 on these 19 clean items). Stage 1 already fails on these items when clean (0.158). For this reason, the conditional-retention tests (families B and C) do not include most of these items, and they show no effect.
- Thus the opposite T2-H1 result comes from one character sequence, mostly in one word (पिज़्ज़ा). It is a combining-mark error of the same type as the 1B nukta error (a mark next to a nukta is dropped), not a general loss of robustness to joiners.
- The cause is not known. A patch-boundary analysis as in `docs/repeat_mechanism.md` can examine it.

### 3.6 RQ4: T2 against T1 (descriptive)

| Comparison | Noise type | T1 (identifiers) | T2 (Devanagari) |
|---|---|---|---|
| Final − parent DiD | zero_width 0.1 | +0.241 [+0.202, +0.282] | −0.006 [−0.030, +0.019] |
| Stage 1 − parent retention | zero_width 0.1 | +0.094 [+0.052, +0.136] | −0.091 [−0.124, −0.061] |
| Final − Stage 1 retention | zero_width 0.1 | +0.155 [+0.113, +0.197] | +0.092 [+0.059, +0.124] |
| Final − parent DiD | punct_insert 0.1 (control) | +0.001 [−0.006, +0.008] | +0.002 [+0.000, +0.006] |

The zero_width difference between the tasks comes from the parent: it removes U+200B from Latin and digit IDs, but not from Devanagari spans (section 3.4). punct_insert has no effect in either task at 8B. The formats are different (T2 uses brackets), so this comparison is descriptive only.

### 3.7 Input size and time

Context length on noisy draws, relative to the same items when clean:

| Task | Noise type | Bytes | Parent tokens |
|---|---|---|---|
| T1 | antspeak | ×1.182 | ×1.370 |
| T1 | punct_insert | ×1.080 | ×1.248 |
| T1 | repeat | ×1.058 | ×1.113 |
| T1 | zero_width | ×1.084 | ×1.070 |
| T2 | punct_insert | ×1.031 | ×1.077 |
| T2 | joiner_insert | ×1.033 | ×1.053 |
| T2 | zero_width | ×1.044 | ×1.039 |
| T2 | nukta_precompose / nukta_decompose | ×0.972 / ×1.026 | ×1.000 / ×1.000 |

- A clean context has 2.38 (T1) and 2.76 (T2) bytes per Qwen3 token. The OLMo-2 tokenizer had 3.05 and 2.56.
- The two nukta noise types do not change the token count (NFC). The byte models also read the NFC form (×1.000 units).
- Time per prompt on 2 × T4 in float16 (generation and gold scoring): T1 parent 1.17 s, Stage 1 1.45 s, final 1.41 s; T2 1.48 s, 2.08 s, 2.01 s. Per 100 prompt bytes on clean items, final / parent: ×1.23 (T1) and ×1.41 (T2). These values are only approximate: one model is split over two GPUs, and the byte models run their xLSTM layers in float32.

### 3.8 1B and 8B (descriptive)

Final − parent DiD on the same items and noise cells. 1B: strict EM (the 1B primary metric); 8B: NFC EM. * = Holm p < 0.05 within the family of each run.

| Task | Noise type | 1B | 8B |
|---|---|---|---|
| T1 | antspeak | +0.122* | −0.020 |
| T1 | random_case | +0.117* | −0.058* |
| T1 | separator_swap | +0.077* | −0.003 |
| T1 | homoglyph | +0.076* | −0.038 |
| T1 | space_delete | +0.065* | +0.000 |
| T1 | punct_insert | +0.044* | +0.001 |
| T1 | space_insert | +0.035 | −0.018 |
| T1 | drop | +0.015 | −0.007 |
| T1 | zero_width | +0.012 | +0.241* |
| T1 | repeat | −0.117* | −0.072* |
| T2 | joiner_insert | +0.092* | −0.035* |
| T2 | zero_width | +0.051 | −0.006 |
| T2 | vowel_split | +0.021 | −0.004 |
| T2 | punct_insert | −0.016 | +0.002 |
| T2 | nukta_precompose | −0.303* | not tested (invisible) |
| T2 | nukta_decompose | +0.205 | not tested (invisible) |

- The 1B T2 results with NFC EM are the same as with strict EM, except nukta_decompose (+0.218, now significant) and its retention tests. The 1B tokenizers do not apply NFC.
- Stage 1 − parent retention is negative at both sizes for most noise types, but smaller at 8B (for example drop −0.265 → −0.044, space_insert −0.254 → −0.052, punct_insert −0.132 → −0.006). Stage 1 is also much better at 8B on clean items (T1 0.582 → 0.811).
- The two sets differ in more than size: a different parent family (OLMo-2 against Qwen3), a different tokenizer (the Qwen tokenizer applies NFC) and possibly different Stage-2 data (the Nature paper describes one data mix and no separate 1B data). Thus the 1B–8B differences are not an effect of size alone (preregistration, section 1).

### 3.9 The tests without the smoke items

The smoke test ran 15 of the main-run items (`t1-00100`–`t1-00104`, `t2-00100`–`t2-00109`). Without these items, no verdict changes in either task. The largest change of an estimate is 0.002.

### 3.10 DiD against conditional retention (parent and final)

The two measures agree in all cells (largest difference 0.006: T1 random_case −0.063 against −0.058; T1 zero_width +0.240 against +0.241; T2 joiner_insert −0.036 against −0.035). At 8B, the parent and the final model have almost the same clean accuracy, so the DiD is not affected by the clean level (as space_delete at 1B was).

## 4. Limitations

- One 8B model set. The final − parent DiD shows the effect of "byte interface + Stage-2 data", not of bytes alone (training confound, as at 1B).
- The 1B–8B comparison is descriptive and is not a clean test of model size (section 3.8).
- Copy mode counts the removal of noise as an error. At 8B, most errors are of this type (section 3.4). Thus the results are about exact copying. For a task that needs the clean form, the models that "normalize" give the better answer.
- The parent is near the ceiling on clean items and on many noise types. Where the parent loses almost nothing, the byte model cannot show an advantage.
- The T2 joiner result comes from 19 draws, mostly of one word (section 3.5). Sections 3.5 and the examples in 3.4 are exploratory.
- float16 on T4 GPUs, not the bfloat16 of the model release. In the smoke test, float16 gave the same answers as bfloat16 on 25 of 25 prompts per model.
- One run with greedy decoding; the items are the 1B items, including 15 smoke-test items (section 3.9).

## 5. Next steps

- A patch-boundary analysis of the two combining-mark errors: the 1B precomposed-nukta error and the 8B virama-after-nukta error (as in `docs/repeat_mechanism.md`).
- The paper draft: T1, T2 and canonical mode at 1B, with the 8B replication.
- Optional: T3 Hinglish; Phase 4 (cost and latency on one GPU in bfloat16).

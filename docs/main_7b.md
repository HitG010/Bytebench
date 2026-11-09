# Bolmo-7B main runs: results (Phase B, run 3)

Date: 8–9 November 2026. Kaggle kernels `hiteshfigureout/bytebench-7b-parent`, `-final`, `-t2-stage1` and
`-t1-stage1`, code build `build-fa95e2e45223` (the code of commit `447f333`). Design and predictions:
`docs/preregistration_7b.md` (frozen, git tag `prereg-7b`). Commands:
`python scripts/confirmatory_7b.py --task t1|t2 --results results/main_7b` and
`python scripts/exploratory_7b.py`. Full tables: `results/main_7b/t1_identifiers/confirmatory_7b.md`,
`results/main_7b/t2_devanagari/confirmatory_7b.md` and `results/main_7b/exploratory_7b.md` (not in git).

## 1. Result in short

**The disadvantages of the byte model repeat at 7B. Most advantages do not.**

- **Repeat (T1) and nukta_precompose (T2) repeat with large effects.** The final model loses more accuracy than its
  parent when a character is repeated (DiD −0.170) and when a nukta letter is precomposed (−0.361). Both results
  are robust to clusters. The nukta error is the 1B error: the byte models drop the vowel sign or virama just before
  a precomposed nukta letter (section 4.3).
- **Of the five T1 advantages predicted from 1B, two are significant as DiDs** (antspeak +0.072, homoglyph +0.112).
  But the final model's clean accuracy is lower than the parent's (0.926 against 0.994). On the items that both
  models answer correctly when clean, only homoglyph keeps an advantage (+0.081); antspeak does not (+0.024, not
  significant). This analysis is exploratory (section 4.1).
- **Stage 1 loses accuracy and Stage 2 recovers it on T1**, as at 1B (families B and C: 6 of 9 and 7 of 9). On T2,
  Stage 2 does not recover joiner_insert and zero_width, as at 8B.
- **Stage 1 is weak on clean T1 items:** strict EM 0.372 (1B Stage 1: 0.582). It drops or repeats characters inside
  the ID.

So at 7B the byte model is not more robust than its parent on these tasks, except for homoglyph. The 1B advantages
are not a general property of byteified models.

## 2. Checks

| Check | Result |
|---|---|
| Run | All four kernels exited with code 0 on two T4s. `parent` 3.08 h, `final` 6.92 h, `t2-stage1` 3.37 h, `t1-stage1` 3.61 h; total 16.98 GPU-hours (estimate: 20.6) |
| Data | SHA-256 as preregistered for all four files, in all kernels |
| Environment | torch 2.11.0+cu130 before and after the pip install |
| Design check | Passed for T1 and T2: pinned revisions, float16 on 2 GPUs, copy mode with clean shots, items `100`–`999`, 6,665 (T1) and 3,038 (T2) records per model, no duplicates |
| Empty answers | None |
| Deviations | None |

### Clean accuracy (strict EM, 900 items)

| Model | T1 | T2 |
|---|---|---|
| Olmo-3-1025-7B (parent) | 0.994 | 0.981 |
| Bolmo-7B-Stage1 | 0.372 | 0.916 |
| Bolmo-7B (final) | 0.926 | 0.956 |

The parent is near the ceiling on both tasks. A DiD can therefore come partly from the final model's clean errors.
Conditional retention (families B and C, and section 4.1) uses only items that the compared models answer correctly
when clean.

## 3. Preregistered tests

Strict EM, paired bootstrap over items (10,000 resamples), two-sided, Holm within each family at α = 0.05. A
prediction is supported if the estimate has the predicted sign and Holm p < 0.05.

### Verdicts

| ID | Prediction | Result | Verdict |
|---|---|---|---|
| T1-H1a | DiD > 0 for antspeak, random_case, punct_insert, homoglyph, separator_swap | antspeak +0.072, homoglyph +0.112; the other three not significant | 2 of 5 |
| T1-H1b | DiD < 0 for repeat | −0.170 [−0.201, −0.139] | Supported |
| T1-H2 | Stage 1 − parent retention < 0, 9 noise types | drop, homoglyph, punct_insert, random_case, repeat, space_insert; not antspeak, separator_swap, zero_width | 6 of 9 |
| T1-H3 | Final − Stage 1 retention > 0, 9 noise types | drop, homoglyph, punct_insert, random_case, repeat, separator_swap, space_insert; not antspeak, zero_width | 7 of 9 |
| T2-H1a | DiD > 0 for joiner_insert | −0.035 [−0.071, +0.000], Holm p = 0.18 | Not supported |
| T2-H1b | DiD < 0 for nukta_precompose | −0.361 [−0.446, −0.277] | Supported |
| T2-H2 | Stage 1 − parent retention < 0 for joiner_insert, nukta_precompose, zero_width | nukta_precompose −0.460, zero_width −0.090; joiner_insert −0.036 (Holm p = 0.055) | 2 of 3 |
| T2-H3 | Final − Stage 1 retention > 0 for the same three | nukta_precompose +0.071; joiner_insert −0.021, zero_width −0.013 | 1 of 3 |

No prediction was opposite and significant.

### Family A: DiD, final − parent

| Noise type | n | T1 DiD [95% CI] | Holm p | | Noise type | n | T2 DiD [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|---|
| antspeak | 900 | +0.072 [+0.043, +0.102] | <0.0001 | | joiner_insert | 368 | −0.035 [−0.071, +0.000] | 0.18 |
| homoglyph | 401 | +0.112 [+0.075, +0.151] | <0.0001 | | nukta_precompose | 119 | −0.361 [−0.446, −0.277] | <0.0001 |
| repeat | 613 | −0.170 [−0.201, −0.139] | <0.0001 | | nukta_decompose | 78 | +0.231 [+0.115, +0.346] | 0.0008 |
| space_insert | 570 | +0.095 [+0.058, +0.133] | <0.0001 | | zero_width | 531 | −0.105 [−0.139, −0.072] | <0.0001 |
| zero_width | 588 | +0.077 [+0.034, +0.119] | 0.0024 | | vowel_split | 233 | +0.009 [−0.013, +0.034] | 1 |
| punct_insert | 890 | +0.006 [+0.000, +0.011] | 0.27 | | punct_insert | 809 | +0.004 [−0.007, +0.015] | 1 |
| random_case | 513 | −0.016 [−0.047, +0.016] | 0.74 | | | | | |
| separator_swap | 297 | −0.027 [−0.061, +0.003] | 0.33 | | | | | |
| space_delete | 108 | −0.037 [−0.074, −0.009] | 0.16 | | | | | |
| drop | 615 | +0.002 [−0.018, +0.021] | 0.95 | | | | | |

T1 space_insert and zero_width and T2 nukta_decompose and zero_width are significant without a predicted direction.
The T2 nukta_decompose DiD is not robustness: the clean form of these items has precomposed nukta letters, and the
final model makes errors on them (section 4.3), as at 1B.

### Families B and C: conditional retention

| Noise type | T1 B: Stage 1 − parent | T1 C: final − Stage 1 | T2 B | T2 C |
|---|---|---|---|---|
| antspeak | +0.027 | −0.015 | | |
| drop | **−0.273** | **+0.256** | | |
| homoglyph | **−0.139** | **+0.168** | | |
| punct_insert | **−0.024** | **+0.024** | +0.005 | −0.001 |
| random_case | **−0.256** | **+0.239** | | |
| repeat | **−0.656** | **+0.526** | | |
| separator_swap | −0.050 | **+0.050** | | |
| space_delete | −0.077 | +0.077 | | |
| space_insert | **−0.105** | **+0.125** | | |
| zero_width | +0.000 | +0.016 | **−0.090** | −0.013 |
| joiner_insert | | | −0.036 | −0.021 |
| nukta_precompose | | | **−0.460** | **+0.071** |
| nukta_decompose | | | **−0.116** | +0.093 |
| vowel_split | | | +0.000 | +0.005 |

Bold: Holm p < 0.05.

### Sensitivity: cluster bootstrap

Verdicts that change with clusters (T1: carrier template; T2: the changed word): T1 family A antspeak (Holm p
<0.0001 → 0.18) and zero_width (0.0024 → 0.17, no prediction); T1 family B space_insert (0.012 → 0.11); T2 family C
nukta_precompose (0.0072 → 0.061). The repeat, homoglyph and nukta_precompose DiDs stay significant.

## 4. Exploratory analyses (not preregistered)

`scripts/exploratory_7b.py`; full output `results/main_7b/exploratory_7b.md`.

### 4.1 Final − parent retention

The final model's clean T1 accuracy is 0.068 lower than the parent's. A noisy item that the final model already
gets wrong when clean cannot lose accuracy, so the DiD can favour the final model for this reason only. Retention on
the items that both models answer correctly when clean removes this effect.

| T1 noise type | n | Final − parent retention [95% CI] | Holm p | DiD (section 3) |
|---|---|---|---|---|
| homoglyph | 358 | **+0.081 [+0.043, +0.118]** | <0.0001 | +0.112 |
| antspeak | 829 | +0.024 [−0.001, +0.051] | 0.43 | +0.072 |
| space_insert | 512 | +0.018 [−0.016, +0.051] | 0.79 | +0.095 |
| zero_width | 525 | −0.015 [−0.053, +0.023] | 0.79 | +0.077 |
| punct_insert | 819 | +0.004 [+0.000, +0.009] | 0.46 | +0.006 |
| separator_swap | 287 | −0.017 [−0.045, +0.010] | 0.79 | −0.027 |
| space_delete | 106 | −0.028 [−0.066, +0.000] | 0.46 | −0.037 |
| drop | 556 | **−0.022 [−0.036, −0.009]** | 0.0084 | +0.002 |
| random_case | 458 | **−0.050 [−0.079, −0.022]** | 0.0064 | −0.016 |
| repeat | 547 | **−0.186 [−0.221, −0.154]** | <0.0001 | −0.170 |

T2: joiner_insert −0.056 (Holm p = 0.004), nukta_precompose −0.371 (<0.0001), zero_width −0.106 (<0.0001); the
other three about 0.

**Only homoglyph keeps an advantage.** The antspeak, space_insert and zero_width DiDs come from the clean items. On
T2 the final model is less faithful than its parent for three noise types.

On the smaller set of items that all three models answer correctly when clean (the decomposition A = B + C of
`docs/exploratory.md`, section 2), only repeat (T1, −0.130) and joiner_insert, nukta_precompose and zero_width
(T2) differ significantly. Homoglyph is +0.033 [−0.014, +0.081] there (n = 160). At 1B this decomposition gave
significant advantages for antspeak (+0.076), random_case (+0.096) and separator_swap (+0.044).

### 4.2 Stage 1 on clean T1 items

Stage 1 answers 565 of 900 clean T1 items wrongly. Its answers are shorter (245) or longer (226) than the gold, with
dropped or repeated characters inside the ID (for example `7655322271` → `765532227271`). Long digit strings have the
most errors (PNR number 100 of 100 items wrong, phone number 99 of 101, order ID 98 of 100). The dtype check
(`docs/smoke_7b.md`) also found a low Stage-1 accuracy in bfloat16 (0.15 against 0.20 in float16), so float16 is
probably not the cause. Because of this, family B for T1 uses only 121–335 items per noise type.

### 4.3 Precomposed nukta letters

| Items | Model | Wrong | Mark just before the letter dropped |
|---|---|---|---|
| nukta_precompose, changed | Parent | 2 | 0 |
| nukta_precompose, changed | Stage 1 | 59 | 36 |
| nukta_precompose, changed | Final | 46 | 34 |
| Clean, gold has a precomposed letter (78) | Parent | 8 | 0 |
| Clean, gold has a precomposed letter (78) | Stage 1 | 34 | 18 |
| Clean, gold has a precomposed letter (78) | Final | 26 | 15 |

Example: gold `साफ़`, final model `सफ़` (the vowel sign ा before फ़ is dropped). This is the error of
`docs/main_t2.md`, section 3.4, at 1B. The parent never makes it. Stage 2 removes only a small part of it (family C
+0.071).

## 5. 1B, 7B and 8B (descriptive)

The three sets differ in parent, data and size, so this comparison does not identify a cause.

| Result | 1B | 7B | 8B |
|---|---|---|---|
| Repeat DiD | −0.117 | −0.170 | −0.072 |
| Nukta_precompose DiD (strict EM) | −0.303 | −0.361 | not testable |
| Homoglyph DiD | +0.076 | +0.112 | −0.038 |
| Antspeak DiD | +0.122 | +0.072 | −0.020 |
| Random_case DiD | +0.117 | −0.016 | −0.058 |
| Separator_swap DiD | +0.077 | −0.027 | −0.003 |
| T2 joiner_insert DiD | +0.092 | −0.035 | −0.035 |
| T2 zero_width: Stage 2 recovery (family C) | +0.274 | −0.013 | +0.092 |
| Clean T1 EM: parent / Stage 1 / final | 0.963 / 0.582 / 0.923 | 0.994 / 0.372 / 0.926 | 0.998 / 0.811 / 0.991 (NFC EM) |

- **Same at all sizes:** the repeat disadvantage, and the pattern on T1 that Stage 1 loses accuracy and Stage 2
  recovers it.
- **Same at 1B and 7B (one developer, Olmo parents):** the nukta_precompose error and a homoglyph advantage.
- **Same at 7B and 8B:** no advantage for random_case, separator_swap or joiner_insert.
- **Only at 1B and 7B:** the final model is clearly less accurate than its parent on clean T1 items (0.04 and 0.07
  lower). At 8B the two are almost equal. So at 1B and 7B a DiD can favour the byte model for this reason only.

The preregistration said: if 7B looks like 1B, family or tokenizer is more likely the cause of the 1B–8B difference;
if 7B looks like 8B, size or parent strength is. **The result is mixed.** For the advantages, 7B looks more like 8B:
with retention on the same items, only homoglyph is left. For the errors on Devanagari marks, 7B looks like 1B.

## 6. Limits

- **Float16 only.** Float32 does not fit on two T4s, so we cannot show that float16 gives the float32 answers. Some
  byte-model answers on long prompts change between float16 and bfloat16 (`docs/smoke_7b.md`).
- **Ceiling.** The parent is near 1.0 on clean items, and the T2 noisy EM of the parent is 0.954. An advantage of the
  byte model has little room on T2.
- **Clean shots only.** At 1B, the copy advantages became much smaller with noisy shots (`docs/main_noisy_shots.md`).
  This run does not test noisy shots at 7B.
- **One prompt and one seed per item**, as in all runs.

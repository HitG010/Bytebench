# T1 main run: identifiers on the Bolmo-1B set

Date: 13–14 October 2026. Kaggle kernel `hiteshfigureout/bytebench-main-t1`, code build `build-c81e9b4482fd`.
Design and predictions: `docs/preregistration.md` (frozen, git tag `prereg-t1`). The confirmatory script
(`scripts/confirmatory.py`) was committed before the results existed.

## Set-up and checks

| Item | Value |
|---|---|
| Models | `allenai/OLMo-2-0425-1B` (parent), `allenai/Bolmo-1B-Stage1`, `allenai/Bolmo-1B` (final); pinned revisions |
| Device | Kaggle, 2 × T4, float32, Triton kernels, batch size 1 |
| Primary run | Copy mode, items `t1-00100`–`t1-00999` (900 items), one rate per noise type: 6,665 records per model |
| Secondary run | Canonical mode, items `t1-00100`–`t1-00399` (300 items): 2,238 records per model |
| Data check | The SHA-256 of both data files on Kaggle is the same as the local build (`f65874cb…`, `970b674e…`) |
| Environment check | pip did not change torch (2.11.0+cu128). Both GPU workers exited with code 0. |
| Design check | `confirmatory.py`: revisions pinned, copy mode only, items 100–999, primary cells only: **OK** |
| Time | 4.2 hours (estimate in the preregistration: 3 hours) |

## 1. Clean accuracy (copy mode, 900 items)

| Model | Strict EM | tf_em | tf_stop | Gold bits per byte |
|---|---|---|---|---|
| Parent (OLMo-2 1B) | 0.963 | 0.969 | 0.704 | 0.014 |
| Stage 1 | 0.582 | 0.591 | 0.901 | 0.760 |
| Final (Bolmo-1B) | 0.923 | 0.932 | 0.986 | 0.083 |

The values are almost the same as in the pilot (0.96 / 0.56 / 0.92). Forced decoding (tf_em) agrees with generation for all three models.

## 2. Confirmatory tests

Strict EM, paired bootstrap over items (10,000 resamples), two-sided, Holm correction within each family at α = 0.05.
Items with several draws (homoglyph) are averaged per item. Full output: `results/main_t1/results/main/t1_identifiers/confirmatory.md` (not in git).

### Family A: DiD, final − parent (H1)

DiD > 0 means that the byte model loses less accuracy than the parent.

| Noise type | Rate | n | Parent clean → noisy | Final clean → noisy | DiD [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|
| antspeak | 1.0 | 900 | 0.963 → 0.752 | 0.923 → 0.834 | **+0.122** [+0.090, +0.154] | <0.0001 | H1a supported |
| random_case | 0.5 | 513 | 0.949 → 0.743 | 0.932 → 0.842 | **+0.117** [+0.078, +0.156] | <0.0001 | H1a supported |
| punct_insert (context) | 0.1 | 890 | 0.964 → 0.907 | 0.924 → 0.910 | **+0.044** [+0.021, +0.065] | <0.0001 | H1a supported |
| space_insert | 0.1 | 570 | 0.951 → 0.779 | 0.916 → 0.779 | +0.035 [+0.000, +0.070] | 0.166 | H1a not supported |
| zero_width | 0.1 | 588 | 0.956 → 0.813 | 0.923 → 0.793 | +0.012 [−0.027, +0.051] | 0.571 | H1a not supported |
| repeat | 0.1 | 613 | 0.956 → 0.912 | 0.917 → 0.755 | **−0.117** [−0.150, −0.086] | <0.0001 | H1b supported |
| drop | 0.1 | 615 | 0.959 → 0.959 | 0.925 → 0.940 | +0.015 [−0.005, +0.034] | 0.361 | H1c: no difference found |
| homoglyph | 0.2 | 401 | 0.945 → 0.784 | 0.925 → 0.840 | **+0.076** [+0.032, +0.122] | 0.002 | no prediction; significant |
| separator_swap | 1.0 | 297 | 0.960 → 0.875 | 0.929 → 0.923 | **+0.077** [+0.040, +0.118] | <0.0001 | no prediction; significant |
| space_delete | 1.0 | 108 | 0.981 → 0.981 | 0.898 → 0.963 | **+0.065** [+0.028, +0.111] | 0.0048 | no prediction; significant |

Note on drop: a non-significant test does not show equivalence. The 95% CI is inside ±0.05, but the preregistration did not set an equivalence margin.

Note on space_delete: the final model is *better* on the noisy form than on the clean form (0.898 → 0.963). These items are phone numbers (73) and vehicle numbers (35) that contain spaces. On the clean items, the final model drops the `+91 ` prefix in 7 of 108 items (for example `+91 98236 47283` → `98236 47283`). Without the spaces, it does not make this error.

### Family B: conditional retention, Stage 1 − parent (H2)

Only items that both models answer correctly when clean.

| Noise type | n | Difference [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|
| repeat | 320 | −0.584 [−0.637, −0.528] | <0.0001 | supported |
| homoglyph | 203 | −0.319 [−0.382, −0.259] | <0.0001 | supported |
| zero_width | 319 | −0.295 [−0.354, −0.235] | <0.0001 | supported |
| drop | 343 | −0.265 [−0.315, −0.219] | <0.0001 | supported |
| space_insert | 315 | −0.254 [−0.308, −0.197] | <0.0001 | supported |
| random_case | 283 | −0.205 [−0.258, −0.155] | <0.0001 | supported |
| separator_swap | 135 | −0.170 [−0.244, −0.096] | 0.0004 | supported |
| punct_insert | 516 | −0.132 [−0.163, −0.103] | <0.0001 | supported |
| antspeak | 521 | −0.115 [−0.148, −0.083] | <0.0001 | supported |
| space_delete | 23 | +0.000 [+0.000, +0.000] | 1 | not supported (no item changed) |

### Family C: conditional retention, final − Stage 1 (H3)

| Noise type | n | Difference [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|
| repeat | 315 | +0.492 [+0.435, +0.549] | <0.0001 | supported |
| homoglyph | 203 | +0.358 [+0.295, +0.424] | <0.0001 | supported |
| random_case | 283 | +0.307 [+0.254, +0.360] | <0.0001 | supported |
| space_insert | 309 | +0.269 [+0.214, +0.327] | <0.0001 | supported |
| zero_width | 317 | +0.268 [+0.205, +0.331] | <0.0001 | supported |
| drop | 337 | +0.264 [+0.217, +0.312] | <0.0001 | supported |
| separator_swap | 135 | +0.215 [+0.141, +0.289] | <0.0001 | supported |
| antspeak | 513 | +0.189 [+0.152, +0.228] | <0.0001 | supported |
| punct_insert | 509 | +0.155 [+0.124, +0.189] | <0.0001 | supported |
| space_delete | 23 | +0.000 [+0.000, +0.000] | 1 | not supported (no item changed) |

### Summary of the predictions

| ID | Result |
|---|---|
| H1a | **3 of 5 supported** (antspeak, random_case, punct_insert). Space_insert and zero_width: positive estimates, not significant. |
| H1b | **Supported.** The byte model loses more accuracy when characters are repeated. |
| H1c | No difference found for drop. |
| H2 | **Supported for 9 of 10 noise types.** Space_delete cannot show a difference (23 items, all kept by both models). |
| H3 | **Supported for 9 of 10 noise types.** Same exception. |
| Not predicted | Homoglyph, separator_swap and space_delete: significant DiD in favour of the byte model. For space_delete, the cause is the final model's errors on the clean items, not robustness (section 3.6). |

**Main result.** Under most noise types, the byte model (Bolmo-1B) keeps exact-copy accuracy better than its subword parent. The effect depends on the noise type: it is largest for spaced-out characters (antspeak) and mixed case, and it is reversed for repeated characters. The byte interface alone (Stage 1) makes copying much less robust. The Stage-2 training gives the robustness back, and for most noise types gives more than the parent has.

The pilot pattern replicated on 900 new items. Only space_insert became smaller (pilot +0.14 on 59 items; main +0.035 on 570 items).

## 3. Secondary analyses (not confirmatory)

The p-values in this section are not corrected for multiple tests, unless stated. `scripts/analyze.py` applies Holm over all 30 comparisons; those values are also secondary.

### 3.1 Other metrics: DiD, final − parent

| Noise type | Strict EM | Normalized EM | Contains (span-tolerant) |
|---|---|---|---|
| antspeak | +0.122 | +0.121 | +0.070 |
| random_case | +0.117 | **+0.023** (p 0.13) | +0.115 |
| punct_insert | +0.044 | +0.044 | **+0.002** (p 0.84) |
| space_insert | +0.035 | +0.035 | +0.037 |
| zero_width | +0.012 | −0.015 | +0.026 |
| repeat | −0.117 | −0.124 | −0.116 |
| drop | +0.015 | +0.015 | +0.024 |
| homoglyph | +0.076 | +0.076 | +0.084 |
| separator_swap | +0.077 | +0.077 | +0.081 |
| space_delete | +0.065 | +0.065 | +0.028 |

Two results change with the metric. They show *where* the advantage comes from:

- **random_case:** normalized EM ignores case. With it, the advantage almost goes away. Thus the parent finds the correct ID but changes its case. The byte model keeps the exact case.
- **punct_insert** (noise in the context, not in the ID): with the span-tolerant metric, the advantage goes away. Thus the parent does not copy the ID incorrectly. It copies extra words after the ID (span errors).

### 3.2 Gold scoring (no generation)

Change in gold bits per byte from the clean to the noisy form, per item. "Difference" = parent increase − final increase (> 0: the byte model is less affected). 95% bootstrap CI.

| Noise type | n | Parent | Final | Difference [95% CI] |
|---|---|---|---|---|
| antspeak | 900 | +0.051 | −0.017 | +0.068 [+0.043, +0.096] |
| space_insert | 570 | +0.068 | +0.024 | +0.044 [+0.020, +0.074] |
| space_delete | 108 | +0.004 | −0.029 | +0.033 [+0.002, +0.074] |
| random_case | 513 | +0.072 | +0.051 | +0.021 [+0.006, +0.034] |
| separator_swap | 297 | +0.021 | +0.000 | +0.020 [+0.008, +0.036] |
| punct_insert | 890 | +0.012 | −0.006 | +0.018 [−0.007, +0.046] |
| drop | 615 | +0.005 | +0.009 | −0.004 [−0.033, +0.015] |
| zero_width | 588 | +0.046 | +0.056 | −0.010 [−0.033, +0.013] |
| homoglyph | 401 | +0.065 | +0.085 | −0.020 [−0.053, +0.008] |
| repeat | 613 | +0.016 | +0.088 | −0.073 [−0.100, −0.046] |

The gold scores agree with the EM results for antspeak, random_case, separator_swap, space_delete and repeat. Space_insert is clearer here than with EM. For homoglyph the two measures do not agree: the byte model gives the gold a lower probability, but greedy decoding still selects it more often than the parent does.

### 3.3 Failure types

Wrong answers only, copy mode. Full table: `failures.csv`; samples: `failure_examples.csv`.

- **The parent normalizes.** It changes Cyrillic homoglyphs to Latin letters (63 of 151 homoglyph errors, for example `МH-02-FB-8373` → `MH-02-FB-8373`). It removes zero-width characters (52 of 110 errors). It changes case (80 of 132 random_case errors are case-only or normalization errors). In copy mode these answers are wrong.
- **The parent overruns more.** Antspeak: 103 overruns against 58 for the final model. Punct_insert: 64 span errors (overrun or extra words) against 28.
- **The byte model miscounts repeated characters.** Of 150 repeat errors: 57 have the correct characters but the wrong number of repetitions (for example `IDIIIIBBBB…` → `IDIIIBBBBBB…`). 19 go into a loop (`…53000000000…` until the output budget stops them). The parent makes no loops.
- **The byte model drops a prefix** in some items (for example `OD…` → `D…`).
- **No pipeline errors** were found in the examined samples.

### 3.4 Canonical mode (RQ2): floor effect

In canonical mode the gold is the clean form of the ID. All models are at or near zero for all noise types that change the ID:

| Noise type | n | Parent | Stage 1 | Final |
|---|---|---|---|---|
| clean | 300 | 0.960 | 0.627 | 0.953 |
| punct_insert (ID not changed) | 294 | 0.925 | 0.582 | 0.939 |
| homoglyph | 233 | 0.150 | 0.116 | 0.013 |
| zero_width | 185 | 0.092 | 0.054 | 0.092 |
| random_case | 169 | 0.083 | 0.077 | 0.030 |
| space_insert | 206 | 0.073 | 0.063 | 0.044 |
| separator_swap | 105 | 0.038 | 0.038 | 0.010 |
| antspeak | 300 | 0.010 | 0.010 | 0.000 |
| repeat, drop, space_delete | 203, 206, 37 | 0.000 | 0.000–0.025 | 0.000–0.005 |

- **Cause:** the models copy the noisy ID. The answer is the noisy ID in 85% of the noisy items for the final model, 79% for the parent and 38% for Stage 1. The prompt shows only clean shots, so no shot shows how to change a noisy ID into its clean form. A 1B base model does not do this from the instruction alone.
- Where the models normalize at all, the parent does it more often (homoglyph 0.150 against 0.013, DiD −0.174; random_case DiD −0.095). This agrees with the direction of P2: the byte model's faithful copying is a disadvantage when the task needs a normalized answer. But the floor effect makes this result weak.
- **Conclusion:** this design cannot answer RQ2. A new canonical design needs shots with noisy text and clean answers. It needs a new preregistration.

### 3.5 Input size and time

Input length on noisy items, relative to the same items when clean (context only):

| Noise type | Bytes | Parent tokens |
|---|---|---|
| antspeak | ×1.18 | **×1.73** |
| punct_insert | ×1.08 | **×1.32** |
| zero_width | ×1.11 | ×1.14 |
| space_insert | ×1.05 | ×1.12 |
| repeat | ×1.08 | ×1.09 |
| homoglyph | ×0.99 | ×1.08 |
| separator_swap | ×1.05 | ×1.08 |
| random_case | ×1.00 | ×1.04 |

Noise makes subword inputs longer, and by more than the byte count (P5). A clean context has 3.05 bytes per parent token.

Time per 100 prompt bytes on the T4 (batch size 1, generation included): parent 74 ms and final 115 ms on clean items (×1.56). On antspeak items: 148 ms and 182 ms (×1.23). These values are only approximate. Phase 4 measures prefill and decode separately on an Ampere GPU, and also counts Bolmo patches.

### 3.6 DiD against conditional retention (parent and final)

The final model has a lower clean accuracy than the parent (0.923 against 0.963). A DiD can therefore come partly from the clean items. Conditional retention uses only the items that both models answer correctly when clean, so this effect cannot occur.

| Noise type | n | Parent | Final | Difference [95% CI] | DiD (section 2) |
|---|---|---|---|---|---|
| random_case | 463 | 0.786 | 0.892 | +0.106 [+0.071, +0.143] | +0.117 |
| antspeak | 811 | 0.781 | 0.877 | +0.096 [+0.068, +0.126] | +0.122 |
| homoglyph | 358 | 0.826 | 0.897 | +0.071 [+0.028, +0.114] | +0.076 |
| separator_swap | 270 | 0.915 | 0.974 | +0.059 [+0.030, +0.093] | +0.077 |
| punct_insert | 803 | 0.939 | 0.966 | +0.027 [+0.009, +0.046] | +0.044 |
| space_insert | 505 | 0.828 | 0.832 | +0.004 [−0.028, +0.036] | +0.035 |
| space_delete | 96 | 1.000 | 1.000 | +0.000 | +0.065 |
| drop | 551 | 0.993 | 0.985 | −0.007 [−0.018, +0.002] | +0.015 |
| zero_width | 525 | 0.846 | 0.827 | −0.019 [−0.053, +0.015] | +0.012 |
| repeat | 545 | 0.949 | 0.820 | −0.128 [−0.160, −0.099] | −0.117 |

- Both measures agree for random_case, antspeak, homoglyph, separator_swap, punct_insert and repeat.
- **Space_delete and space_insert:** the DiD comes from the clean items, where the final model makes more errors. On the items that both models know, the robustness is the same. The space_delete DiD in section 2 is therefore not a robustness effect.

**Repeat and run length.** In the repeat cell, the final model's strict EM decreases as the longest run of one character in the gold gets longer: 0.85 (run of 2), 0.79 (3), 0.70 (4), 0.22 (6 or more, n = 9). The parent stays at 0.88–1.00. The byte model must count identical bytes. The subword tokenizer often merges a run into one token. The mechanism is analysed in `docs/repeat_mechanism.md`: the count errors occur mostly where Bolmo's patches do not follow the parent's tokens.

## 4. Limitations

- One model set (1B) and one synthetic task (identifiers).
- **Training confound.** The Stage-2 training of the final model includes 75M tokens of English character-level (CUTE-style) tasks. The parent did not get this training. The Nature paper has a subword control with the same training data (Olmo 3 CT), but it is not released, and there is none for 1B. Thus the final − parent DiD shows the effect of "byte interface + Stage-2 data", not of bytes alone. The Stage-1 comparison shows that the byte interface alone does not give robustness.
- Stage 1 has a clean EM of 0.58. Its retention values use the items that it answers correctly (n 135–521), which can be easier items.
- Space_delete has 108 items, and only 23 for the retention tests.
- Canonical mode is at the floor (section 3.4).

## 5. Next steps

- Phase 2: T2 Devanagari (MASSIVE hi-IN) on the 1B set.
- Phase 3: the Bwen-8B set (rented GPU). This also tests if the result holds at 8B and for the Qwen tokenizer.
- A new canonical-mode design with noisy shots (new preregistration).
- Phase 4: cost and latency, with patch counts.

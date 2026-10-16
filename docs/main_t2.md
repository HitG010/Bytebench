# T2 main run: Devanagari spans on the Bolmo-1B set

Date: 16 October 2026. Kaggle kernel `devyashb/bytebench-t2-main`, code build `build-16d04571e7c2`.
Design and predictions: `docs/preregistration_t2.md` (frozen, git tag `prereg-t2`). The confirmatory script
(`scripts/confirmatory_t2.py`) was committed before the results existed.

## Set-up and checks

| Item | Value |
|---|---|
| Models | `allenai/OLMo-2-0425-1B` (parent), `allenai/Bolmo-1B-Stage1`, `allenai/Bolmo-1B` (final); pinned revisions |
| Device | Kaggle, 2 × T4, float32, batch size 1 |
| Task | MASSIVE 1.1 hi-IN slot spans, items `t2-00100`–`t2-00999` (900 items), copy mode, 4 clean shots. The span and the shot answers are shown in square brackets (pilot 3, `docs/pilot_t2.md`). 3,038 records per model. |
| Data check | The kernel downloaded the official MASSIVE archive and checked its SHA-256. The SHA-256 of both data files on Kaggle is the same as the local build (`9a0c1377…5c07`, `47d2b892…e1e2`). |
| Run check | Both GPU workers exited with code 0. |
| Design check | `confirmatory_t2.py`: revisions pinned, copy mode with clean shots only, items 100–999, the six preregistered noise cells, the same number of records per model: **OK** |
| Time | 3.45 hours (estimate in the preregistration: 2.5 hours) |
| Results | `results/t2_main/t2_devanagari/` (not in git) |

## 1. Clean accuracy (900 items)

| Model | Strict EM | tf_em | Gold bits per byte |
|---|---|---|---|
| Parent (OLMo-2 1B) | 0.894 | 0.874 | 0.045 |
| Stage 1 | 0.818 | 0.819 | 0.096 |
| Final (Bolmo-1B) | 0.858 | 0.861 | 0.085 |

The values are near the pilot values (0.92 / 0.88 / 0.87). Forced decoding (tf_em) agrees with generation on 98% (parent) and more than 99% (byte models) of the clean records.

The parent's tf_stop is 0.000. This is not a model result: the OLMo-2 tokenizer has one token for `]\n`, so the separate newline token after `]` that the scorer tests is not the parent's normal next token. Generation is not affected, because the prediction is cut at `]`.

## 2. Confirmatory tests

Strict EM, paired bootstrap over items (10,000 resamples), two-sided, Holm correction within each family at α = 0.05.
Full output: `results/t2_main/t2_devanagari/confirmatory.md`.

### Family A: DiD, final − parent (H1)

DiD > 0 means that the byte model loses less accuracy than the parent.

| Noise type | Rate | n | Parent clean → noisy | Final clean → noisy | DiD [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|
| zero_width | 0.1 | 531 | 0.906 → 0.578 | 0.853 → 0.576 | +0.051 [+0.000, +0.100] | 0.157 | H1 not supported |
| joiner_insert | 1.0 | 368 | 0.910 → 0.734 | 0.848 → 0.764 | **+0.092** [+0.046, +0.139] | <0.0001 | no prediction; significant |
| vowel_split | 1.0 | 233 | 0.893 → 0.863 | 0.854 → 0.845 | +0.021 [−0.017, +0.060] | 0.646 | no prediction |
| nukta_precompose | 1.0 | 119 | 0.866 → 0.866 | 0.866 → 0.563 | **−0.303** [−0.412, −0.193] | <0.0001 | no prediction; significant |
| nukta_decompose | 1.0 | 78 | 0.833 → 0.846 | 0.603 → 0.821 | +0.205 [+0.051, +0.359] | 0.055 | no prediction |
| punct_insert (context) | 0.1 | 809 | 0.888 → 0.778 | 0.853 → 0.727 | −0.016 [−0.048, +0.016] | 0.646 | no prediction |

- **zero_width:** on the noisy items, the two models have the same accuracy (0.578 and 0.576). The DiD comes from the clean items, where the parent is better.
- **nukta_decompose:** the final model is *better* on the noisy form than on the clean form (0.603 → 0.821). The clean form of these items has precomposed nukta letters, and the byte model makes many errors on these letters (section 3.4). Thus this DiD is not a robustness effect.

### Family B: conditional retention, Stage 1 − parent (H2)

Only items that both models answer correctly when clean.

| Noise type | n | Difference [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|
| nukta_precompose | 90 | −0.500 [−0.600, −0.400] | <0.0001 | supported |
| zero_width | 421 | −0.252 [−0.304, −0.202] | <0.0001 | supported |
| joiner_insert | 299 | −0.247 [−0.301, −0.194] | <0.0001 | supported |
| vowel_split | 186 | +0.000 [−0.032, +0.032] | 1 | not supported |
| nukta_decompose | 38 | −0.026 [−0.132, +0.079] | 1 | no prediction |
| punct_insert | 626 | −0.026 [−0.054, +0.003] | 0.266 | no prediction |

### Family C: conditional retention, final − Stage 1 (H3)

| Noise type | n | Difference [95% CI] | p (Holm) | Verdict |
|---|---|---|---|---|
| joiner_insert | 281 | +0.331 [+0.274, +0.388] | <0.0001 | supported |
| zero_width | 394 | +0.274 [+0.221, +0.327] | <0.0001 | supported |
| vowel_split | 176 | +0.006 [−0.028, +0.040] | 1 | not supported |
| nukta_precompose | 83 | **+0.120** [+0.060, +0.193] | <0.0001 | no prediction; significant |
| nukta_decompose | 36 | +0.056 [−0.083, +0.194] | 1 | no prediction |
| punct_insert | 598 | −0.005 [−0.038, +0.030] | 1 | no prediction |

Stage 1 clean → noisy, for reference: zero_width 0.815 → 0.322, joiner_insert 0.837 → 0.470, vowel_split 0.820 → 0.841, nukta_precompose 0.782 → 0.403, nukta_decompose 0.513 → 0.808, punct_insert 0.808 → 0.698.

### Summary of the predictions

| ID | Result |
|---|---|
| H1 | **Not supported.** zero_width DiD +0.051 [+0.000, +0.100], Holm p 0.157. The pilot estimate (+0.145 on 62 items) became smaller on 531 items. |
| H2 | **Supported for 3 of 4** (zero_width, joiner_insert, nukta_precompose). vowel_split has no effect on any model. |
| H3 | **Supported for 2 of 3** (zero_width, joiner_insert). vowel_split: no effect. |
| Not predicted | joiner_insert: DiD +0.092 in favour of the byte model. nukta_precompose: DiD −0.303 against the byte model; the Stage-2 training gives back only a part of the Stage-1 loss (+0.120 against −0.500). |

**Main result.** In Devanagari, Bolmo-1B is not more robust than its subword parent in general. The result depends on the noise type:

- For inserted invisible characters, the byte model is the same as the parent (zero_width) or a little better (ZWJ/ZWNJ in conjuncts, +0.092).
- For precomposed nukta letters (U+0958–U+095F), the byte model is much worse (−0.303). It drops the vowel sign or virama before the letter (section 3.4). This error also occurs in clean text that has these letters.
- Independent vowels written as अ + vowel sign (vowel_split) and punctuation in the context have no effect on the difference.

The Stage-1 and Stage-2 pattern of T1 replicates for the invisible characters: the byte interface alone makes copying much less robust (−0.25), and the Stage-2 training gives the robustness back (+0.27 to +0.33).

## 3. Secondary analyses (not confirmatory)

The p-values in this section are not corrected for multiple tests. `scripts/analyze.py` applies Holm over all 18 comparisons (`comparisons.csv`); those values are also secondary.

### 3.1 Other metrics: DiD, final − parent

| Noise type | Strict EM | Normalized EM | Contains (span-tolerant) |
|---|---|---|---|
| zero_width | +0.051 | **+0.049** (p 0.005) | +0.021 (p 0.43) |
| joiner_insert | +0.092 | +0.043 (p 0.011) | +0.092 |
| vowel_split | +0.021 | +0.021 | +0.017 |
| nukta_precompose | −0.303 | −0.303 | −0.336 |
| nukta_decompose | +0.205 | +0.218 | +0.192 |
| punct_insert | −0.016 | −0.016 | +0.023 (p 0.079) |

- Normalized EM applies NFKC and removes invisible characters. Thus it does not count an answer as wrong when the model removes the inserted characters.
- **zero_width:** with normalized EM, the conditional retention is also better for the final model (0.953 against 0.910, +0.043 [+0.009, +0.076]). Both models remove the invisible characters equally often (section 3.3). But the parent changes the visible characters more often.
- **joiner_insert:** approximately half of the strict advantage comes from the joiners themselves: the parent removes them more often.
- **nukta_precompose:** normalized EM does not change the result. NFKC makes the two nukta forms equal, so the byte model's errors are not the other nukta form. They are missing characters (section 3.4).

### 3.2 Gold scoring (no generation)

Change in gold bits per byte from the clean to the noisy form, per item. "Parent − final" > 0: the byte model is less affected. 95% bootstrap CI.

| Noise type | n | Parent | Stage 1 | Final | Parent − final [95% CI] |
|---|---|---|---|---|---|
| zero_width | 531 | +0.039 | +0.077 | +0.035 | +0.004 [−0.007, +0.014] |
| joiner_insert | 368 | +0.016 | +0.163 | +0.006 | +0.010 [−0.014, +0.037] |
| vowel_split | 233 | +0.003 | −0.024 | −0.019 | +0.022 [+0.001, +0.051] |
| nukta_precompose | 119 | +0.012 | **+0.472** | **+0.249** | −0.237 [−0.333, −0.149] |
| nukta_decompose | 78 | −0.011 | −0.341 | −0.187 | +0.176 [+0.074, +0.290] |
| punct_insert | 809 | +0.020 | +0.045 | +0.056 | −0.036 [−0.051, −0.021] |

- The gold scores agree with the EM results for both nukta types: the byte models give a precomposed nukta letter a low probability, the parent does not.
- For zero_width and joiner_insert, the parent and the final model have almost the same increase. Stage 1 has a much larger increase.
- punct_insert: the gold scores of the final model are more affected than those of the parent (−0.036), but the EM DiD is not significant.

### 3.3 Failure types

Wrong answers only. Full table: `failures.csv`; samples: `failure_examples.csv`.

- **Format.** The parent does not start its answer with `[` in 200 of 3,038 answers (49 of its 95 clean errors; 92 in punct_insert). In the examined answers, it copies the text from its start. The gold is in the answer in 80 of the 200. Stage 1: 133 answers. Final model: 3 answers. Thus the final model follows the bracket format almost always.
- **Invisible characters are removed.** Errors that are exactly the clean form (all inserted characters removed): zero_width — parent 102 of 224, Stage 1 180 of 360, final 105 of 225; joiner_insert — parent 23 of 98, Stage 1 38 of 195, final 8 of 87. In T1, the parent removed zero-width characters more often than the final model (52 of 110 errors against 42 of 122). In T2, the two models remove them equally often.
- **Missing characters before precomposed nukta letters** (byte models only): section 3.4.
- **Overrun with punct_insert.** The final model more often puts the closing bracket too late, or not at all, and copies more words of the text (54 against 14 for the parent).
- **Broken characters (U+FFFD).** Parent 81, Stage 1 25, final 5 raw outputs. All are at the end of the raw output, where the output budget cut a multi-byte character. They are not in a scored prediction, except for 4 final-model answers without a closing bracket, which are wrong in any case.

### 3.4 Precomposed nukta letters (exploratory, not planned)

This analysis was not in the preregistration. It explains the two nukta results in section 2.

Unicode has two forms for the nukta letters (क़ ख़ ग़ ज़ ड़ ढ़ फ़ य़): a precomposed letter (U+0958–U+095F) and the base letter + NUKTA (U+093C). NFC changes the precomposed letters into the two-character form. MASSIVE hi-IN has both forms (611 utterances with precomposed letters, 1,216 with the two-character form).

**Clean accuracy, by gold form (900 clean items):**

| Model | Gold has a precomposed letter (n = 78) | Other items (n = 822) |
|---|---|---|
| Parent | 0.833 | 0.900 |
| Stage 1 | 0.513 | 0.847 |
| Final | 0.603 | 0.882 |

**The error.** The byte models drop the character directly before the precomposed letter:

| Gold | Byte-model answer | Dropped |
|---|---|---|
| साफ़ | सफ़ | vowel sign AA (ा) |
| साढ़े नौ बजे | सढ़े नौ बजे | vowel sign AA |
| डॉल्फ़िन | डॉलफ़िन | virama (्) |
| पिज़्ज़ा | पज़ज़ा | vowel sign I (ि) and virama |

| Model | nukta_precompose errors with this pattern | Clean errors on items with precomposed letters, with this pattern |
|---|---|---|
| Parent | 1 of 16 | 1 of 13 |
| Stage 1 | 44 of 71 | 23 of 38 |
| Final | 40 of 52 | 21 of 31 |

- Dropped characters (Stage 1 and final, all cells): vowel sign AA 91, vowel sign I 56, virama 52, vowel sign E 24, space 6, vowel sign AU 3, zero-width space 1. The dropped character is never a letter. (In the gold strings, 134 of the 206 characters before a precomposed letter are combining marks.)
- The OLMo-2 tokenizer has no token for these letters: it splits each into two byte tokens (`E0 A5` + the last byte). The parent copies them correctly in spite of this (0.866 on the noisy items).
- The nukta_decompose DiD (+0.205) is the same effect seen from the other side: the two-character form removes the problem for the final model (0.603 → 0.821).
- The cause is not known. A patch-boundary analysis as in `docs/repeat_mechanism.md` can examine it.
- **Practical note:** NFC normalization of the input changes the precomposed letters into the two-character form, so this error cannot occur after NFC. (Not tested here: in copy mode NFC changes the answer.) The Bwen-8B set applies NFC in its tokenizer (`results/t2_tokenizers.json`), so this error cannot occur there.

### 3.5 Input size and time

Input length on noisy items, relative to the same items when clean (context only):

| Noise type | Bytes | Parent tokens |
|---|---|---|
| punct_insert | ×1.031 | ×1.083 |
| joiner_insert | ×1.038 | ×1.070 |
| zero_width | ×1.050 | ×1.048 |
| nukta_decompose | ×1.031 | ×1.046 |
| vowel_split | ×1.034 | ×1.021 |
| nukta_precompose | ×0.969 | ×0.957 |

- The changes are smaller than in T1 (for example antspeak ×1.73 tokens), because the noise changes only a short span.
- A clean context has 2.56 bytes per parent token (T1: 3.05). Thus Devanagari already costs the subword model more tokens per byte.
- Time per prompt on the T4 (generation and gold scoring): parent 1.17 s, Stage 1 2.17 s, final 1.35 s. Per 100 prompt bytes on clean items: 123, 229 and 150 ms (final / parent ×1.22; T1: ×1.56). A T2 prompt has 875 bytes on average. These values are only approximate (Phase 4).

### 3.6 DiD against conditional retention (parent and final)

| Noise type | n | Parent | Final | Difference [95% CI] | DiD (section 2) |
|---|---|---|---|---|---|
| joiner_insert | 292 | 0.784 | 0.870 | +0.086 [+0.038, +0.134] | +0.092 |
| zero_width | 422 | 0.611 | 0.649 | +0.038 [−0.017, +0.092] | +0.051 |
| vowel_split | 187 | 0.968 | 0.979 | +0.011 [−0.021, +0.043] | +0.021 |
| nukta_decompose | 39 | 0.872 | 0.897 | +0.026 [−0.103, +0.154] | +0.205 |
| punct_insert | 635 | 0.863 | 0.844 | −0.019 [−0.052, +0.014] | −0.016 |
| nukta_precompose | 91 | 0.945 | 0.604 | −0.341 [−0.451, −0.231] | −0.303 |

- Both measures agree for joiner_insert, nukta_precompose, vowel_split and punct_insert.
- **nukta_decompose:** the DiD comes from the clean items (as space_delete in T1). On the items that both models know, the robustness is the same.

### 3.7 RQ4: T2 against T1 (descriptive)

The two tasks use different formats (T2 marks the span with brackets), so this comparison is not a test.

| Comparison | Noise type | T1 (identifiers) | T2 (Devanagari) |
|---|---|---|---|
| Final − parent DiD | zero_width 0.1 | +0.012 [−0.027, +0.051] | +0.051 [+0.000, +0.100] |
| Final − parent DiD | punct_insert 0.1 (control) | +0.044 [+0.021, +0.065] | −0.016 [−0.048, +0.016] |
| Stage 1 − parent retention | zero_width 0.1 | −0.295 | −0.252 |
| Final − Stage 1 retention | zero_width 0.1 | +0.268 | +0.274 |
| Stage 1 − parent retention | punct_insert 0.1 | −0.132 | −0.026 |
| Final − Stage 1 retention | punct_insert 0.1 | +0.155 | −0.005 |

- **zero_width:** a small effect in both tasks, with overlapping CIs. The Stage-1 loss and the Stage-2 gain have almost the same size in both tasks.
- **punct_insert:** the T1 advantage came from span errors of the parent (section 3.1 of `docs/main_t1.md`). In T2 the brackets show the span, and the effect is not there.
- P4 says that the effect is smallest for Devanagari. The data agree with this: across the T2 noise types, the final − parent effect is near zero or negative, and the only large T2 effect (nukta_precompose) is against the byte model. But the formats are different, so this is descriptive only.

## 4. Limitations

- One model set (1B). The final − parent DiD shows the effect of "byte interface + Stage-2 data", not of bytes alone (training confound, as in T1).
- The item set oversamples spans with nukta letters and independent vowels. The results are for this item set, not for a random sample of MASSIVE.
- The results are for the bracket format. Without the brackets, all three models failed to find the span boundaries (pilot 1).
- The nukta cells are small (119 and 78 items; 36–91 items for the retention tests).
- Section 3.4 is exploratory: the analysis was planned after the results were seen.
- The parent's tf_stop is not meaningful in this format (section 1).

## 5. Next steps

- Phase 3: the Bwen-8B set (rented GPU). Its tokenizers apply NFC, so the two nukta noise types are invisible there; their effect must be 0.
- Optional: a patch-boundary analysis of the precomposed-nukta error (as in `docs/repeat_mechanism.md`).
- T3 Hinglish, Phase 4 (cost and latency).

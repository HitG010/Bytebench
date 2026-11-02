# Exploratory analyses before submission

Date: 2 November 2026. Command: `python scripts/exploratory.py` (about 20 seconds; full tables with
intervals: `results/exploratory/exploratory.md` and `exploratory.json`, not in git). Paper table:
`paper/tables/exploratory_t1.tex`, `exploratory_t2.tex` (`python scripts/make_figures.py`).

**These analyses are not preregistered.** We planned them on 2 November 2026, after a pre-submission
review (reviewer, methodology, literature and reproducibility critiques), with all results known.
They use the records of the preregistered runs and the same bootstrap (10,000 resamples, seed 0;
forcing: 2,000, as in `scripts/analyze_forcing.py`). 1B: strict EM; 8B: NFC EM.

Check: for every confirmatory cell, the per-item values of the script give the confirmatory estimate,
interval and n exactly (1B T1, 1B T2, 8B T1, 8B T2).

## 1. Conditional retention favours the more reliable model

Conditional retention keeps the items that both models answer correctly when clean. For the less
reliable model, more of these items were correct by chance, so its retention is lower after any
change of the prompt. The context control `punct_insert` shows this: it leaves the identifier
unchanged, but at 1B Stage 1 − parent retention is −0.132 and final − Stage 1 is +0.155 (both
Holm p < 0.0001 in the confirmatory tests).

Adjustment: per item, the retention difference under a noise type minus the retention difference
under `punct_insert` (items that both models answer correctly when clean and that have both draws).
Holm within the family. `space_delete` is left out: no retained item changed.

**1B T1** (Holm p in brackets):

| Noise type | B: Stage 1 − parent, raw → adjusted | C: final − Stage 1, raw → adjusted |
|---|---|---|
| antspeak | −0.112 → +0.019 (0.66) | +0.187 → +0.031 (0.39) |
| drop | −0.264 → **−0.117** (0.0008) | +0.262 → **+0.092** (0.013) |
| homoglyph | −0.316 → **−0.177** (<0.0001) | +0.358 → **+0.176** (<0.0001) |
| random_case | −0.206 → −0.074 (0.11) | +0.307 → **+0.134** (0.0012) |
| repeat | −0.588 → **−0.453** (<0.0001) | +0.494 → **+0.334** (<0.0001) |
| separator_swap | −0.170 → +0.052 (0.66) | +0.215 → −0.030 (0.61) |
| space_insert | −0.251 → **−0.138** (<0.0001) | +0.261 → **+0.121** (0.005) |
| zero_width | −0.299 → **−0.154** (<0.0001) | +0.268 → **+0.104** (0.022) |

- The Stage-1 deficit remains for five of eight noise types and the Stage-2 gain for six.
- antspeak and separator_swap: the raw B and C effects are about the size of the control effect.
- **1B T2 and 8B:** the control's own retention difference is between −0.026 and +0.004, so the
  B and C results there change little. 1B T2: B joiner_insert, nukta_precompose and zero_width
  remain; C joiner_insert, nukta_precompose and zero_width remain.

## 2. Same-item decomposition

On the items that all three models answer correctly when clean, final − parent = (Stage 1 − parent)
+ (final − Stage 1) exactly. The confirmatory A (DiD over all items) and B, C (retention on
different subsets) do not add up.

| Cell | n | A | B | C |
|---|---|---|---|---|
| 1B antspeak | 511 | +0.076 [+0.043, +0.110] | −0.114 | +0.190 |
| 1B random_case | 281 | +0.096 [+0.053, +0.142] | −0.206 | +0.302 |
| 1B separator_swap | 135 | +0.044 [+0.015, +0.081] | −0.170 | +0.215 |
| 1B homoglyph | 201 | +0.039 [−0.012, +0.090] | −0.313 | +0.352 |
| 1B repeat | 313 | −0.089 [−0.121, −0.061] | −0.581 | +0.492 |
| 8B zero_width | 476 | +0.252 [+0.210, +0.296] | +0.095 | +0.158 |
| 8B antspeak | 726 | −0.030 [−0.054, −0.008] | −0.070 | +0.040 |
| 8B homoglyph | 269 | −0.086 [−0.136, −0.033] | −0.257 | +0.172 |

On the items that all models get right when clean, the 8B byte model is less faithful than its
parent under antspeak and homoglyph (the DiDs over all items were not significant).

## 3. Cluster bootstrap

Clusters: T1, the carrier template (37 templates; each template belongs to one identifier type). T2,
the first word of the clean span that the noise changed (the spans are unique, but one word, for
example पिज़्ज़ा, occurs in many spans). Holm within each family.

Verdicts that change (item → cluster Holm p):

| Run | Family | Noise type | Item | Cluster |
|---|---|---|---|---|
| 1B T1 | A | homoglyph | 0.002 | 0.072 |
| 1B T1 | A | space_delete | 0.0048 | 0.60 |
| 8B T1 | B | antspeak | <0.0001 | 0.11 |
| 8B T1 | B | space_insert | 0.0078 | 0.11 |
| 8B T1 | C | antspeak | 0.016 | 0.39 |
| 8B T1 | C | separator_swap | 0.009 | 0.052 |
| 8B T2 | A | joiner_insert | 0.017 | 1 (DiD −0.035 [−0.101, +0.009]) |

All other verdicts stay, among them 1B A antspeak, random_case, separator_swap, punct_insert and
repeat; 8B A random_case, repeat and zero_width; 1B T2 A joiner_insert and nukta_precompose.

## 4. Shot design (1B, copy mode, final − parent DiD)

The T1 main run has four clean shots. The copy mode of the canonical v2 run has two shots that show
the test item's noise type (other items: `t1-01000`–`t1-01899`). The comparison is across items, so
it is only indicative.

| Noise type | Clean shots: DiD | Parent noisy EM | Noisy shots: DiD | Parent noisy EM |
|---|---|---|---|---|
| homoglyph | +0.076 [+0.032, +0.122] | 0.784 | +0.046 [+0.011, +0.083] | 0.844 |
| random_case | +0.117 [+0.078, +0.156] | 0.743 | +0.026 [−0.002, +0.053] | 0.902 |
| separator_swap | +0.077 [+0.040, +0.118] | 0.875 | +0.022 [−0.006, +0.051] | 0.936 |
| space_delete | +0.065 [+0.028, +0.111] | 0.981 | +0.078 [+0.020, +0.137] | 0.961 |
| space_insert | +0.035 [+0.000, +0.070] | 0.779 | +0.038 [+0.003, +0.072] | 0.818 |
| zero_width | +0.012 [−0.027, +0.051] | 0.813 | +0.024 [+0.002, +0.048] | 0.916 |
| punct_insert | +0.044 [+0.021, +0.065] | 0.907 | +0.011 [−0.007, +0.029] | 0.958 |

With noisy shots the parent copies the noise more often, and the random_case, separator_swap and
punct_insert advantages are not significant. antspeak has no noisy-shot run.

## 5. Room for a byte advantage at 8B

Largest possible final − parent DiD = parent loss + (1 − final clean EM):
punct_insert 0.007, drop 0.005, separator_swap 0.020, repeat 0.024, random_case 0.039,
space_delete 0.000, homoglyph 0.103, antspeak 0.411, space_insert 0.477, zero_width 0.480;
T2 joiner_insert 0.024, zero_width 0.045, vowel_split 0.004, punct_insert 0.006.
Of the six predicted 8B advantages, only antspeak and homoglyph left room for more than 0.04.

## 6. Gold bits per byte

The values are the same as in `docs/main_t1.md`, `docs/main_t2.md` and `docs/main_8b.md` (section
"Gold scoring"). At 8B, the noise raises the final model's gold cost more than the parent's under
antspeak (−0.123) and zero_width (−0.021 [−0.046, +0.000]), although the EM DiDs are −0.020 and
+0.241: EM depends on what greedy decoding selects.

## 7. Repeat forcing: interaction

Divergent runs (Bolmo's own input patching differs from the parent's tokens), count errors:
both − input only − output only + own.

| Model | Runs | Count errors | Any error at the run |
|---|---|---|---|
| final | 228 | −0.136 [−0.217, −0.052] | −0.197 [−0.279, −0.121] |
| Stage 1 | 283 | +0.032 [−0.021, +0.089] | −0.004 [−0.058, +0.054] |

The final model's value is the one in the paper (before, it had no script).

## 8. DiD by identifier type (T1, family A)

The effects differ strongly between identifier types. 1B antspeak: UPI ID +0.40, order ID +0.29,
tracking number +0.17, phone number −0.03, model number −0.02. 1B repeat: order ID −0.35, UPI ID
−0.27. 8B random_case: IFSC code −0.25, all other types between −0.04 and +0.02. 8B zero_width:
IFSC +0.46, order ID +0.40, model number −0.07.

## 9. 1B T2 with NFC EM

Family A with NFC EM instead of strict EM: the same verdicts, except nukta_decompose, +0.218
[+0.064, +0.359], Holm p 0.029 (strict EM: +0.205, Holm p 0.055).

## What changed in the paper

- RQ1: the advantages are described as fidelity; the shot design, the template clusters and the
  identifier types qualify them.
- RQ2: "smaller", not "reversed".
- RQ3: the control-adjusted Stage-1 results; "for most noise types".
- 8B: the room for an advantage; the joiner_insert reversal is not robust to word clusters.
- Appendix: the table of these analyses, the eight mechanism predictions, and the deviations from the
  preregistrations.

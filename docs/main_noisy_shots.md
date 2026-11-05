# T1 copy mode with noisy shots: results (Phase B, run 1)

Date: 5 November 2026. Kaggle kernel `hiteshfigureout/bytebench-noisy-shots`, code build
`build-42e01faea215` (the code of commit `b0cdf2d`). Design and predictions:
`docs/preregistration_noisy_shots.md` (frozen, git tag `prereg-noisy-shots`). Command:
`python scripts/confirmatory_shots.py`. Full tables: `results/noisy_shots_main/confirmatory_shots.md`
(not in git).

## 1. Result in short

**The prediction is supported, and the 1B byte model's advantages on identifiers depend on the shots.**
With shots that show the noise, no noise type that changes the ID has a significant advantage for the
byte model. The repeat disadvantage does not change.

## 2. Checks

| Check | Result |
|---|---|
| Run | Both GPU workers exited with code 0, two T4s, 2.94 hours (estimate: 3 hours) |
| Data | SHA-256 as preregistered (`f65874cb…0023`, `970b674e…9c9b`) |
| Design check | Passed: pinned revisions, float32, items 100–999, ten noise blocks, 11,260 records per model, the same noise draws and golds as the T1 main run |
| Environment check | Passed: **444 of 444** clean-shot outputs are the same as in the T1 main run (limit: 99%). The Kaggle image changed (torch `2.11.0+cu130`; T1 main run `+cu128`), but this had no effect on these outputs |

## 3. Preregistered tests

Strict EM, conditional retention, final − parent. 10,000 bootstrap resamples over items.

### Primary test

Design contrast (noisy shots − clean shots), pooled over antspeak, homoglyph, random_case and
separator_swap: **−0.063 [−0.086, −0.040]**, n = 769, p < 0.0001. With template clusters: −0.063
[−0.092, −0.037], p < 0.0001. **P-S is supported, and the result is robust to the templates.**

### Family S: design contrast per noise type

| Noise type | n | Contrast [95% CI] | Holm p | Holm p, template clusters |
|---|---|---|---|---|
| random_case | 440 | **−0.095** [−0.134, −0.057] | <0.0001 | 0.008 |
| antspeak | 674 | **−0.067** [−0.102, −0.031] | 0.0036 | 0.025 |
| homoglyph | 334 | −0.036 [−0.085, +0.013] | 1 | 1 |
| separator_swap | 260 | −0.023 [−0.062, +0.015] | 1 | 1 |
| punct_insert | 751 | −0.004 [−0.025, +0.016] | 1 | 1 |
| repeat | 502 | −0.004 [−0.032, +0.024] | 1 | 1 |
| drop | 521 | +0.002 [−0.013, +0.017] | 1 | 1 |
| space_delete | 91 | +0.011 [+0.000, +0.033] | 1 | 1 |
| zero_width | 496 | +0.018 [−0.020, +0.056] | 1 | 1 |
| space_insert | 463 | +0.035 [−0.009, +0.078] | 0.97 | 1 |

### Family N: final − parent retention with noisy shots

| Noise type | n | Retention difference [95% CI] | Holm p | Holm p, template clusters |
|---|---|---|---|---|
| repeat | 546 | **−0.130** [−0.163, −0.097] | <0.0001 | <0.0001 |
| punct_insert (context only) | 814 | **+0.021** [+0.007, +0.036] | 0.040 | 0.27 |
| space_insert | 502 | +0.042 [+0.012, +0.070] | 0.059 | 0.049 |
| separator_swap | 280 | +0.036 [+0.007, +0.064] | 0.085 | 0.31 |
| antspeak | 728 | +0.029 [+0.007, +0.051] | 0.085 | 0.27 |
| homoglyph | 357 | +0.027 [−0.008, +0.061] | 0.66 | 1 |
| random_case | 473 | +0.011 [−0.015, +0.036] | 1 | 1 |
| space_delete | 102 | +0.010 [+0.000, +0.029] | 1 | 1 |
| drop | 560 | −0.005 [−0.018, +0.007] | 1 | 1 |
| zero_width | 542 | −0.009 [−0.030, +0.009] | 1 | 1 |

By the preregistered rule (Holm p < 0.05 at the item level):

- The disadvantage under repeat remains.
- The only advantage is under punct_insert, which does not change the ID. It is not significant with
  template clusters.
- No noise type that changes the ID has an advantage. Several estimates stay small and positive.
  space_insert is significant only with template clusters (0.049) and not by the rule, so we do not
  claim it.

## 4. Secondary analyses (not confirmatory)

**Selection check.** We selected the four noise types because they were significant with clean shots,
so part of the primary contrast can be regression to the mean. The contrast over the noise types that
were not selected (drop, space_insert, zero_width) is +0.017 [−0.006, +0.040], p = 0.155. So the shots do
not lower the advantage in general, and this does not suggest a large selection effect. It cannot
exclude one.

**Other metrics.** Pooled contrast with normalized EM: −0.045 [−0.067, −0.024]; with `contains`: −0.047
[−0.064, −0.031]; both p < 0.0001. Thus the effect is not only a change of case or of the stop.

**DiD, final − parent, the same items in both designs:**

| Noise type | n | Clean shots | Noisy shots |
|---|---|---|---|
| antspeak | 900 | +0.122 [+0.090, +0.154] | +0.039 [+0.010, +0.068] |
| random_case | 513 | +0.117 [+0.078, +0.156] | +0.018 [−0.012, +0.045] |
| separator_swap | 297 | +0.077 [+0.040, +0.118] | +0.027 [−0.003, +0.057] |
| homoglyph | 401 | +0.076 [+0.032, +0.122] | +0.012 [−0.026, +0.049] |
| space_delete | 108 | +0.065 [+0.028, +0.111] | +0.056 [+0.019, +0.102] |
| punct_insert | 890 | +0.044 [+0.021, +0.065] | +0.030 [+0.011, +0.049] |
| space_insert | 570 | +0.035 [+0.000, +0.070] | +0.049 [+0.018, +0.081] |
| drop | 615 | +0.015 [−0.005, +0.034] | +0.010 [−0.010, +0.029] |
| zero_width | 588 | +0.012 [−0.027, +0.051] | +0.010 [−0.017, +0.039] |
| repeat | 613 | −0.117 [−0.150, −0.086] | −0.119 [−0.152, −0.085] |

These intervals are not corrected for multiple tests.

**Why the contrast is negative.** The parent gains more from noisy shots than the final model. Strict EM on
noisy draws, clean shots → noisy shots:

| Noise type | Parent | Final |
|---|---|---|
| random_case | 0.743 → 0.901 | 0.842 → 0.897 |
| antspeak | 0.752 → 0.832 | 0.834 → 0.856 |
| homoglyph | 0.784 → 0.843 | 0.840 → 0.852 |
| separator_swap | 0.875 → 0.933 | 0.923 → 0.946 |
| zero_width | 0.813 → 0.939 | 0.793 → 0.929 |
| repeat | 0.912 → 0.917 | 0.755 → 0.760 |

- With noisy shots, the parent writes the clean form less often: zero_width 8.8% → 1.0%, homoglyph 9.4% →
  4.2%, random_case 5.1% → 0.8%. Its other errors also become fewer (random_case 20.7% → 9.2%).
- Noisy shots also lower the accuracy on some clean items: in the antspeak block, parent 0.963 → 0.877 and
  final 0.923 → 0.861. Conditional retention does not use the items that a model gets wrong when clean.

**Stage 1 with noisy shots.** Stage 1 − parent retention is negative for all testable noise types (−0.075
to −0.543), except space_delete. The punct_insert control is −0.088. With the control subtracted per item,
the deficit stays significant for drop, random_case, repeat, space_insert and zero_width, and not for
antspeak, homoglyph and separator_swap. With clean shots, homoglyph was in the first group, and random_case
was in the second (`docs/exploratory.md`, section 1). Thus the result "Stage 1 is less robust for most noise
types" stays, but the single noise types depend on the shots.

## 5. What this means

- **RQ1 depends on the prompt.** The advantage that the paper reports for antspeak and random_case comes in
  large part from clean shots. Clean shots show the model that IDs are clean, and the parent then changes
  noisy IDs or makes other errors more often than the byte model.
- **The repeat disadvantage does not depend on the shots** (retention −0.128 → −0.130). It is the most
  stable effect of the 1B comparison.
- Neither design is "correct": which one applies depends on the application. A robustness claim must state
  its shots. This supports the paper's position that the difference is about copying against normalizing,
  and not about reading through noise.

## 6. Limitations

- One alternative design: 2 of 4 shots show the noise, with one set of shots per item.
- The clean-shot condition is an earlier run. The environment check covers 148 prompts per model only, but
  they all agree.
- The four noise types were selected on significance (section 4).
- 1B only. Canonical mode at 8B (`docs/preregistration_canonical_8b.md`) has noisy shots in copy mode on
  other items, so it gives a partial comparison at 8B.

# Canonical mode v2 main run (RQ2): identifiers on the Bolmo-1B set

Date: 15 October 2026. Kaggle kernel `devyashb/bytebench-canonical-main`, code build `build-fd37884cdd7b`.
Design and predictions: `docs/preregistration_canonical.md` (frozen, git tag `prereg-canonical`). The
confirmatory script (`scripts/confirmatory_canonical.py`) was frozen with it, before the results existed.
Pilots: `docs/pilot_canonical.md`.

## Set-up and checks

| Item | Value |
|---|---|
| Models | `allenai/OLMo-2-0425-1B` (parent), `allenai/Bolmo-1B-Stage1`, `allenai/Bolmo-1B` (final); pinned revisions |
| Device | Kaggle, 2 × T4, float32, batch size 1, greedy decoding, no gold scoring |
| Items | New items `t1-01000`–`t1-01899` (900 items), copy and canonical mode: 14,094 records per model |
| Shots | 4 matched shots per item: 2 with the test item's noise, 2 clean; the same shots for the clean and the noisy version |
| Noise types | Primary: homoglyph (0.2, seeds 0–2), random_case (0.5), separator_swap (1.0), space_delete (1.0), space_insert (0.1), zero_width (0.1). Control: punct_insert (0.1) |
| Data check | The SHA-256 of both data files on Kaggle is the same as in the preregistration (`d408e719…0277`, `f2bbba5c…eba7`) |
| Environment check | pip did not change torch (2.11.0+cu128). Both GPU workers exited with code 0. |
| Design check | `confirmatory_canonical.py`: 3 models, one revision each, both modes, 7 noise blocks, items 1000–1899, the same number of records per model: **passed** |
| Time | 3.5 hours (estimate in the preregistration: 3.5 hours) |
| Deviations | None |

Command: `python scripts/confirmatory_canonical.py --results results/canonical_v2_main`. Output:
`results/canonical_v2_main/confirmatory_canonical.md` (not in git).

## 1. Strict EM (clean / noisy version of the same items, same shots)

| Noise | Items | Mode | Parent | Stage 1 | Final |
|---|---|---|---|---|---|
| homoglyph | 404 | copy | 0.938 / 0.844 | 0.517 / 0.450 | 0.918 / 0.871 |
| | | canonical | 0.960 / 0.329 | 0.545 / 0.194 | 0.923 / 0.221 |
| random_case | 508 | copy | 0.957 / 0.902 | 0.557 / 0.512 | 0.945 / 0.915 |
| | | canonical | 0.945 / 0.299 | 0.551 / 0.226 | 0.939 / 0.331 |
| separator_swap | 312 | copy | 0.968 / 0.936 | 0.465 / 0.413 | 0.949 / 0.939 |
| | | canonical | 0.913 / 0.327 | 0.468 / 0.147 | 0.885 / 0.250 |
| space_delete | 102 | copy | 0.980 / 0.961 | 0.216 / 0.559 | 0.912 / 0.971 |
| | | canonical | 0.892 / 0.235 | 0.206 / 0.176 | 0.804 / 0.225 |
| space_insert | 584 | copy | 0.923 / 0.818 | 0.568 / 0.449 | 0.906 / 0.839 |
| | | canonical | 0.906 / 0.267 | 0.551 / 0.139 | 0.863 / 0.245 |
| zero_width | 582 | copy | 0.952 / 0.916 | 0.553 / 0.486 | 0.919 / 0.907 |
| | | canonical | 0.928 / 0.301 | 0.522 / 0.180 | 0.878 / 0.258 |
| punct_insert (control) | 891 | copy | 0.970 / 0.958 | 0.594 / 0.552 | 0.942 / 0.942 |
| | | canonical | 0.976 / 0.962 | 0.617 / 0.588 | 0.929 / 0.934 |

- The clean baseline works: the parent and the final model answer 0.80–0.98 of the clean items in
  both modes. Thus the shots do not disturb the clean items.
- Canonical mode is not at the floor (0.22–0.33 on noisy items for the parent and the final model),
  but it is much more difficult than copy mode for all three models.
- Stage 1 has a clean accuracy of about 0.5. In the space_delete block it is better on the noisy items
  than on the clean items in copy mode (0.216 / 0.559). Its values are less reliable.

## 2. Confirmatory tests

Measure: conditional retention (section 4 of the preregistration). For each noise type and mode, the
items that both models answer correctly when clean; for each item, final noisy EM − parent noisy EM.
The RQ2 contrast is canonical − copy for each item, pooled over the six primary noise types. Paired
bootstrap over items, 10,000 resamples, 95% CI, two-sided p.

### Primary test (P2)

| Measure | Estimate | 95% CI | Items | p |
|---|---|---|---|---|
| RQ2 contrast, final − parent, pooled | **−0.045** | [−0.068, −0.022] | 816 | 0.0002 |

**P2 is supported.** The estimate is negative and p < 0.05. When the gold is the clean form of the ID,
the byte model's advantage over its parent is smaller than in copy mode.

### Family S: contrast for each noise type (final − parent, Holm over 6)

| Noise | Canonical − copy | 95% CI | Items | p | Holm p | Result |
|---|---|---|---|---|---|---|
| homoglyph | −0.114 | [−0.164, −0.066] | 346 | < 0.001 | < 0.001 | **difference** |
| separator_swap | −0.108 | [−0.162, −0.058] | 260 | < 0.001 | < 0.001 | **difference** |
| zero_width | −0.051 | [−0.092, −0.011] | 467 | 0.013 | 0.054 | no difference |
| space_insert | −0.044 | [−0.090, +0.002] | 456 | 0.062 | 0.185 | no difference |
| random_case | +0.025 | [−0.025, +0.075] | 441 | 0.338 | 0.676 | no difference |
| space_delete | +0.000 | [−0.053, +0.053] | 75 | 1 | 1 | no difference |

"p < 0.001": no bootstrap resample was on the other side of 0 (the script prints 0).

- Two of six noise types show a difference after the Holm correction: homoglyph and separator_swap.
  Zero_width has the same sign but is not significant after the correction (Holm p 0.054).
- Random_case and space_delete show no difference. Space_delete has only 75 items.

### Summary of the predictions

| ID | Prediction | Result |
|---|---|---|
| P2 | RQ2 contrast, final − parent, pooled: < 0 | **Supported**: −0.045 [−0.068, −0.022], p = 0.0002 |
| Family S | No direction predicted | Difference for homoglyph (−0.114) and separator_swap (−0.108); no difference for the other 4 |

## 3. Secondary analyses (not confirmatory)

### 3.1 Retention in each mode

Pooled conditional retention differences over the six primary noise types (positive: the second model
keeps more of its clean accuracy):

| Models | Copy | Canonical | Canonical − copy |
|---|---|---|---|
| final − parent | +0.018 [+0.006, +0.030], n = 830 | −0.024 [−0.043, −0.006], n = 822 | −0.045 [−0.068, −0.022], n = 816 |
| Stage 1 − parent | −0.262 [−0.292, −0.232], n = 566 | −0.006 [−0.028, +0.016], n = 559 | +0.250 [+0.213, +0.287], n = 527 |
| final − Stage 1 | +0.279 [+0.249, +0.309], n = 558 | −0.005 [−0.031, +0.022], n = 545 | −0.282 [−0.320, −0.244], n = 516 |

Control (punct_insert, ID not changed), final − parent, canonical − copy: +0.000 [−0.009, +0.009], n = 807.

- **The advantage is reversed, not only smaller.** In copy mode the final model keeps more of its
  clean accuracy than the parent (+0.018, as in the T1 main run). In canonical mode it keeps less
  (−0.024). Both CIs do not include 0.
- **Stage 1** is much less robust than the parent in copy mode (−0.262), but in canonical mode it is
  the same as the parent (−0.006). Thus its positive contrast (+0.250) comes from its poor copy
  retention, not from better normalization.
- **The Stage-2 training** (final − Stage 1) improves copy retention very much (+0.279) but does not
  improve canonical retention (−0.005).
- The control is 0, so the design does not cause a difference by itself.

### 3.2 Why the final model loses: it keeps the noise

Canonical mode, noisy draws whose ID the noise changed. "As written": the answer is the noisy ID
exactly as in the text. "Other error": any other wrong answer.

| Noise | Draws | Parent: correct / as written / other | Stage 1 | Final |
|---|---|---|---|---|
| homoglyph | 685 | 0.33 / 0.32 / 0.35 | 0.18 / 0.13 / 0.69 | 0.22 / **0.49** / 0.29 |
| separator_swap | 312 | 0.33 / 0.31 / 0.37 | 0.15 / 0.16 / 0.70 | 0.25 / **0.46** / 0.29 |
| space_delete | 102 | 0.24 / 0.39 / 0.37 | 0.18 / 0.20 / 0.63 | 0.23 / **0.50** / 0.27 |
| zero_width | 582 | 0.30 / 0.20 / 0.49 | 0.18 / 0.07 / 0.75 | 0.26 / 0.27 / 0.47 |
| random_case | 508 | 0.30 / 0.38 / 0.32 | 0.23 / 0.16 / 0.62 | 0.33 / 0.35 / 0.32 |
| space_insert | 584 | 0.27 / 0.21 / 0.53 | 0.14 / 0.10 / 0.76 | 0.24 / 0.20 / 0.56 |
| **All six** | 2,773 | 0.30 / 0.29 / 0.41 | 0.18 / 0.12 / 0.70 | 0.26 / **0.35** / 0.39 |

- The final model copies the noisy ID more often than the parent (0.35 against 0.29 of all draws).
  Its other errors are the same or fewer (0.39 against 0.41). Thus the loss in canonical mode comes
  from faithful copying, not from more broken answers.
- The difference is largest for the two noise types with a Family-S difference: homoglyph (0.49
  against 0.32) and separator_swap (0.46 against 0.31). For random_case and space_insert, where the
  contrast is near 0, the two models keep the noise equally often.
- Examples (canonical mode; the parent gives the clean ID, the final model copies the noise):
  - homoglyph: gold `OD377443559868489697`, text and final answer `ОD377443559868489697` (Cyrillic О,
    U+041E); gold `vikas032@ybl`, final answer `vіkas032@ybl` (Cyrillic і, U+0456);
  - separator_swap: gold `+91 70200 04334`, final answer `+91.70200.04334`;
  - zero_width: gold `tanvi.ra@ybl`, final answer `tanvi.ra@y` + U+200B + `bl` (zero-width space).
  There are 75 such draws for homoglyph and 25 for separator_swap.
- Stage 1 rarely copies the noise (0.12), but most of its answers are other errors (0.70).

### 3.3 Link to the T1 main run

The T1 main run had canonical mode with clean shots only, and all models were at the floor
(`docs/main_t1.md`, section 3.4). There, the final model also gave the noisy ID more often than the
parent (85% against 79%), and homoglyph was the worst noise type for it (0.013 against 0.150). The
new design is not at the floor, and it confirms this direction with a preregistered test.

## 4. Interpretation

- RQ2 answer for the 1B set: the byte model's robustness advantage depends on the task. When the
  task is to copy the text exactly, Bolmo-1B is slightly more robust than OLMo-2 1B. When the task is
  to give the clean form of a noisy ID, Bolmo-1B is less robust. Both effects are small (about 2 points
  of retention each), but the difference between them is clear (p = 0.0002).
- The error analysis (section 3.2, not confirmatory) suggests one behavior in both modes: the final
  model copies the bytes of the text more faithfully. This helps when the noise must stay and hurts when the noise must go. The largest
  effects are for noise that is invisible or nearly invisible to a reader but changes the bytes
  (Cyrillic look-alike characters, zero-width spaces) and for changed separators.
- The Stage-2 training gives the final model its copy robustness but no normalization skill. The
  byte interface alone (Stage 1) gives neither.

## 5. Limitations

- One model set (1B) and one synthetic task (identifiers).
- **Training confound** (as in `docs/main_t1.md`): the Stage-2 training includes English
  character-level tasks that the parent did not get. Thus the final − parent contrast shows the effect
  of "byte interface + Stage-2 data", not of bytes alone. The character-level training can also be the
  cause of the stronger copy behavior.
- The result is for one shot design (2 noisy + 2 clean shots). With 4 noisy shots (pilot 1, 100 items),
  the pooled contrast had the same sign (−0.032), but this was not tested on the main items.
- All models are weak in canonical mode (0.22–0.33 on noisy items). A larger model can normalize
  better, and the contrast can be different.
- Conditional retention uses only the items that both models answer correctly when clean. These can
  be easier items. For Stage 1 (clean accuracy about 0.5) this is a large restriction.
- Space_delete has only 75 items in the test.
- antspeak, drop and repeat are not in the main run; their pilot results (at the floor) are in
  `docs/pilot_canonical.md`.

## 6. Next steps

- Phase 3: the Bwen-8B set (rented GPU). Does the reversal hold at 8B and for the Qwen tokenizer?
- Phase 2: T2 Devanagari (MASSIVE hi-IN) on the 1B set.
- A subword control with the same Stage-2 data (Olmo 3 CT, not released) would remove the training
  confound.

# T1 canonical mode at 8B: results (Phase B, run 2)

Date: 5–6 November 2026. Kaggle kernels `hiteshfigureout/bytebench-canonical-8b-final` and
`-parent`, code build `build-27b9a7aa93b0` (the code of commit `b0a6823`). Design and predictions:
`docs/preregistration_canonical_8b.md` (frozen, git tag `prereg-canonical-8b`). Command:
`python scripts/confirmatory_canonical_8b.py`. Full tables:
`results/canonical_8b/confirmatory_canonical_8b.md` (not in git).

## 1. Result in short

**The prediction is not supported: at 8B, the byte model and its parent do not differ overall.** The
contrast is close to 0, with a narrow interval. Homoglyph is the only noise type with a significant
difference. With shots that show the noise, both 8B models do what the shots show: they copy the noisy ID
in copy mode (0.99) and write its clean form in canonical mode (0.85–0.88).

## 2. Checks

| Check | Result |
|---|---|
| Run | Both kernels exited with code 0, two T4s. `final` 5.43 hours, `parent` 4.37 hours; total 9.80 GPU-hours (estimate: 10.3) |
| Data | SHA-256 as preregistered (`d408e719…0277`, `f2bbba5c…eba7`) |
| Design check | Passed: pinned revisions, float16 on 2 GPUs, items `t1-01000`–`t1-01899`, 14,094 records per model, no duplicates |
| Strict EM | The primary contrast is the same with strict EM (−0.002) |

## 3. Preregistered tests

NFC EM, conditional retention, final − parent, canonical − copy. 10,000 bootstrap resamples over items.

### Primary test

Pooled over the six primary noise types: **−0.002 [−0.013, +0.009]**, n = 842, p = 0.73. With template
clusters: −0.002 [−0.013, +0.009], p = 0.76. **P2-8B is not supported.** The CI is within ±0.05, so any
difference is small.

1B, the same items: −0.045 [−0.068, −0.022], p < 0.0001.

### Family S: contrast per noise type

| Noise type | n | Canonical − copy [95% CI] | Holm p | Holm p, template clusters |
|---|---|---|---|---|
| homoglyph | 390 | **−0.059** [−0.093, −0.025] | 0.0048 | 0.0036 |
| random_case | 475 | +0.032 [+0.006, +0.057] | 0.095 | 0.010 |
| separator_swap | 278 | −0.018 [−0.054, +0.018] | 1 | 1 |
| space_delete | 99 | −0.010 [−0.040, +0.020] | 1 | 1 |
| space_insert | 561 | −0.007 [−0.029, +0.014] | 1 | 1 |
| zero_width | 571 | +0.009 [−0.011, +0.028] | 1 | 1 |

By the preregistered rule, only homoglyph shows a difference. random_case is significant only with
template clusters, so we do not claim it. Homoglyph also has the largest contrast at 1B (−0.114): in both
sets, the byte model replaces Cyrillic look-alikes less often than its parent when it must normalize.

## 4. Secondary analyses (not confirmatory)

**Retention difference, final − parent:**

| Noise type | Copy | Canonical |
|---|---|---|
| homoglyph | −0.006 [−0.014, +0.000] | −0.064 [−0.098, −0.031] |
| random_case | −0.002 [−0.010, +0.004] | +0.029 [+0.004, +0.054] |
| separator_swap | −0.010 [−0.023, +0.000] | −0.029 [−0.065, +0.007] |
| space_delete | +0.000 [+0.000, +0.000] | −0.010 [−0.040, +0.020] |
| space_insert | −0.010 [−0.021, −0.002] | −0.018 [−0.039, +0.004] |
| zero_width | −0.009 [−0.017, −0.002] | +0.000 [−0.017, +0.017] |
| pooled (six) | −0.007 [−0.011, −0.003] | −0.008 [−0.019, +0.002] |
| punct_insert (control) | −0.001 [−0.006, +0.002] | +0.000 [−0.003, +0.003] |

The control is near 0, as expected (canonical − copy: +0.001 [−0.002, +0.006]). In copy mode, Bwen-8B keeps
slightly less than its parent, so with noisy shots it has **no** copy advantage.

**What the models write for noisy IDs (six noise types, draws that change the ID, n = 2,773 per cell):**

| Set | Mode | Model | As written | Clean form | Other |
|---|---|---|---|---|---|
| 1B | copy | parent | **0.875** | 0.015 | 0.110 |
| 1B | copy | final | **0.888** | 0.005 | 0.106 |
| 1B | canonical | parent | 0.285 | **0.301** | 0.414 |
| 1B | canonical | final | 0.354 | **0.257** | 0.389 |
| 8B | copy | parent | **0.995** | 0.001 | 0.004 |
| 8B | copy | final | **0.987** | 0.002 | 0.012 |
| 8B | canonical | parent | 0.048 | **0.877** | 0.075 |
| 8B | canonical | final | 0.061 | **0.852** | 0.088 |

Bold: the correct answer in that mode. Clean form by noise type at 8B (parent / final): zero_width 0.971 /
0.971, space_delete 0.961 / 0.951, random_case 0.913 / 0.935, homoglyph 0.869 / 0.788, space_insert 0.866 /
0.849, separator_swap 0.651 / 0.606.

**The large zero_width effect of the 8B main run does not appear with noisy shots.** In the main run
(clean shots, other items), noisy EM was 0.526 for the parent and 0.762 for the final model (DiD +0.241).
Here, in copy mode with noisy shots, it is 1.000 and 0.991 (DiD −0.005 [−0.015, +0.005]). This comparison is
across items, but it agrees with the paired result at 1B (`docs/main_noisy_shots.md`).

## 5. What this means

- **The 1B result of RQ2 does not replicate at 8B.** At 1B, the byte model loses more than its parent when it
  must normalize. At 8B the two models are equal, except for homoglyph.
- **The 8B models have both skills.** The shots decide which one a model uses. At 1B both models write the clean
  form in only about 26–30% of the draws. The difference between 1B and 8B is much larger than the difference
  between a byte model and its parent.
- **This supports the result of run 1.** The noise types where the byte models looked better with clean shots
  are mostly cases where the parent normalized. When the shots show what is wanted, the difference goes away, at
  1B in large part, and at 8B completely.
- Size is not the only possible cause. The two sets differ in parent family and tokenizer. The Bolmo-7B run
  (Phase B, run 3) can separate size from family.

## 6. Limitations

- Near the ceiling. In copy mode, noisy EM is 0.974–1.000 for both models. Thus the contrast at 8B comes mainly
  from canonical mode, and a copy advantage could not be large.
- No Stage 1 at 8B in this run, and only the six noise types of the 1B run: antspeak, drop and repeat did not
  run, although they may not be at the floor at 8B.
- One alternative design: 2 of 4 shots show the noise, with one set of shots per item.
- The comparison with the 8B main run is across items.

# Phase 1 pilot: T1 identifiers on the Bolmo-1B set

Date: 13 October 2026. Kaggle kernel `hiteshfigureout/bytebench-pilot-t1`, code build `build-b0ea3299bb00`.

## Set-up

| Item | Value |
|---|---|
| Models | `allenai/OLMo-2-0425-1B` (parent), `allenai/Bolmo-1B-Stage1`, `allenai/Bolmo-1B` (final); pinned revisions |
| Device | Kaggle, 2 × T4, float32, Triton kernels. Parent and Stage 1 on GPU 0, final on GPU 1. |
| Items | The first 100 clean T1 items (`t1-00000`–`t1-00099`) and all their seed-0 perturbations: 1,321 per model |
| Prompt | 4 clean shots with the same slot, copy mode, greedy decoding, stop at a newline |
| Output budget | 2 × gold bytes + 8 bytes, the same for all models |
| Data check | The SHA-256 of both data files on Kaggle is the same as the local build |
| Time | 45 minutes for the kernel. Generation: parent 0.42 s, Stage 1 0.68 s, final 0.62 s per item |

## 1. Clean accuracy

| Model | Strict EM | tf_em | tf_stop | Gold bits per byte |
|---|---|---|---|---|
| Parent (OLMo-2 1B) | 0.96 | 0.97 | 0.71 | 0.019 |
| Stage 1 | **0.56** | 0.58 | 0.85 | 0.913 |
| Final (Bolmo-1B) | 0.92 | 0.92 | 0.99 | 0.103 |

- The parent and the final model are above the 0.8 floor.
- **Stage 1 is below the floor.** The cause is the model, not the prompt: forced decoding (tf_em 0.58) agrees with generation (0.56). Thus we do not change the prompt. We compare Stage 1 with *conditional retention* (section 3).
- The parent's low tf_stop is a property of subword scoring on the canonical segmentation. Generation stops correctly in most cases.

## 2. Parent compared with final (difference-in-differences, strict EM)

DiD > 0 means that the final (byte) model loses less accuracy than the parent. 95% bootstrap CI. `*` = Holm-corrected p < 0.05 over all 66 comparisons.

| Perturbation | n | Parent | Final | DiD parent → final |
|---|---|---|---|---|
| antspeak 1.0 | 100 | 0.72 | 0.79 | +0.11 [+0.01, +0.21] |
| space_insert 0.1 | 59 | 0.76 | 0.88 | +0.14 [+0.02, +0.25] |
| space_insert 0.2 | 86 | 0.79 | 0.87 | +0.10 [+0.02, +0.19] |
| random_case 0.25 | 46 | 0.76 | 0.87 | +0.13 [−0.00, +0.28] |
| random_case 0.5 | 55 | 0.75 | 0.84 | +0.09 [−0.04, +0.22] |
| punct_insert 0.05 (context) | 86 | 0.91 | 0.91 | +0.07 [+0.00, +0.14] |
| zero_width 0.1 | 60 | 0.77 | 0.82 | +0.08 [−0.02, +0.18] |
| homoglyph 0.2 | 25 | 0.72 | 0.76 | +0.08 [−0.12, +0.28] |
| separator_swap 1.0 | 36 | 0.92 | 0.97 | +0.03 [+0.00, +0.08] |
| drop 0.1 | 73 | 0.93 | 0.90 | +0.01 [−0.03, +0.07] |
| repeat 0.1 | 71 | 0.94 | 0.80 | **−0.11 [−0.20, −0.04]\*** |
| repeat 0.2 | 91 | 0.88 | 0.70 | **−0.15 [−0.24, −0.07]\*** |

Results for all rates are in `results/pilot_t1/results/t1_identifiers/comparisons_em_strict.csv` (not in git).

**Pattern:**

- The byte model loses less under formatting, case and invisible-character noise.
- It loses more when characters are repeated.
- It loses the same under character deletion.

So the effect depends on the noise type, as the project hypothesis says. Only the repeat result survives the correction for 66 tests. The pilot is too small for the other effects.

The span-tolerant metric ("gold is inside the prediction") gives the same pattern (`comparisons_contains.csv`).

## 3. Stage 1: conditional retention

Conditional retention uses only the items that both models answer correctly when clean. It is the fraction of these items that a model still answers correctly with noise.

| Comparison | Result |
|---|---|
| Stage 1 − parent | Negative in all 20 cells that show a difference (the 2 space_delete cells show none). Range −0.05 to −0.62. Largest for repeat (−0.52 to −0.62). |
| Final − Stage 1 | Positive in the same 20 cells. Range +0.08 to +0.59. |

**The byte interface alone (Stage 1) makes copying less robust. The Stage-2 training restores robustness and, for many noise types, makes it better than the parent's.** This agrees with prediction P3.

## 4. Failure types and hand check

Counts over all 1,321 records per model:

| Model | Correct | Overrun | Extra words (span) | Truncated | Dropped prefix | Normalized | Format only | Near miss | Other |
|---|---|---|---|---|---|---|---|---|---|
| Parent | 1121 | 42 | 44 | 14 | 9 | 29 | 21 | 13 | 28 |
| Stage 1 | 545 | 55 | 82 | 11 | 26 | 25 | 10 | 253 | 314 |
| Final | 1121 | 21 | 38 | 14 | 15 | 16 | 20 | 28 | 48 |

From a hand check of the sampled failures (`failure_examples.csv`):

- **Span errors:** all models sometimes copy the ID with nearby words, e.g. `Parcel JO25593058IN Indore mein`. This is an extraction error, not a copy error. The new `contains` metric separates the two.
- **Parent normalizes:** it removes zero-width spaces and fixes case (`...IN` for `...In`). This is wrong in copy mode.
- **The parent overruns more** (42 against 21): it does not stop after the ID.
- **Final drops prefixes:** e.g. `+91 9 8927 78243` → `9 8927 78243`, and `O D28 7494…` → `D28 7494…` (the first letter after an inserted space).
- **Repeated characters:** the byte models change the number of repeated digits, e.g. `OD739999429400006666570664154` → `OD73999942940000611540154`. This explains the negative repeat result.
- **Stage 1** often repeats the first letter (`W WP37...`) or garbles digits.
- **No pipeline errors were found.** The stop rule, the byte budget and the output extraction operated correctly in all examined cases.

## 5. Method changes caused by the pilot

1. **Gold scoring for byte models uses forced decoding.** Teacher forcing leaks the next byte through Bolmo's boundary predictor. In one example, a gold `+` had almost zero loss, but greedy decoding did not rank it in its top 3.
2. **The DiD test is a bootstrap test of the DiD itself.** McNemar compares accuracy levels, not robustness, so it is now secondary.
3. **Stage 1 is compared with conditional retention**, because its clean accuracy is low.
4. **A span-tolerant metric (`contains`)** is reported next to strict EM.
5. **The main run excludes the 100 pilot items** (`--offset 100`). The confirmatory test uses new items only.

## 6. Sample size for the main run

The pilot DiD standard deviations give the items needed for a 95% CI half-width of ±0.05: 64 to 422 items, depending on the noise type. The main-run design (`configs/t1_main.yaml`) uses items 100–999 and one primary rate per noise type. Each noise type has more items than this need (homoglyph: 401 items, need 374), except `space_delete` (108 items; the pilot showed no variation).

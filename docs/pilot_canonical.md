# Pilot: canonical mode v2 (RQ2)

Design notes and pilot results for the new canonical mode. The T1 main run showed that canonical
mode with clean shots is at the floor (`docs/main_t1.md`, section 3.4): no shot showed how to
change a noisy ID into its clean form.

## Pilot 1: matched shots (15 October 2026)

**Design.** All 4 shots show the same noise as the test item. Canonical mode: the shot answers
are the clean IDs. Copy mode: the shot answers are the IDs as written. Each clean item runs once
per noise type, with the same shots as its noisy draw, so the DiD compares the clean and the
noisy version of an item under the same shots.

**Run.** Kaggle kernel `devyashb/bytebench-canonical-pilot`, code build `build-8491fa85e497`,
items t1-00000..t1-00099, Bolmo-1B set, both modes, 2,490 prompts per model, about 40 minutes.
Config `configs/t1_canonical.yaml`. Command: `scripts/analyze_canonical.py --results
results/canonical_v2_pilot`. Results: `results/canonical_v2_pilot/` (not in git).

**Strict EM, canonical mode** (clean and noisy version of the same items):

| Noise | Items | Parent clean | Parent noisy | Stage 1 clean | Stage 1 noisy | Final clean | Final noisy |
|---|---|---|---|---|---|---|---|
| antspeak | 100 | 0.730 | 0.040 | 0.360 | 0.020 | 0.580 | 0.040 |
| drop | 73 | 0.767 | 0.014 | 0.397 | 0.027 | 0.726 | 0.014 |
| repeat | 71 | 0.915 | 0.070 | 0.521 | 0.042 | 0.803 | 0.056 |
| homoglyph | 43 | 0.907 | 0.438 | 0.581 | 0.298 | 0.884 | 0.419 |
| random_case | 55 | 0.945 | 0.545 | 0.473 | 0.382 | 0.873 | 0.527 |
| separator_swap | 36 | 0.889 | 0.500 | 0.472 | 0.222 | 0.917 | 0.472 |
| space_delete | 14 | 0.929 | 0.429 | 0.357 | 0.214 | 0.643 | 0.429 |
| space_insert | 59 | 0.831 | 0.288 | 0.508 | 0.119 | 0.746 | 0.203 |
| zero_width | 60 | 0.883 | 0.367 | 0.417 | 0.100 | 0.683 | 0.350 |
| punct_insert (ID not changed) | 100 | 0.980 | 0.970 | 0.570 | 0.570 | 0.910 | 0.900 |

**Problems found.**

1. **The noisy shots change the clean baseline.** Examples:
   - Copy mode, antspeak shots: clean-item accuracy is 0.54 (parent) and 0.59 (final), lower
     than noisy-item accuracy (0.75). The shot answers are always the spaced part of the text, so
     for a clean item the model writes the wrong span (`Mera order 404-2323221-8340629 abhi tak
     deliv`).
   - Canonical mode, drop shots: the model "repairs" clean IDs (`HDFC0K88312` → `HDFC0K88012`),
     because every shot answer is different from the text.
   Thus the clean condition is not a neutral baseline, and the DiD does not measure only the
   noise in the test item.
2. **Floor cells.** Canonical accuracy on noisy items is near 0 for antspeak (0.04), drop (0.01)
   and repeat (0.07):
   - drop deletes characters that cannot be recovered (random digits);
   - repeat cannot be undone when the clean ID already has a run;
   - antspeak removes the original case and the original spaces, and the 1B models invent digits
     when they join long spaced IDs (`404-2323221-8340629` → `404-2189334-6541176`).
3. **A floor cell distorts the DiD.** When both models are near 0 on noisy items, the DiD is
   only the difference in clean accuracy (for example repeat: canonical DiD final − parent
   +0.099, because the parent has the higher clean accuracy).

**Changes for pilot 2.**

1. **Half-noisy shots:** 2 shots show the test item's noise and 2 shots are clean, in a random
   order that is fixed per item. The clean and the noisy version of an item still get the same
   shots. The shots then show that the answer changes only when the text has noise.
2. **Primary noise types:** the noise types that can be undone from the text and the ID format:
   homoglyph, random_case, separator_swap, space_delete, space_insert and zero_width.
   punct_insert (ID not changed) is a control. antspeak, drop and repeat are reported but not
   tested.

## Pilot 2: 2 noisy + 2 clean shots (15 October 2026)

**Run.** Kaggle kernel `devyashb/bytebench-canonical-pilot2`, code build `build-7da6d6228b1e`,
the same 100 items and models, about 50 minutes. Config as in pilot 1 with `noisy_shots: 2`
(`n_examples: 1300`, all 10 noise types). Results: `results/canonical_v2_pilot2/` (not in git).

**The clean baseline is fixed.** Clean-item accuracy, parent, antspeak block: copy 0.54 → 0.83,
canonical 0.73 → 0.89. In the other blocks the parent's clean accuracy is now 0.88–1.00 in both
modes.

**Canonical mode, noisy items** (strict EM; parent / Stage 1 / final): homoglyph 0.39 / 0.23 /
0.36, random_case 0.27 / 0.20 / 0.27, separator_swap 0.28 / 0.17 / 0.25, space_delete 0.50 / 0.29 /
0.36 (14 items), space_insert 0.24 / 0.15 / 0.22, zero_width 0.28 / 0.10 / 0.32. The models
remove the noise less often than with 4 noisy shots, but these cells are not at the floor.
antspeak, drop and repeat stay at the floor (0.00–0.03).

**The DiD is not a good primary measure here.** Clean accuracy is different between the models
and between the blocks (zero_width block, canonical: parent 0.95, final 0.78). The canonical DiD
final − parent for zero_width is +0.200 [+0.050, +0.367], but on the items that both models answer
correctly when clean (conditional retention) the difference is only +0.043 [−0.106, +0.191].
Stage 1 has a clean accuracy of about 0.5, so its DiD values against the parent (+0.24 to +0.44
in canonical mode) mostly show that it has less to lose.

**Conditional retention, final − parent, pooled over the six recoverable noise types** (one value
per item: the mean over its noise blocks; 95% bootstrap CI):

| Measure | Pilot 1 | Pilot 2 |
|---|---|---|
| Copy mode | +0.019 [−0.022, +0.062] (89 items) | +0.019 [−0.029, +0.068] (91 items) |
| Canonical mode | −0.025 [−0.106, +0.054] (87 items) | −0.012 [−0.082, +0.056] (90 items) |
| RQ2 contrast (canonical − copy) | −0.032 [−0.129, +0.065] (86 items) | −0.027 [−0.117, +0.061] (90 items) |

The contrast has the direction of P2 in both pilots, but it is small. Its item SD is about 0.44,
so a CI half-width of 0.05 needs about 300 items in the test and 0.03 about 850.

**Decisions for the main run** (`docs/preregistration_canonical.md`):

1. Keep 2 noisy + 2 clean shots.
2. Primary measure: conditional retention, pooled over the six recoverable noise types.
3. Run only the six recoverable noise types and the punct_insert control. antspeak, drop and
   repeat are at the floor in both pilots; their pilot results are the reported results.
4. 900 new items (t1-01000..t1-01899), for a CI half-width of about 0.03.

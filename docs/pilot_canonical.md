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

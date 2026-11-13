# String probe and bfloat16 check of the 7B set: results (Phase B2)

Design and predictions: `docs/preregistration_digits.md` (frozen, git tag `prereg-digits`, commit `fd906dd`).
Kaggle account `devyashb`, code build `build-86d4c1e4713d` (the code of the tag). Commands:
`python scripts/confirmatory_digits.py --results results/strings_main` and `python scripts/dtype_check_7b.py`.
Full tables: `results/strings_main/confirmatory_digits.md` (not in git; the records are not in git).

**Status on 13 November 2026: the 1B probe is complete. The 7B and 8B probe and the bfloat16 check are not complete.**
The verdicts below are provisional: the Holm correction is over six tests, and four of them need the 7B and 8B
records.

## 1. Checks

| Check | 1B kernel (`bytebench-strings-1b`) |
|---|---|
| Run | Exit code 0 for the three models on a T4, 0.85 h |
| Data | `tp_strings.jsonl` SHA-256 as preregistered |
| Environment | torch 2.11.0+cu130 before and after the pip install |
| Design check | Passed: pinned revisions, float32 on 1 GPU, copy mode, clean shots, no noise, 900 main items per model, no smoke items |
| Deviations | None |

## 2. Primary tests (1B part; provisional)

Long plain digit strings: 14, 18 and 22 digits, 180 items. Strict EM, paired bootstrap.

| Test | Contrast | Predicted | Estimate [95% CI] | n | p |
|---|---|---|---|---|---|
| H2 | Bolmo-1B − parent | < 0 | −0.433 [−0.506, −0.361] | 180 | <0.0001 |
| H4 | (final − parent, with hyphens) − (final − parent, plain), pairs with the same digits | > 0 | +0.411 [+0.333, +0.494] | 180 | <0.0001 |

Both estimates have the predicted sign. H1, H3, H5, H6 and H7 need the 7B and 8B records.

## 3. Exact match per cell at 1B (secondary)

60 items per cell.

| Format | Length | OLMo-2 1B (parent) | Bolmo-1B-Stage1 | Bolmo-1B | Final − parent [95% CI] |
|---|---|---|---|---|---|
| digits | 6 | 1.000 | 1.000 | 1.000 | 0.000 |
| digits | 10 | 1.000 | 0.733 | 1.000 | 0.000 |
| digits | 14 | 1.000 | 0.017 | 0.950 | −0.050 [−0.117, 0.000] |
| digits | 18 | 1.000 | 0.000 | 0.750 | −0.250 [−0.367, −0.150] |
| digits | 22 | 1.000 | 0.000 | 0.000 | −1.000 |
| with hyphens | 6 | 0.983 | 0.933 | 0.983 | 0.000 |
| with hyphens | 10 | 0.967 | 0.850 | 0.967 | 0.000 [−0.050, +0.050] |
| with hyphens | 14 | 0.983 | 0.983 | 0.983 | 0.000 |
| with hyphens | 18 | 0.983 | 0.900 | 0.917 | −0.067 [−0.150, 0.000] |
| with hyphens | 22 | 0.967 | 0.900 | 0.967 | 0.000 |
| letters | 6 | 0.933 | 0.367 | 0.933 | 0.000 [−0.067, +0.067] |
| letters | 10 | 0.983 | 0.250 | 0.867 | −0.117 [−0.217, −0.033] |
| letters | 14 | 0.967 | 0.050 | 0.867 | −0.100 [−0.200, −0.017] |
| letters | 18 | 0.983 | 0.050 | 0.767 | −0.217 [−0.333, −0.100] |
| letters | 22 | 1.000 | 0.050 | 0.750 | −0.250 [−0.367, −0.150] |

- The parent copies all 180 long plain digit strings. Bolmo-1B copies 102, and none of the 60 strings with 22 digits.
- Bolmo-1B-Stage1 copies 1 of the 180 long plain digit strings, but 0.90 to 0.98 of the strings with hyphens.
- With hyphens the final − parent gap on long strings is −0.022 [−0.050, 0.000] (plain: −0.433).
- Letter strings (no prediction): the gap on long strings is −0.189 [−0.250, −0.128]; Stage 1 is at 0.05.
- Short plain digit strings (6 and 10 digits): no gap (0.000).

Wrong answers of Bolmo-1B on the long plain digit strings (78): 50 are shorter than the gold, 22 are longer, 6 have
the same length. Stage 1 (179 wrong): 120 shorter, 59 longer.

## 4. 7B and 8B probe

Not complete.

## 5. Bfloat16 check of the Bolmo-7B set

Not complete.

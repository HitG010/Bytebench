# Patch-vector swap on digit strings: results

Design and predictions: `docs/preregistration_patch_swap.md` (frozen, annotated git tag `prereg-patch-swap`, commit
`24726bb`). Kaggle account `devyashb`, code build `build-20ecf82933b2` (the code of the tag). Command:
`python scripts/confirmatory_patch_swap.py --results results/patch_swap`. Full tables:
`results/patch_swap/confirmatory_patch_swap.md` (not in git; the records are not in git).

**Status on 7 December 2026: complete.** The three primary predictions (P1–P3) are supported. Two of the three
equivalence predictions are supported (E1, E3); E2 is not supported (estimate +0.050, the size of the margin).

## 1. Checks

| Check | 1B kernel (`bytebench-swap-1b`, version 2) | 7B kernel (`bytebench-swap-7b`) | Blama kernel (`bytebench-swap-blama`) |
|---|---|---|---|
| Run | Exit code 0 for both models, 0.49 h | Exit code 0 for both models, 0.73 h | Exit code 0 for both models, 0.85 h |
| Environment | two T4s; torch 2.11.0+cu130 before and after the pip install | The same | The same |
| Data | `tp_strings.jsonl` SHA-256 as preregistered | The same | The same |
| Parent table | 1,110 digit pieces from OLMo-2 1B | 1,110 from Olmo 3 7B | 1,110 from Llama 3 8B |
| Swap check (20 prompts per model) | Passed for both models | Passed | Passed |
| Design check of the analysis | No problems: 300 records per model and condition, pinned revisions, dtype and GPUs as preregistered, swap counters fit the conditions | The same | The same |
| Own answers equal to the probe run | Stage 1: 300 of 300; final: 300 of 300 | 300 of 300; 300 of 300 | 300 of 300; 299 of 300 |

The one different answer (Blama-8B, `tp-00987`, 22 digits) is wrong in both runs.

**Restart of the 1B kernel (deviation, preregistration section 12).** The first version of the 1B kernel stopped
after 0.07 h: the download of Bolmo-1B-Stage1 from Hugging Face timed out ("Read timed out") before any prompt ran.
Version 2 of the same kernel ran the same two commands with the same code build. The Blama kernel started after the
1B and 7B kernels, because Kaggle allows two GPU sessions per account. The Hugging Face token came from a private
Kaggle dataset; it is not in any output file, and we deleted the dataset after the runs.

## 2. Primary tests: Stage-1 models

EM(`swap_in`) − EM(`own`) on the 300 plain digit strings; paired bootstrap (10,000 resamples), Holm over three.

| Test | Model | Estimate [95% CI] | Holm p | Verdict | Gap closure [95% CI] |
|---|---|---|---|---|---|
| P1 | Bolmo-7B-Stage1 | +0.183 [+0.140, +0.227] | <0.0001 | supported | 0.23 [0.18, 0.28] |
| P2 | Bolmo-1B-Stage1 | +0.220 [+0.177, +0.267] | <0.0001 | supported | 0.34 [0.27, 0.40] |
| P3 | Blama-8B-Stage1 | +0.200 [+0.157, +0.247] | <0.0001 | supported | 0.25 [0.19, 0.31] |

Gap closure: the share of the gap to the parent (exact match 1.000 on all 300 strings in the probe) that the swap
closes.

## 3. Equivalence tests: final models

EM(`swap_io`) − EM(`own`) on the 300 plain digit strings; supported if the 95% interval is inside [−0.05, +0.05].

| Test | Model | Estimate [95% CI] | Verdict |
|---|---|---|---|
| E1 | Bolmo-7B | +0.003 [+0.000, +0.010] | supported |
| E2 | Bolmo-1B | +0.050 [+0.023, +0.080] | not supported |
| E3 | Blama-8B | −0.007 [−0.020, +0.007] | supported |

## 4. Exact match by length (60 strings per cell)

| Model | own: 6 / 10 / 14 / 18 / 22 | swap_in | swap_out | swap_io |
|---|---|---|---|---|
| Bolmo-1B-Stage1 | 1.00 / 0.73 / 0.02 / 0.00 / 0.00 | 1.00 / 0.98 / 0.87 / 0.00 / 0.00 | 1.00 / 0.72 / 0.02 / 0.00 / 0.00 | 1.00 / 0.98 / 0.90 / 0.00 / 0.00 |
| Bolmo-7B-Stage1 | 1.00 / 0.00 / 0.00 / 0.00 / 0.00 | 1.00 / 0.88 / 0.03 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 / 0.00 / 0.00 | 1.00 / 0.92 / 0.03 / 0.00 / 0.00 |
| Blama-8B-Stage1 | 1.00 / 0.00 / 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 / 0.00 | 1.00 / 0.00 / 0.00 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 / 0.00 |
| Bolmo-1B | 1.00 / 1.00 / 0.95 / 0.75 / 0.00 | 1.00 / 1.00 / 1.00 / 0.97 / 0.00 | 1.00 / 1.00 / 0.97 / 0.68 / 0.00 | 1.00 / 1.00 / 1.00 / 0.95 / 0.00 |
| Bolmo-7B | 1.00 / 1.00 / 0.92 / 0.02 / 0.00 | 1.00 / 1.00 / 0.93 / 0.02 / 0.00 | 1.00 / 1.00 / 0.92 / 0.02 / 0.00 | 1.00 / 1.00 / 0.93 / 0.02 / 0.00 |
| Blama-8B | 1.00 / 0.98 / 1.00 / 0.95 / 0.00 | 1.00 / 1.00 / 1.00 / 0.90 / 0.00 | 1.00 / 0.98 / 1.00 / 0.93 / 0.00 | 1.00 / 1.00 / 1.00 / 0.90 / 0.00 |

- **Stage 1:** the swap of the prompt digit patches repairs the strings of 10 digits in all three sets (Bolmo-7B-Stage1
  0 → 53 of 60, Blama-8B-Stage1 0 → 60, Bolmo-1B-Stage1 44 → 59), and at 1B also the strings of 14 digits (1 → 52).
  On the long strings (14 to 22 digits) the gain is +0.011 [0.000, +0.028] at 7B, 0.000 for Blama-8B-Stage1 and
  +0.283 [+0.217, +0.350] at 1B.
- **The swap of the output patches alone changes nothing** in any model (largest change: −0.010).
- **Final models:** no final model copies a string of 22 digits in any condition (0 of 60 each), and Bolmo-7B copies
  1 of 60 strings of 18 digits in every condition. The positive E2 estimate comes from the strings of 18 digits:
  Bolmo-1B copies 45 of 60 with its own vectors and 58 of 60 with `swap_in`.

## 5. Position of the first wrong digit (long strings)

| Model | Most frequent first wrong index: own | swap_in | swap_io |
|---|---|---|---|
| Bolmo-1B-Stage1 | 12 (163 of 179) | 12 (108 of 128) | 12 (108 of 126) |
| Bolmo-7B-Stage1 | 9 (137 of 180) | 9 (138 of 178) | 9 (139 of 178) |
| Blama-8B-Stage1 | 9 (153 of 180) | 9 (156 of 180) | 9 (156 of 180) |
| Bolmo-1B | 15 (60 of 78) | 15 (45 of 62) | 15 (45 of 63) |
| Bolmo-7B | 12 (104 of 124) | 12 (101 of 123) | 12 (103 of 123) |
| Blama-8B | 15 (56 of 63) | 15 (53 of 66) | 15 (54 of 66) |

The swap removes some errors, but the errors that remain start at the same parent-token boundary as before.

## 6. Interpretation (preregistration, section 7)

1. **P1–P3 supported (rule 1).** In all three Stage-1 models, the patch vectors of the digits cause a part of the
   deficit: the swap closes 23% to 34% of the gap to the parent. The part is the medium-length strings (10 digits;
   at 1B also 14).
2. **E1 and E3 supported (rule 3).** In Bolmo-7B and Blama-8B, the patch vectors of the digits do not cause the
   deficit; it comes from a later part of the model. The paper must not explain these models' deficit by the patch
   vectors.
3. **E2 not supported.** The estimate (+0.050) equals the margin, so rule 4 ("an estimate above +0.05") does not apply
   exactly; its interval [+0.023, +0.080] excludes 0. In Bolmo-1B the patch vectors cause a small part of the
   deficit, on the strings of 18 digits; the failure on the strings of 22 digits does not change.
4. **The long-string failure is not in the patch vectors.** With the parent's embeddings, no final model copies a
   string of 22 digits, and the first wrong digit stays at the same parent-token boundary. In a Stage-1 model the
   Transformer is the frozen parent's, and the parent copies all strings; with the parent's embeddings for every
   digit patch, Bolmo-7B-Stage1 and Blama-8B-Stage1 still fail at index 9 on every long string. For the Stage-1
   models, this failure thus arises after the Transformer's input: in the Transformer's other inputs (the non-digit
   patches, and patch sequences that differ from the parent's tokens), or after the Transformer (the local decoder
   and the byte-level path into it). This study does not separate these parts.

## 7. Limits

- The swap uses the parent's embedding only for patches whose bytes are one parent token. Where a model's own patches
  on a string differ from the parent's tokens, the Transformer reads a sequence of units that the parent never reads.
  We did not count these strings in this run.
- The final models' Transformers were trained further in Stage 2, so the parent's embeddings fit them less exactly
  than the Stage-1 models (pilot at 1B: mean cosine 0.94 for three-digit patches, against 0.99 for Stage 1).
- One prompt design, greedy decoding, float16 at 7B and 8B, as in the probe.

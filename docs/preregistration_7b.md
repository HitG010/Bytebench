# Preregistration: Bolmo-7B main runs (T1 and T2)

**Status: FROZEN on 8 November 2026** (approved by the student; git tag `prereg-7b`, together with
`scripts/confirmatory_7b.py` and `kaggle/main_7b/`). Do not change the predictions, the primary tests or the
settings. Record any deviation in section 11.

Phase B, run 3 (`docs/research_plan.md`). Based on the 1B and 8B main runs and the 7B smoke test
(`docs/smoke_7b.md`). There is no 7B pilot: all predictions come from the 1B results.

## 1. Questions

- RQ1 and RQ3 for a third model set: under noise, does Bolmo-7B lose less copy accuracy than its parent
  Olmo-3-1025-7B? Does Stage 1 keep less than the parent, and does the final model keep more than Stage 1? Tasks: T1
  (identifiers) and T2 (Devanagari).
- Replication: do the 1B results hold for a larger model of the same family?
- Why this set: none of the 1B predictions replicated at 8B, but the 1B and 8B sets differ in size, parent family and
  tokenizer. The Bolmo-7B set is close to Bwen-8B in size and comes from the same developer as Bolmo-1B, and its
  tokenizer applies no NFC. If 7B looks like 1B, the family or the tokenizer is the more likely cause of the 1B–8B
  difference; if it looks like 8B, size or parent strength is. **This comparison is descriptive, not a test:** Olmo-3 and
  OLMo-2 are different models with different training data, so it cannot isolate one cause.

Not in this preregistration: noisy shots and canonical mode at 7B, T3 (Hinglish), latency.

## 2. Data

The same items and noise draws as the 1B and 8B main runs. The kernel builds them with the frozen 1B configs, and it
stops if a SHA-256 is different.

| Task | Config | Items | Clean file (SHA-256) | Noise file (SHA-256) | Prompts per model |
|---|---|---|---|---|---|
| T1 | `configs/t1_main.yaml` | `t1-00100`–`t1-00999` | `t1_identifiers.jsonl` (`f65874cb…0023`) | `t1_main_perturbed.jsonl` (`970b674e…9c9b`) | 6,665 |
| T2 | `configs/t2_main.yaml` | `t2-00100`–`t2-00999` | `t2_clean.jsonl` (`9a0c1377…5c07`) | `t2_main_perturbed.jsonl` (`47d2b892…e1e2`) | 3,038 |

The smoke test used only the 100 pilot items, so no main-run item has run on these models.

## 3. What the 7B models can see

All three tokenizers leave the T2 noise visible (`docs/smoke_7b.md`, section 2: invisible 0.00 for all six noise types). So
all six T2 noise types are tested, also the two nukta types, which could not be tested at 8B.

## 4. Models and settings

- Olmo-3-1025-7B (parent), Bolmo-7B-Stage1, Bolmo-7B (final). Revisions as pinned in `configs/models.yaml`.
- Kaggle 2 × T4, **float16**, batch size 1. Each model is split over both GPUs (`--device split`), loaded one shard at a time,
  with the local xLSTM layers of the byte models in float32. transformers 4.57.3, xlstm 2.0.4. The kernel stops if the GPUs are not
  two T4s.
- **Why float16** (`docs/smoke_7b.md`, section 3): float32 does not fit on two T4s. Float16 has no inf or NaN (largest activation
  684 of 65,504), and a rerun gave the same answers on 72 of 72 prompts per byte model. Bfloat16 gave different answers on some
  prompts (Stage 1: 16 of 20 the same; final: 18 of 20), mostly on one long prompt, and would take about 47 GPU-hours. **We cannot
  show that float16 gives the float32 answers.** The paper must state this limit.
- Prompts and decoding as in the 1B and 8B main runs: 4 clean shots of the same slot (shot seed 13), copy mode, greedy decoding, stop at
  a newline, output budget 2 × gold bytes + 8, gold scoring on. T2: the span and the shot answers are in square brackets, and the
  brackets are removed from the prediction before scoring.
- Command for each task and model: `scripts/run_eval.py --config configs/<task>_main.yaml --offset 100 --triplets bolmo7b --roles
  <role> --device split --dtype float16 --shard-dir <folder> --output-dir results/main_7b`.
- The run is not valid if a record has a different revision, a dtype other than float16, or fewer than 2 GPUs.

## 5. Metric

**Primary: strict exact match (`em_strict`)**, as at 1B: the 7B tokenizers apply no NFC, so the models can read and write the text as
it is. Normalized EM and `contains` are secondary.

## 6. Predictions

Source: the 1B main runs, with the same items, noise cells and tests. Where the 1B test was significant (Holm p < 0.05), the 7B effect has
the same sign. Where it was not, no direction is predicted. All tests are two-sided.

**T1 (10 noise types)**

| ID | Prediction | 1B result |
|---|---|---|
| T1-H1a | Final − parent DiD > 0 for antspeak, random_case, punct_insert, homoglyph and separator_swap. | All five significant and positive. |
| T1-H1b | Final − parent DiD < 0 for repeat. | −0.117, significant. |
| T1-H2 | Stage-1 − parent retention < 0 for all noise types except space_delete. | 9 of 9 significant and negative. |
| T1-H3 | Final − Stage-1 retention > 0 for all noise types except space_delete. | 9 of 9 significant and positive. |

No direction for family A drop, space_insert, zero_width and space_delete (space_delete: the 1B effect came from errors on clean items), and
for families B and C space_delete.

**T2 (6 noise types)**

| ID | Prediction | 1B result |
|---|---|---|
| T2-H1a | Final − parent DiD > 0 for joiner_insert. | +0.092, significant. |
| T2-H1b | Final − parent DiD < 0 for nukta_precompose. | −0.303, significant. |
| T2-H2 | Stage-1 − parent retention < 0 for joiner_insert, nukta_precompose and zero_width. | All three significant and negative. |
| T2-H3 | Final − Stage-1 retention > 0 for joiner_insert, nukta_precompose and zero_width. | All three significant and positive. |

No direction for the other cells.

**We expect some of these predictions to fail.** At 8B none of the predicted advantages replicated, and the 1B advantages depend on the shots
(`docs/main_noisy_shots.md`). The repeat disadvantage replicated at 8B, and it does not depend on the shots. The nukta_precompose
disadvantage is the new test: at 1B it is the largest effect, and at 8B it could not be tested. A null or an opposite result is a possible
outcome, and we will report it.

The T2 smoke items suggest that the parent and the final model may be near the ceiling on clean text. We report the room for an effect, as for
8B (`docs/exploratory.md`, section 5).

## 7. Tests

- Script: `scripts/confirmatory_7b.py --task t1` and `--task t2`.
- Three families for each task: **A**, final − parent DiD; **B**, Stage-1 − parent conditional retention; **C**, final − Stage-1 conditional
  retention. T1: 10 tests per family. T2: 6 tests per family.
- Paired bootstrap over items (10,000 resamples, seed 0), 95% CI, two-sided p. Homoglyph draws are averaged per item. Holm correction within
  each family (6 families), α = 0.05.
- **Sensitivity (not a second decision rule):** the same tests with a bootstrap over clusters (T1: carrier template; T2: the word that the noise
  changed), as in `docs/exploratory.md`, section 3.
- The script also checks the design: the three pinned models, float16 on 2 GPUs, copy mode with clean shots, items 100–999 (900 items), the
  noise cells of the config, the expected number of records per model, and no duplicate records. The design check passed on the smoke records
  (with the item and count checks off).

## 8. What counts as support

- A prediction is supported for a noise type if the estimate has the predicted sign and its Holm p < 0.05. A prediction for several noise types
  is reported as "supported for k of n".
- A result that changes with clusters is reported as such.
- We report every test, also the tests that do not support a prediction.

## 9. Secondary analyses (not confirmatory)

- Families B and C with the punct_insert control subtracted per item (`docs/exploratory.md`, section 1): conditional retention favours the more
  reliable model.
- Family A with normalized EM and `contains`.
- What the parent and the final model write for a noisy span: as written, the clean form, or other.
- Gold bits per byte, room for an advantage, clean EM per model, and the combining-mark errors of `docs/main_t2.md`, section 3.4.
- 1B, 7B and 8B on the same items and tests, side by side. Descriptive only (section 1).

## 10. Compute plan

Prompts per model: T2 3,038, T1 6,665. Estimates from the smoke test (`docs/smoke_7b.md`, section 1), from 34 and 38 prompts only.

| Kernel | Jobs | Estimate |
|---|---|---|
| `bytebench-7b-parent` | Olmo-3-1025-7B: T2, then T1 | 3.2 h |
| `bytebench-7b-final` | Bolmo-7B: T2, then T1 | 7.2 h |
| `bytebench-7b-t2-stage1` | Bolmo-7B-Stage1: T2 | 4.7 h |
| `bytebench-7b-t1-stage1` | Bolmo-7B-Stage1: T1 | 5.4 h |

- Total: about 20.6 GPU-hours, plus up to 10 minutes to load a model for each job: plan for up to 25 GPU-hours. Account `hiteshfigureout`.
- Each kernel runs one model at a time, because each model uses both GPUs. Kaggle allows two kernels at a time. The kernels can run in any order, and
  over more than one week if the quota requires it. The tests run when all kernels have finished.
- No new prompt starts after 11 hours. If a kernel does not finish, a new kernel continues from its records (`kaggle/main_7b/prepare.py --resume`).

## 11. Deviations

None yet.

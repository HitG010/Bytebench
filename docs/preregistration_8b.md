# Preregistration: Bwen-8B main runs (T1 and T2)

**Status: FROZEN on 28 October 2026** (approved by the student; git tag `prereg-8b`, together with
`scripts/confirmatory_8b.py`, `kaggle/main_8b/` and the code build `build-8485721117bd` on the
Kaggle dataset `hiteshfigureout/bytebench-code`; the build holds the code of commit `f13aa09`). Do
not change the predictions, the primary tests or the settings. Record any deviation in section 11.

Based on the 1B main runs (`docs/main_t1.md`, `docs/main_t2.md`) and the 8B smoke test
(`docs/smoke_8b.md`). There is no 8B pilot: all predictions come from the 1B results.

## 1. Questions

- RQ1 and RQ3 for a second model set: under noise, does Bwen-8B lose less copy accuracy than its
  parent Qwen3-8B-Base? Is the effect from the byte interface (parent → Stage 1) or from the
  Stage-2 training (Stage 1 → final)? Tasks: T1 (identifiers) and T2 (Devanagari).
- Replication: do the 1B results hold for a larger model with a different parent family?
- Secondary (section 9): RQ4 (T2 against T1) at 8B; the 8B values next to the 1B values.

This is not a clean test of model size. The parent family, its tokenizer (NFC, vocabulary) and its
training data are different from the 1B set.

Not in this preregistration: canonical mode at 8B, T3 (Hinglish), latency (Phase 4), and the
Blama-8B and Bolmo-7B sets.

## 2. Data

The same items and the same noise draws as the 1B main runs. The kernel builds them with the frozen
1B configs. Then it checks the SHA-256 of each file, and stops if it is different.

| Task | Config | Items | Clean file (SHA-256) | Noise file (SHA-256) | Prompts per model |
|---|---|---|---|---|---|
| T1 | `configs/t1_main.yaml` | `t1-00100`–`t1-00999` | `t1_identifiers.jsonl` (`f65874cb…0023`) | `t1_main_perturbed.jsonl` (`970b674e…3c9b`) | 6,665 |
| T2 | `configs/t2_main.yaml` | `t2-00100`–`t2-00999` | `t2_clean.jsonl` (`9a0c1377…5c07`) | `t2_main_perturbed.jsonl` (`47d2b892…e1e2`) | 3,038 |

- Noise cells as in the 1B preregistrations: T1 has 10 noise types, with one rate each (homoglyph:
  seeds 0, 1 and 2). T2 has 6 noise types, with one rate each.
- **Items from the smoke test.** The smoke test ran the first 10 T2 items (`t2-00100`–`t2-00109`)
  and the first 5 T1 items (`t1-00100`–`t1-00104`) on the 8B models. These items stay in the main
  run, so that the items are the same as at 1B. The smoke outputs showed the two scoring problems
  in sections 5 and 9 (NFC and tf_em). Both problems come from the tokenizer, not from accuracy.
  No prediction comes from the smoke outputs. Secondary analysis: the tests without these 15 items.

## 3. What the 8B models can see (NFC)

The Qwen tokenizer applies NFC to all input, and the Bwen tokenizer inherits it. Thus the three
8B models read NFC(text), and they cannot write the non-NFC form of a text. Checked on 28 October
2026 with `scripts/inspect_t2_tokenizers.py --config configs/t2_main.yaml --triplets bwen8b` and with
Python's `unicodedata`:

- **T1:** NFC changes no text (0 of 900 clean items, 0 of 5,765 noise draws).
- **T2:** NFC changes 78 of the 900 clean spans (precomposed nukta letters U+0958–U+095F). It also
  changes these noisy spans: zero_width 51 of 531, joiner_insert 38 of 368, vowel_split 6 of 233,
  punct_insert 71 of 809 (context noise: the span is the clean span), nukta_precompose 119 of 119,
  nukta_decompose 0 of 78.
- **T2 nukta draws (both types):** after NFC, each noisy prompt is the same as its clean prompt, for
  all three models (invisible: 1.00). All draws of the other T2 noise types are visible
  (invisible: 0.00).

## 4. Models and settings

- Bwen-8B set: Qwen3-8B-Base (parent), Bwen-8B-Stage1, Bwen-8B (final). Revisions as pinned in
  `configs/models.yaml`. The Bwen tokenizer code loads `Qwen/Qwen3-8B`; its commit is recorded there.
- Kaggle 2 × T4, float16, batch size 1. Each model is split over both GPUs (`--device split`) and
  loaded one shard at a time. The local xLSTM layers of the byte models compute in float32
  (`float32_xlstm`). In the smoke test: no inf or NaN, and the same answers as bfloat16 on 25 of 25
  prompts per model. transformers 4.57.3, xlstm 2.0.4.
- Prompts and decoding as in the 1B main runs: 4 clean shots of the same slot (shot seed 13), copy
  mode, greedy decoding, stop at a newline, output budget 2 × gold bytes + 8, gold scoring on. T2:
  the span and the shot answers are shown in square brackets, and the brackets are removed from the
  prediction before scoring.
- Command for each task and model:
  `scripts/run_eval.py --config configs/<task>_main.yaml --offset 100 --triplets bwen8b --roles <role>
  --device split --dtype float16 --shard-dir <folder> --output-dir results/main_8b`.
- The run is not valid if a record has a different revision, a dtype other than float16, or fewer
  than 2 GPUs.

## 5. Metric

- **Primary: NFC exact match (`em_nfc`).** The prediction (brackets removed, spaces at the ends
  removed) and the gold are equal after NFC. In T1 it is equal to strict EM, because NFC changes no
  T1 text. In T2 it does not count the NFC form of the gold as an error, because the 8B models
  cannot write a different form. In the smoke test, all strict-EM errors of Qwen3-8B-Base and
  Bwen-8B on the 42 T2 prompts were this case.
- Strict EM is a secondary metric.

## 6. Predictions

Source: the 1B main runs, with the same items, noise cells and tests. The prediction is: where the
1B test was significant (Holm p < 0.05), the 8B effect has the same sign. Where the 1B test was not
significant, no direction is predicted. All tests are two-sided.

**T1 (10 noise types)**

| ID | Prediction | 1B result |
|---|---|---|
| T1-H1a | Final − parent DiD > 0 for antspeak, random_case, punct_insert, homoglyph and separator_swap. | All five significant and positive (+0.044 to +0.122). Homoglyph and separator_swap had no prediction at 1B. |
| T1-H1b | Final − parent DiD < 0 for repeat. | −0.117, significant. |
| T1-H2 | Stage-1 − parent conditional retention < 0 for all noise types except space_delete. | 9 of 9 significant and negative. |
| T1-H3 | Final − Stage-1 conditional retention > 0 for all noise types except space_delete. | 9 of 9 significant and positive. |

No direction is predicted for family A drop, space_insert, zero_width and space_delete (space_delete:
the 1B effect came from errors on the clean items, `docs/main_t1.md` section 3.6), and for families
B and C space_delete (at 1B, no item changed).

**T2 (4 visible noise types: zero_width, joiner_insert, vowel_split, punct_insert)**

| ID | Prediction | 1B result |
|---|---|---|
| T2-H1 | Final − parent DiD > 0 for joiner_insert. | +0.092, significant (no prediction at 1B). |
| T2-H2 | Stage-1 − parent conditional retention < 0 for zero_width and joiner_insert. | −0.252 and −0.247, significant. |
| T2-H3 | Final − Stage-1 conditional retention > 0 for zero_width and joiner_insert. | +0.274 and +0.331, significant. |

No direction is predicted for family A zero_width (1B: +0.051, Holm p 0.157), vowel_split and
punct_insert, and for families B and C vowel_split and punct_insert.

The 8B results can be different from the 1B results, for these reasons:

- Qwen3-8B-Base is a much stronger model. If its clean accuracy is near 1.0, the noise can have a
  smaller effect on it.
- In the smoke test, the 8B models often removed the inserted spaces from IDs. In copy mode, this is
  an error.
- The Bwen models used the same training recipe as the Bolmo models, but their parent is different.

A null result or an opposite result is a possible outcome, and we will report it.

## 7. Tests

- Script: `scripts/confirmatory_8b.py --task t1` and `--task t2`. The frozen 1B scripts do not change.
- Three families for each task:
  - **Family A:** final − parent DiD, one test per noise type.
  - **Family B:** Stage-1 − parent conditional retention, on the items that both models answer
    correctly when clean.
  - **Family C:** final − Stage-1 conditional retention.
- T1: 10 tests per family. T2: 4 tests per family (the nukta cells are not tested; see below).
- Paired bootstrap over items (10,000 resamples), 95% CI, two-sided p. If an item has several draws
  (homoglyph), the draws are averaged for each item. Holm correction within each family (6 families),
  α = 0.05.
- **The T2 nukta cells are a check, not a test.** After NFC, their prompts are the same as the clean
  prompts, so their DiD and retention are 0 by construction. For each model, the script gives the
  number of nukta draws with the clean prediction, and the largest difference in gold NLL. Expected:
  all draws, and a difference of 0. If some draws are different, we report them, and the nukta cells
  become a secondary analysis (no test).
- The script also checks the design: the three pinned models, float16 on 2 GPUs, copy mode with
  clean shots, items 100–999 (900 items), the noise cells of the config, the expected number of
  records per model (T1 6,665, T2 3,038), and no duplicate records. The design check passed on the
  smoke records (with the item and count checks off).

## 8. What counts as support

- A prediction is supported for a noise type if the estimate has the predicted sign and its
  Holm-corrected p < 0.05.
- A prediction for several noise types is reported as "supported for k of n".
- Expected precision: on the same items at 1B, the 95% CI half-widths of the final − parent DiD were
  ±0.020 to ±0.045 (T1) and ±0.032 to ±0.050 (T2). At 8B they can be different, because the accuracy
  levels are different.
- We report every test, also the tests that do not support a prediction.

## 9. Secondary analyses (not confirmatory)

- The same tests with strict EM, `contains` and normalized EM.
- T2: the number of strict-EM errors that are only the NFC form of the gold.
- Gold scoring: bits per byte, and tf_em. For subword models, tf_em has a changed definition: the
  last gold token can be a prefix of the greedy token, because the Qwen tokenizer joins `]` and the
  newlines after it into one token (`subword_tf` in `src/bytebench/models.py`). In the smoke test,
  Qwen3-8B-Base had tf_em 0 on all T2 prompts because of this. tf_stop is reported for the byte models
  only: for subword models, it depends on how the tokenizer joins `]` and the newline.
- Failure types for each model and noise type. T1: how often a model removes the noise from the ID
  (it writes the clean form: the "normalized" type), first for space_insert and antspeak.
- Input length: subword tokens against bytes, for clean and noisy input.
- 1B and 8B: the 8B estimates next to the 1B estimates (same items, noise cells and tests). For T2,
  the 1B results also with NFC exact match. Descriptive only (see section 1).
- RQ4 at 8B: the T2 DiDs next to the T1 DiDs for zero_width 0.1 and punct_insert 0.1. Descriptive
  only.
- The tests without the 15 smoke items (section 2).
- T2: the 78 clean items with precomposed nukta letters in the gold. The 8B accuracy on these items
  (the 8B models read the decomposed form), next to the 1B result (`docs/main_t2.md` section 3.4).

## 10. Compute plan

Prompts per model: T2 3,038, T1 6,665. The estimates come from the smoke test (`docs/smoke_8b.md`,
section 5).

| Kernel | Jobs | Estimate |
|---|---|---|
| `bytebench-8b-parent` | Qwen3-8B-Base: T2, then T1 | 4.6 h |
| `bytebench-8b-t2-stage1` | Bwen-8B-Stage1: T2 | 4.4 h |
| `bytebench-8b-t2-final` | Bwen-8B: T2 | 5.1 h |
| `bytebench-8b-t1-stage1` | Bwen-8B-Stage1: T1 | 5.4 h |
| `bytebench-8b-t1-final` | Bwen-8B: T1 | 5.9 h |

- Total: approximately 25.5 GPU-hours, plus approximately 5 minutes to load each model. The 1B
  estimates were 35–40% too low, so plan for up to 36 GPU-hours. The T1 times come from only 33
  prompts.
- Each kernel runs one model at a time, because each model uses both GPUs. The kernels are in
  `kaggle/main_8b/` (`prepare.py` writes one folder for each kernel). The Kaggle quota is
  approximately 30 GPU-hours per week for each account. Thus the kernels can run on two accounts,
  or over two weeks. Account (chosen by the student): `hiteshfigureout`.
- No new prompt starts after 11 hours (Kaggle stops a kernel after 12 hours). If a kernel does not
  finish, a new kernel continues from its records (`prepare.py --resume`).
- The kernels can run in any order. The tests run when all five kernels have finished.

## 11. Deviations

None.

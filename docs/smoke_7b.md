# Smoke test: the Bolmo-7B set on Kaggle 2 × T4

Date: 5–6 November 2026. Kaggle kernels `hiteshfigureout/bytebench-smoke-7b` (`kaggle/smoke_7b/`) and
`bytebench-smoke-7b-dtype` (`kaggle/smoke_7b_dtype/`, `scripts/smoke_7b_dtype.py`). Results:
`results/smoke_7b`, `results/smoke_7b_dtype` (not in git).

**Question:** can the Bolmo-7B set (Olmo-3-1025-7B, Bolmo-7B-Stage1, Bolmo-7B) run on Kaggle's free 2 × T4, and
in which dtype?

**Answer: yes, in float16**, with the set-up of the Bwen-8B runs. All nine jobs of the smoke test exited with
code 0 (0.90 hours).

**Only pilot items ran** (T1 `t1-00000`–`t1-00004`, 38 prompts; T2 `t2-00000`–`t2-00009`, 34 prompts). No
main-run item was seen before the preregistration, unlike the 8B smoke test.

## 1. Set-up and timing

Float16, one model split over both T4s, shard-by-shard loading, gold scoring, as in the Bwen-8B main runs.

| Model | s per prompt, T1 | s per prompt, T2 | Estimate, T1 (6,665 prompts) | Estimate, T2 (3,038 prompts) |
|---|---|---|---|---|
| Olmo-3-1025-7B | 0.96 | 1.69 | 1.8 h | 1.4 h |
| Bolmo-7B-Stage1 | 2.94 | 5.59 | 5.4 h | 4.7 h |
| Bolmo-7B | 2.18 | 3.79 | 4.0 h | 3.2 h |

Total: about 20.6 GPU-hours, plus up to 10 minutes to load a model for each job. The T1 and T2 times come from
38 and 34 prompts only.

Memory after loading: about 7.6 + 7.7 GB of 15.6 GB per GPU; peak 7.9 GB per GPU.

## 2. Tokenizers

All three tokenizers leave the T2 noise visible (invisible: 0.00 for all six noise types, also both nukta
types). So, unlike at 8B, the nukta cells can be tested at 7B, and the metric can be strict EM, as at 1B.

## 3. Dtype

The first smoke test found different answers in float16 and bfloat16 for the byte models:

| Model | Same answers, float16 and bfloat16 (20 T1 prompts) | Largest gold-NLL difference | Strict EM, float16 / bfloat16 |
|---|---|---|---|
| Olmo-3-1025-7B | 20 of 20 | 0.04 | 0.85 / 0.85 |
| Bolmo-7B-Stage1 | 16 of 20 | 10.84 | 0.20 / 0.15 |
| Bolmo-7B | 18 of 20 | 18.95 | 0.70 / 0.70 |

At 8B the two dtypes gave the same answers on 25 of 25 prompts per model. The differences are mostly on one item,
`t1-00000`, which has the longest prompt.

The dtype check (`scripts/smoke_7b_dtype.py`) ran the 72 pilot prompts again:

| Check | Bolmo-7B-Stage1 | Bolmo-7B |
|---|---|---|
| Float32, the reference | **Does not fit.** The weights take 15.16 + 15.39 GB of 15.64 GB per GPU; out of memory on the first prompts | The same |
| Float16: inf/NaN after each layer | 0 | 0 |
| Float16: largest activation (limit 65,504) | 684 | 201 |
| Float16 run again: same answers | 72 of 72, gold-NLL difference 0.0 | 72 of 72, gold-NLL difference 0.0 |

**Decision: float16.** It has no overflow, it is deterministic, and it has more precision than bfloat16 (which would
also take about 2.3 times as long: about 47 GPU-hours).

**What this does not show.** Without float32 we cannot show that float16 gives the float32 answers. At 1B, float16
and float32 gave the same answers on 42 of 42 prompts (`docs/smoke_8b.md`). The byte models' answers on some long
prompts change with small numeric differences, so the 7B results have this limit, and the paper must say so.

## 4. Accuracy on the smoke prompts (not a result)

| Model | T1 clean | T1 noisy | T2 clean | T2 noisy |
|---|---|---|---|---|
| Olmo-3-1025-7B | 1.000 | 0.788 | 1.000 | 1.000 |
| Bolmo-7B-Stage1 | 0.600 | 0.394 | 1.000 | 0.917 |
| Bolmo-7B | 1.000 | 0.758 | 1.000 | 1.000 |

These are 5 and 10 items. No prediction comes from them. T2 may be near the ceiling for the parent and the final
model.

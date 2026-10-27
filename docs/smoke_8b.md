# Smoke test: the Bwen-8B set on Kaggle 2 × T4

Date: 27 October 2026. Kaggle kernel `hiteshfigureout/bytebench-smoke-8b`, versions 1–3
(`kaggle/smoke_8b/`, `scripts/smoke_8b.py`). Results: `results/smoke_8b/run1`–`run3` (not in git).

**Question:** can the Bwen-8B set (Qwen3-8B-Base, Bwen-8B-Stage1, Bwen-8B) run on Kaggle's free
2 × T4 instead of a rented Ampere GPU?

**Answer: yes**, in float16, with one model split over both GPUs, a small float16 fix for the byte
models, and shard-by-shard loading. The three runs below show how each problem was found and fixed.

## Set-up

| Item | Value |
|---|---|
| Device | Kaggle 2 × Tesla T4 (15.6 GB each), torch 2.11.0+cu128, transformers 4.57.3 |
| Split | `load_model(device="split")`: the 36 global decoder layers are divided over the two GPUs (Bwen: 14 + 22, Qwen3: 15 + 21); the local encoder, local decoder and LM head stay on GPU 0, because Bwen's `generate()` keeps its state there |
| Dtype | float16 (a T4 has no bfloat16 hardware; bfloat16 runs emulated) |
| Items | The first main-run items: T2 `t2-00100`–`t2-00109` (42 prompts), T1 `t1-00100`–`t1-00104` (33 prompts); copy mode, gold scoring |
| Checks | Largest activation and inf/NaN after each layer; float16 against bfloat16 on the first 14 T2 and 11 T1 prompts |

## 1. Run 1

| Check | Result |
|---|---|
| The split itself (Bolmo-1B parent and final, float32, split over 2 GPUs) | **Identical** to the T2 main run (one GPU per model): 42 of 42 raw outputs, gold NLL difference 0.0 |
| Bolmo-1B parent, float16 | Same answers as float32 (42 of 42) |
| Bolmo-1B final, float16 | **Failed**: the gold scoring produced no output |
| Qwen3-8B-Base, float16 | Works (results in section 4) |
| Bwen-8B, Bwen-8B-Stage1 | **Not run**: `/tmp` became read-only during the 33 GB download of Bwen-8B; the kernel log was empty |

**Cause of the float16 failure.** Bolmo's xLSTM layers set the forget-gate pre-activation at the
sequence start to −100,000 (`modeling_bolmo.py`, `BolmoXLSTMLayer._original_forward`). Float16
cannot hold this value (maximum 65,504): it becomes −∞, and the cumulative gate sums give NaN. The
mLSTM kernels compute in the dtype that they receive. Float32 and bfloat16 can hold the value.

**Fixes for run 2:**

- `float32_xlstm` (in float16 only): the gate pre-activations and the mLSTM kernel of the local
  xLSTM layers run in float32; their output goes back to float16. The global layers do not change.
  Test on one random-weight layer (CPU): finite outputs, largest difference to float32 0.0024.
- `load_streamed`: the model is built with empty weights, and the checkpoint is loaded one shard
  at a time straight to the GPUs; each shard file is deleted after use. The disk holds about 5 GB
  instead of 33 GB. On a tiny Qwen3 model, the logits are identical to `from_pretrained`.
- Xet downloads off; `df` output in `summary.json`; a copy of the log in `/kaggle/working`.

## 2. Run 2

| Check | Result |
|---|---|
| Bolmo-1B final, float16 with the fix | **Same answers as float32**: 42 of 42, largest gold-NLL difference 0.015; 2.8 s per prompt (float32 split: 4.0 s) |
| Bolmo-1B parent, float16 (streamed loading) | Same answers as float32: 42 of 42 |
| Bwen-8B, Bwen-8B-Stage1: loading | Works: 4.6–5.3 minutes (download included), 8.2 + 8.5 GB per GPU |
| Bwen-8B, Bwen-8B-Stage1: gold scoring | **Failed**: "791 forced ends and 777 input ids for 767 + 24 bytes" |

**Cause.** The Bwen tokenizer applies NFC (from the Qwen tokenizer). A precomposed nukta letter
(3 bytes) becomes two characters (6 bytes), so the model reads more bytes than the UTF-8 length of
the prompt. The forced decoding assumed that the two are equal. **Fix:** count the bytes from the
encoded input and compare the forced output with the decoded gold (the form that the model reads).
Checked with the Bwen tokenizer: the test prompt has 41 UTF-8 bytes and 44 bytes after NFC.

## 3. Run 3

Both Bwen models worked (section 4).

## 4. Results (float16)

| Model | Memory after load / peak (GB, GPU 0 + GPU 1) | Largest activation | inf/NaN | Same answers as bfloat16 | Time per prompt, T2 / T1 |
|---|---|---|---|---|---|
| Qwen3-8B-Base | 8.3 + 8.1 / 9.0 + 8.2 | 10,096 | 0 | 25 of 25 | 2.3 s / 1.5 s |
| Bwen-8B-Stage1 | 8.2 + 8.5 / 8.4 + 8.6 | 12,232 | 0 | 25 of 25 | 5.2 s / 2.9 s |
| Bwen-8B | 8.2 + 8.5 / 8.4 + 8.6 | 10,648 | 0 | 25 of 25 | 6.1 s / 3.2 s |

- The largest activations are at most 19% of the float16 maximum (65,504).
- bfloat16 (emulated on the T4) is 1.7–2.8 times slower than float16. Its answers are the same.
- Times include gold scoring and a small overhead from the activation monitor.

**Accuracy on the smoke prompts (not a result; 10 T2 and 5 T1 items):**

| Model | T2 strict EM | T2 EM against NFC(gold) | T1 strict EM | 1B model, same prompts: T2 / T1 |
|---|---|---|---|---|
| Qwen3-8B-Base | 0.738 | 1.000 | 0.758 | 0.929 / 0.848 |
| Bwen-8B-Stage1 | 0.714 | 0.952 | 0.576 | 0.762 / 0.394 |
| Bwen-8B | 0.738 | 1.000 | 0.727 | 0.857 / 0.879 |

## 5. Points for the 8B preregistration

1. **NFC scoring in T2.** The Qwen tokenizer applies NFC to the input, and Bwen inherits it. Thus
   the three 8B models cannot see, and cannot write, the non-NFC form of a span. All T2 strict-EM
   errors of Qwen3-8B-Base and Bwen-8B on the smoke prompts are this case (11 of 42 prompts): the
   answer is exactly the NFC form of the gold. Strict EM against the text as written measures the
   tokenizer, not robustness. Options: score against NFC(gold), or remove the items with a non-NFC
   gold.
2. **Nukta noise is invisible at 8B.** All 4 nukta draws per model gave exactly the clean output
   (same input length, same gold NLL). In the 8B run, the nukta DiDs must be 0; this is a check, not
   a test.
3. **tf_em of the subword parent in T2.** Qwen3-8B-Base has tf_em 0 on all T2 prompts, although
   its answers are correct. Its tokenizer joins `]` with the newlines after it into one token, so
   the greedy token after the gold is not the scored `]` token. The definition of tf_em for
   subword models must allow this (for example, accept a greedy token that starts with the gold
   token's text). The byte models are not affected (tf_em 0.95–1.00).
4. **Spaced-out IDs in T1.** On the 5 T1 items, the 8B models often remove spaces from noisy IDs
   (for example `1 3 3 0 2 3` → `133023`). Their T1 strict EM is lower than that of the 1B models on
   the same prompts. This is a model behaviour, not a pipeline problem.
5. **Compute.** From the times in section 4, at the main-run item counts:

   | Run | Prompts per model | Parent | Stage 1 | Final | Total |
   |---|---|---|---|---|---|
   | T2 (900 items) | 3,038 | 1.9 h | 4.4 h | 5.1 h | 11.4 h |
   | T1 (900 items) | 6,665 | 2.7 h | 5.4 h | 5.9 h | 14.1 h |

   Each model loads in about 5 minutes. One kernel can run at most 12 hours, so each model (or two
   short models) needs its own kernel. T1 and T2 together need about 25.5 GPU-hours: most of one
   account's weekly Kaggle quota (approximately 30 hours), or less than one week with two accounts.
   The T1 times come from only 33 prompts.
6. **Latency (Phase 4)** still needs an Ampere GPU: the T4 times include the split and the
   activation monitor, and float16 on a T4 is not a deployment setting.

# Preregistration: patch-vector swap on digit strings

**Status: FROZEN on 6 December 2026** (approved by the student; annotated git tag `prereg-patch-swap`, together with
`src/bytebench/swap.py`, the swap option of `scripts/run_eval.py` and `src/bytebench/runner.py`,
`scripts/confirmatory_patch_swap.py` and `kaggle/patch_swap/`). Do not change the predictions, the primary tests or
the settings. Record any deviation in section 12.

The predictions in section 6 were written on 6 December 2026, after the pilot of section 8 (smoke items, Bolmo-1B
set) and before any run on a main item.

## 1. Background and question

The string probe found a deficit on plain digit strings in the three sets whose parents group digits (tokens of three
digits from the left): Bolmo-1B copies 102, Bolmo-7B 56 and Blama-8B 117 of 180 strings with 14 to 22 digits; their
parents copy 180. The Stage-1 models copy 0 or 1. The Bwen-8B set, whose parent has one token per digit, has no
deficit. The paper calls segmentation "a supported explanation, not a proven cause".

A first causal design forced other patch boundaries (`docs/preregistration_force_digits.md`). Its smoke test showed
that the models read a patch boundary as a token boundary of the parent: a patch end after the first digit makes the
final model write one digit and stop (49 of 50 strings). Other boundaries thus give the model false information, and
that design was abandoned before any main run.

This design keeps the model's own boundaries and changes what the Transformer reads. In a byteified model, the local
encoder turns each patch into one vector, and the Transformer reads these vectors as its parent read token embeddings
(`local_encoder.out_projection` → the Transformer's input). In a Stage-1 model the Transformer is the parent's,
frozen. The swap replaces the vector of a digit patch by the parent's input embedding of the token with the same
digits (`bytebench.swap`). If the deficit comes from the patch vectors, the swap reduces it; if it comes from a later
part of the model (the Transformer's output, the local decoder or the byte-level path into the decoder), it does not.

- **Q1 (primary):** in the Stage-1 models, does the swap of the digit patches in the prompt raise exact match?
- **Q2:** in the final models, does the swap of the digit patches in the prompt and in the output change exact
  match?
- **Q3:** does the swap of the output patches add to the swap of the prompt patches?

## 2. Data

The items of the string probe: config `configs/strings_main.yaml`, file `data/processed/tp_strings.jsonl`, SHA-256
`7462fca1dc35d813e2f3482fd223fdebc7496b36b167f28e1ac89349af19fa19`. No noise. The kernels build the file and stop if
the SHA-256 is different.

- **Main items:** the 300 plain digit strings of `tp-00150`–`tp-01049` (format `digits`; 60 strings for each length
  6, 10, 14, 18 and 22). "Long": 14, 18 or 22 digits (180 items).
- **Pilot (smoke) items:** the 50 plain digit strings of `tp-00000`–`tp-00149`. The main run does not use them.

## 3. Models and settings

| Set | Byte models | Parent embeddings from | Dtype and device |
|---|---|---|---|
| Bolmo-1B | Bolmo-1B-Stage1, Bolmo-1B | OLMo-2 1B | float32, one T4 |
| Bolmo-7B | Bolmo-7B-Stage1, Bolmo-7B | Olmo 3 7B | float16, split over two T4s |
| Blama-8B | Blama-8B-Stage1, Blama-8B | Llama 3 8B | float16, split over two T4s |

- Revisions as pinned in `configs/models.yaml`. All other settings are those of the probe runs of each set: the copy
  instruction, 4 clean shots of plain digit strings of any length (shot seed 13), greedy decoding, batch size 1, stop
  at a newline, output budget 2 × gold bytes + 8; mLSTM layers in float32. No gold scoring.
- **Parent embeddings:** the input embedding matrix (`model.embed_tokens.weight`) of the pinned parent revision, read
  from its safetensors file, in the dtype of the run. The parents do not run again: their probe records give their
  exact match (1.000 on all 300 plain digit strings in all three sets).
- **Swapped patches:** patches of 1 to 3 ASCII digits whose bytes are one parent token. The table must hold all 1,110
  such strings; the run stops otherwise. All other patches, and all boundaries, stay the model's own.

## 4. Conditions

| Condition | Patches with the parent's embedding |
|---|---|
| `own` | none |
| `swap_in` | the digit patches that end in the prompt (the four shots and the test text) |
| `swap_out` | the digit patches that the model writes |
| `swap_io` | both |

Each byte model runs the four conditions on the 300 main items: 1,200 prompts per model, 2,400 per set. Command for
each model: `scripts/run_eval.py --config configs/strings_main.yaml --offset 150 --where format=digits --triplets
<set> --roles <role> --dtype <dtype> --device <device> --no-score-gold --patch-swap own swap_in swap_out swap_io
--output-dir results/patch_swap`. Each condition writes to `results/patch_swap/<condition>/`.

**Checks.**

1. Before each model, on the first 20 prompts: generation through the swap code with an empty table gives the same
   output as free generation. Otherwise the run stops.
2. Each record holds the numbers of patches and of swapped patches in the prompt and in the output. The analysis
   checks them against the condition (for example, `swap_in`: swaps in the prompt, none in the output).
3. The `own` records are compared with the probe records of the same model; we report the share of equal answers.
   The tests use the records of this run.
4. The run is not valid if a record has another revision, another dtype, or (7B, 8B) fewer than 2 GPUs.

## 5. Metric

Strict exact match (`em_strict`).

## 6. Predictions and tests

Paired bootstrap over items (10,000 resamples, seed 0), 95% percentile interval, two-sided bootstrap p.

### 6.1 Primary family: Stage-1 models (Holm over three tests)

| ID | Model | Contrast on the 300 plain digit strings | Prediction |
|---|---|---|---|
| P1 | Bolmo-7B-Stage1 | EM(`swap_in`) − EM(`own`) | > 0 |
| P2 | Bolmo-1B-Stage1 | EM(`swap_in`) − EM(`own`) | > 0 |
| P3 | Blama-8B-Stage1 | EM(`swap_in`) − EM(`own`) | > 0 |

A prediction is supported if the estimate is above 0 and its Holm-adjusted p < 0.05.

### 6.2 Final models: equivalence (one test per model, margin 0.05)

| ID | Model | Contrast on the 300 plain digit strings | Prediction |
|---|---|---|---|
| E1 | Bolmo-7B | EM(`swap_io`) − EM(`own`) | 95% interval inside [−0.05, +0.05] |
| E2 | Bolmo-1B | EM(`swap_io`) − EM(`own`) | the same |
| E3 | Blama-8B | EM(`swap_io`) − EM(`own`) | the same |

### 6.3 Analyses without a prediction

- Q3: EM(`swap_io`) − EM(`swap_in`) and EM(`swap_out`) − EM(`own`) for each byte model.
- All contrasts by length, and on the long strings only.
- **Gap closure** for each Stage-1 model: (EM(`swap_in`) − EM(`own`)) / (EM(parent) − EM(`own`)), with a bootstrap
  interval.
- The position of the first wrong digit in each condition, and the kinds of wrong answers.

### 6.4 Why these predictions, and how they can fail

- Pilot (section 8): in Bolmo-1B-Stage1 the swap of the prompt digit patches raised exact match from 15 to 27 of 50
  smoke strings (10 digits: 5 → 10 of 10; 14 digits: 0 → 7 of 10). The swap of the output patches alone changed
  nothing (15 of 50). In Bolmo-1B the swap changed nothing (41 → 40 of 50).
- The patch vectors of both 1B models are close to the parent's embeddings (mean cosine: Stage 1 0.98 for
  non-digit and 0.99 for three-digit patches; final 0.96 and 0.94), so the swap stays close to what the
  Transformer reads. But only 76% (Stage 1) and 79% (final) of the three-digit patch vectors have the right parent
  token as their nearest parent embedding.
- **The predictions can fail.** The pilot used 50 smoke items of one set. Bolmo-7B-Stage1 and Blama-8B-Stage1 fail
  already at 10 digits, and their final models fail at other lengths than Bolmo-1B; a swap can help them more or
  less. The final models trained their Transformer with their own patch vectors for 39.3B tokens, so the parent's
  embeddings can fit them less well.

## 7. How we will read the results (written before the run)

1. P supported for a Stage-1 model: the patch vectors of the digits cause a part of its deficit. The gap closure
   gives the size of this part.
2. P not supported: the test does not show that the patch vectors cause the Stage-1 deficit.
3. E supported for a final model: in this model, the patch vectors of the digits do not cause the deficit; it comes
   from a later part of the model. The paper must then not explain the final models' deficit by the patch vectors.
4. E not supported with an estimate above +0.05: the patch vectors cause a part of the final model's deficit.
5. E not supported with an estimate below −0.05: the parent's embeddings do not fit this final model; the test is
   not informative for it.

In all cases, the paper keeps segmentation as the frame of the result; this study only says where in the byte
interface the failure occurs. The study does not test the local decoder directly.

## 8. Pilot (before the predictions)

6 December 2026, Mac GPU (MPS, float32), the 50 smoke items of the Bolmo-1B set, an exploratory script with the swap
code of `src/bytebench/swap.py` (`results` not in git). Exact match:

| Model | `own` | `swap_in` | `swap_out` | `swap_io` | All parent-token patches swapped, prompt and output |
|---|---|---|---|---|---|
| Bolmo-1B-Stage1 | 15 | 27 | 15 | 28 | 28 |
| Bolmo-1B | 41 | 40 | 40 | 40 | 40 |

By length (Stage 1, `own` → `swap_in`, of 10 each): 6 digits 10 → 10, 10 digits 5 → 10, 14 digits 0 → 7, 18 and 22
digits 0 → 0. With the swap, the first wrong digit of Stage 1 on the long strings is still mostly at index 12 (18 of
23). Bolmo-1B fails mostly on the strings of 22 digits in all conditions (first wrong digit at index 15 or 16).
Swapping every patch that is a parent token, in the prompt and in the output, gave the same results as swapping only
the digit patches.

The own outputs equal those of the forced-boundary smoke test (Stage 1: 15 of 50, Bolmo-1B: 41 of 50).

**Smoke check of the run code, 6 December 2026.** `scripts/run_eval.py --patch-swap` (the code of section 4) ran
the same 50 smoke items for both 1B byte models on the Mac GPU (`results/patch_swap_smoke`, not in git). The swap
check passed for both models on 20 prompts; the parent table held 1,110 digit pieces. Exact match was the same as in
the pilot in all eight runs. `scripts/confirmatory_patch_swap.py --smoke` found no design problem. The tokenizers of
Olmo 3 7B and Llama 3 8B also have all 1,110 digit pieces as single tokens.

## 9. Compute plan

| Kernel | Jobs | Estimate |
|---|---|---|
| `bytebench-swap-1b` | the two 1B byte models, one T4, float32 | about 0.8 h |
| `bytebench-swap-7b` | the two 7B byte models, two T4s, float16 | about 2.5 h |
| `bytebench-swap-blama` | the two Blama-8B byte models, two T4s, float16 (needs a Hugging Face token with access to Llama 3) | about 2.5 h |

No new prompt starts after 11 hours; a kernel with the output of an earlier kernel as input continues from its
records. Before an upload, check the active Kaggle account.

## 10. Analysis

`scripts/confirmatory_patch_swap.py --results results/patch_swap` writes the tests, the checks of section 4 and the
tables of section 6.3.

## 11. What we will report

- The three tests of 6.1 and the three of 6.2, also the tests that do not support a prediction.
- Exact match for every model, condition and length; the gap closure; the position of the first wrong digit.
- The checks of section 4.
- The forced-boundary smoke result stays exploratory (`docs/preregistration_force_digits.md`, section 8).

## 12. Deviations

Written on 7 December 2026, after the runs. Results: `docs/main_patch_swap.md`.

- No change of the predictions, the tests, the items or the settings.
- 1B kernel: the first version stopped after 0.07 h, because the download of Bolmo-1B-Stage1 from Hugging Face timed
  out before any prompt ran. Version 2 of the same kernel ran the same two commands with the same code build
  (`build-20ecf82933b2`).
- E2: the estimate (+0.050) equals the margin. Section 7 has no rule for this case; `docs/main_patch_swap.md`
  (section 6) reports the result as it is.

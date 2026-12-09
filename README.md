# bytebench

This project tests byte-level LLMs against their subword parent models on messy text.
The first task (T1) uses Indian-format identifiers in English and Hinglish sentences.

The research report is in `reports/Byte level LLMs on messy text.md`.

## Design

Ai2 made byte-level versions of four subword models. Each set has three models:

| Role | What it is |
|---|---|
| `parent` | The original subword model. |
| `stage1` | The parent Transformer (frozen) with a new byte interface. |
| `final` | The Stage-1 model after more training on all weights. |

- Parent compared with Stage 1 shows the effect of the byte interface.
- Stage 1 compared with final shows the effect of the additional training.

## Results of the checks (13 October 2026)

### Step 1: Nature paper

- Minixhofer et al., "Retrofitting language models to operate over bytes", *Nature* (2026), doi:10.1038/s41586-026-11111-4.
- Received 13 February 2026. Accepted 1 September 2026. Open access.
- Local copy: `docs/papers/minixhofer2026_bolmo_nature.pdf`. Key facts are in `docs/research_plan.md`, section 4.

### Step 2: Model names

The correct repository names are `allenai/Llama-3-Blama-8B` and `allenai/Llama-3-Blama-8B-Stage1`.

- The old names `allenai/Llama-B-8B` and `allenai/Llama-B-8B-Stage1` redirect to the new names.
- Blama is not gated. But its tokenizer loads `meta-llama/Meta-Llama-3-8B`, which is gated.
- To use Blama, accept the Llama 3 license on Hugging Face. Then log in with `hf auth login`.

To do the check again, run `python scripts/check_repos.py`.

### Step 3: T4 GPU and Mac GPU (complete)

A T4 GPU has compute capability 7.5. Triton officially supports only 8.0 and higher. We tested the Bolmo-1B set (`scripts/smoke_test.py`) on a Kaggle T4 and on the Mac GPU (MPS).

| Device | Kernels | Result |
|---|---|---|
| Kaggle T4, torch 2.11, Triton 3.6 | Triton | All three models operate. |
| Kaggle T4 | Native (PyTorch) | All three models operate. Outputs are the same as with Triton. |
| Mac M2 Pro, MPS | Native (automatic, no CUDA) | All three models operate. Outputs are the same as on the T4. |

- Each model uses approximately 6.1 GB in float32.
- On the T4, one answer takes 0.47–0.96 s. On MPS, it takes 0.69–1.49 s.
- **Stage 1: batched output is different from single output** (on both devices). Keep `batch_size: 1`.
- **Stage 1 copies long IDs less accurately than its parent.** This is a model property, not a bug: a teacher-forcing test shows the same errors.
- Do not use T4 or MPS times as latency results.

Results: `results/kaggle_smoke/`, `results/smoke_bolmo1b_mps*.json`.

### Tokenizer check (`scripts/inspect_tokenizers.py`)

- The Qwen tokenizer applies NFC normalization. Bwen uses the Qwen tokenizer first, so Bwen also applies NFC.
- Thus precomposed and decomposed nukta letters give the same input to Qwen3-8B-Base and to Bwen-8B.
- The dolma2 tokenizer (OLMo, Bolmo) has no normalizer. These models see the difference.
- Bolmo also adds subword embeddings at each byte. Thus Bolmo is not fully free of the subword vocabulary.

## Project structure

```
configs/
  models.yaml            Model sets (parent, stage1, final)
  experiment.yaml        Noise types, rates, seeds, prompt and output budget
src/bytebench/
  schema.py              Example record (left + span + right) and JSONL files
  specs.py               Model specs (no torch import)
  data/identifiers.py    T1 data: 9 types of synthetic Indian identifiers
  perturb/               Noise functions and the validity filter
    synthetic.py         ByT5 and BLT noise: drop, repeat, antspeak, case
    formatting.py        Spaces, separators, punctuation
    unicode_noise.py     Look-alike letters, fullwidth forms, zero-width spaces, dashes
    devanagari.py        Nukta forms, ZWJ/ZWNJ, split vowels, NFD
    hinglish.py          Attested romanized spellings, change to Devanagari script
  prompts.py             Few-shot prompts with the same clean examples for all models
  models.py              Model loading, output byte budget, xLSTM kernel switch, timing
  runner.py              Evaluation loop; continues from the last saved record
  metrics.py             Strict and normalized exact match, character error rate
  stats.py               Bootstrap, difference-in-differences, McNemar, Holm
scripts/
  check_repos.py         Step 2: names, licenses, gating, sizes
  inspect_tokenizers.py  Units and hidden perturbations for each model
  smoke_test.py          Step 3: load and run each model on this GPU
  build_data.py          Make the clean and perturbed T1 data
  run_eval.py            Run the models
  analyze.py             Make the tables and the paired tests
tests/                   Unit tests (no GPU necessary)
```

## Setup

### On your computer (CPU only)

You can make the data, run the tests, and examine the tokenizers. You cannot run Bolmo, because its xLSTM code needs Triton.

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[dev]" "transformers==4.57.3"
.venv/bin/python -m pytest -q
.venv/bin/python scripts/build_data.py
```

### On Colab or Kaggle (GPU)

1. Put this folder on GitHub or Google Drive.
2. Start a GPU session. Use Python 3.11 or higher.
3. Run these commands:

```bash
pip install -q -e ".[gpu]"
python scripts/smoke_test.py --triplet bolmo1b
```

4. Read the `VERDICT` lines at the end of the output.

To run it as a Kaggle kernel from this computer:

```bash
python scripts/kaggle_code.py              # upload the code; waits until Kaggle has processed it
kaggle kernels push -p kaggle/smoke        # start the T4 kernel
kaggle kernels output hiteshfigureout/bytebench-smoke-t4 -p results/kaggle_smoke
```
5. If the Triton kernels failed, use `--mlstm-backend native` in all later runs.
6. If batched output is different from single output, keep `batch_size: 1`.

## Procedure

1. Make the data:

   ```bash
   python scripts/build_data.py
   ```

2. Do a small pilot run first:

   ```bash
   python scripts/run_eval.py --limit 50 --seeds 0 --modes copy
   ```

3. Make the tables and the paired tests:

   ```bash
   python scripts/analyze.py --task t1_identifiers
   ```

4. Read `results/t1_identifiers/comparisons.csv`. A positive DiD value means that the second model loses less accuracy.

Note: The full T1 set has 36,256 perturbed items. Each item runs in two modes on three models. Do the pilot first.

## Rules for a fair comparison

- All models get the same output budget in UTF-8 bytes. For byte models, `max_new_tokens` counts bytes, not tokens.
- All models get the same clean few-shot examples and the same prompt.
- Measure latency on one Ampere GPU (A100 or L4) only.
- Within one model set, use the same dtype for all models.
- Noise draws that do not change the text are removed.

## Results

- Pilot (100 items): `docs/pilot_t1.md`.
- T1 main run (900 new items, preregistered): `docs/main_t1.md`. Bolmo-1B loses less exact-copy accuracy than OLMo-2 1B under 5 of 10 noise types (for example antspeak DiD +0.12), also on the items that both models answer correctly when clean. It loses more when characters are repeated (DiD −0.12). Stage 1 (byte interface only) is less robust than the parent; the Stage-2 training gives the robustness.
- Repeat mechanism: `docs/repeat_mechanism.md`. Bolmo miscounts repeated characters mostly where its patches do not follow the parent's tokens (common for letters, rare for digits). An intervention test shows that this is partly causal: with the parent's token boundaries forced, these count errors go down by half; one inverted boundary inside a run causes many errors. For the final model, the parent's boundaries help only in the input and the output together (not in one of them only), so there is no simple fix at inference time. For Stage 1, the parent's input boundaries alone raise strict EM by 0.12 to 0.22 in nine of ten noise cells (antspeak: +0.02).
- Canonical mode v2 (RQ2, 900 new items, preregistered): `docs/main_canonical.md`. When the gold is the clean form of a noisy ID, Bolmo-1B's advantage over OLMo-2 1B is reversed: it keeps 0.018 more of its clean accuracy than the parent in copy mode and 0.024 less in canonical mode (contrast −0.045 [−0.068, −0.022], p = 0.0002; P2 supported). The error analysis (not confirmatory) points to faithful copying: Bolmo-1B gives the noisy ID as written more often (35% against 29% of noisy draws), mostly for Cyrillic look-alike characters and changed separators.
- T2 Devanagari main run (MASSIVE hi-IN spans, 900 items, preregistered): `docs/main_t2.md`. In Devanagari, Bolmo-1B is not more robust than OLMo-2 1B in general. For inserted zero-width characters the two models are the same (DiD +0.051, not significant; H1 not supported); for ZWJ/ZWNJ in conjuncts the byte model is a little better (+0.092). For precomposed nukta letters (U+0958–U+095F) it is much worse (−0.303): it drops the vowel sign or virama before the letter, also in clean text. The Stage-1 loss and the Stage-2 recovery of T1 replicate for the invisible characters.
- Segmentation (exploratory, 13 November 2026): `docs/exploratory_segmentation.md`. The copy errors of the byte models follow the digit tokens of the parent. OLMo-2 and Olmo 3 group digits; Qwen3 has one token per digit. Bolmo-7B copies 1 of 49 clean 18-digit order IDs (parent: 49); Bwen-8B copies all. Repeated digits cause no loss at 8B; repeated letters cause a loss in all three sets.
- String probe (no noise, 900 new items per model, preregistered): `docs/main_digits.md`. On 180 plain digit strings of 14 to 22 digits, Bolmo-7B copies 56 and Bolmo-1B copies 102; their parents copy all 180 (final − parent −0.689 and −0.433). Bwen-8B and its parent copy all 180. With a hyphen after every four digits the deficit disappears. All seven predictions are supported. The Stage-1 models copy 0 (7B), 1 (1B) and 179 (8B) of the 180 strings.
- Bfloat16 check of the 7B set (preregistered): `docs/main_digits.md`, section 7. The repeat disadvantage, the nukta disadvantage and the digit-string deficit of Bolmo-7B hold in bfloat16, the dtype of the released models.
- String probe on the Blama-8B set (preregistered after the first probe): `docs/main_blama.md`. The Llama 3 tokenizer splits digit strings into tokens of three digits, as the OLMo tokenizers do. Blama-8B copies 117 of the 180 plain digit strings of 14 to 22 digits; its parent copies all 180 (final − parent −0.350 [−0.422, −0.283]). With hyphens the deficit disappears. All three predictions are supported, and the deficit holds in bfloat16 (−0.383 [−0.456, −0.317]). Thus the deficit occurs in two parent families that group digits, and at 8B with one tokenizer but not with the other. Blama needs access to the gated repository `meta-llama/Meta-Llama-3-8B`; `scripts/kaggle_token.py` gives a Kaggle kernel a token for it.
- String probe on the TFree-HAT models (preregistered after the Blama-8B probe): `docs/main_hat.md`. TFree-HAT is a byte-level recipe whose splitter makes each digit string one word, so its units do not follow a parent's tokens. In bfloat16, TFree-HAT 8B (Llama 3.1 8B converted to HAT) copies 179 of the 180 plain digit strings of 14 to 22 digits and its parent all 180 (−0.006 [−0.017, 0.000], inside the margin of ±0.05); TFree-HAT 7B (no parent) copies all 180. All three predictions are supported. Thus the digit-string deficit belongs to the byteification recipe, not to byte-level models in general; the probe does not show which part of the recipe causes it.
- Data documentation: `docs/dataset_card.md`. License: MIT (`LICENSE`).
- To repeat the confirmatory tests on the main-run results:

  ```bash
  python scripts/confirmatory.py --results results/main_t1/results/main
  python scripts/confirmatory_canonical.py --results results/canonical_v2_main
  python scripts/confirmatory_t2.py --results results/t2_main
  python scripts/confirmatory_digits.py --results results/strings_main
  python scripts/dtype_check_7b.py
  python scripts/confirmatory_blama.py
  python scripts/confirmatory_hat.py
  ```

## Next tasks

- [x] Add a loader for MASSIVE hi-IN (T2, Devanagari slot extraction), and run T2 on the 1B set (`docs/main_t2.md`).
- [x] Change the canonical mode to use noisy shots with clean answers, and preregister it (`docs/main_canonical.md`).
- [ ] Add a loader for Hinglish-TOP (T3). Build a variant lexicon from Dakshina with `VariantLexicon.from_dakshina`.
- [ ] Do the latency runs on an A100 or L4 GPU.

# Research plan

Version 2, 13 October 2026. The phases have no fixed dates; we work at our own pace. Venue dates are in section 6.1 for reference only.

Working title: **Do byte-level LLMs copy better? A matched-pair study of identifiers, Devanagari and Hinglish text.**

## 1. Goal

Find whether byte-level LLMs keep exact-match accuracy better than their subword parents on messy text. Find which part of the byte model causes the difference: the byte interface or the additional training.

The study uses Ai2's byteified models. Each model set has three models:

| Role | Model | What changes from the previous role |
|---|---|---|
| parent | Subword LLM (e.g. Qwen3-8B-Base) | — |
| stage1 | Byte interface, parent Transformer frozen | Only the input and output interface |
| final | All weights trained 39.3B more tokens | Training, including English character exercises |

We do not train models. We only evaluate them.

## 2. Contribution

1. A new exact-match benchmark of messy Indian text: identifiers, Devanagari Unicode variants and Hinglish spelling variants. Each item has two gold answers: the text as written and its clean form.
2. The first robustness evaluation of byteified models. The Nature paper reports no noise or robustness tests. A search of the full text confirms this.
3. A split of each effect into an interface part (parent → stage1) and a training part (stage1 → final).
4. A cost analysis per byte and per second, not per token.

## 3. Research questions and predictions

Write the predictions before the main runs. Do not change them after the results come in.

| RQ | Question | Prediction |
|---|---|---|
| RQ1 | Under ID perturbations, does the byte model lose less copy accuracy than its parent? | P1: The difference-in-differences (DiD) is positive. |
| RQ2 | Is it the same when the gold is the clean (canonical) form? | P2: The advantage is smaller or reversed. |
| RQ3 | Is the effect from the interface or from the training? | P3: Stage 1 was trained to copy the parent's behaviour (Nature paper, "Byteification training procedure"), so stage1 ≈ parent. Most of the effect comes from stage1 → final. |
| RQ4 | Does the script change the effect? | P4: The effect is largest for Roman-script Hinglish edits and smallest for Devanagari. |
| RQ5 | What is the cost? | P5: Byte models cost more per byte. Noise makes subword inputs longer, so the gap is smaller on messy input. |

A null result is also a result. EACL SRW accepts negative results.

## 4. Facts from the Nature paper (verified 13 October 2026)

Source: Minixhofer et al., "Retrofitting language models to operate over bytes", *Nature*, doi:10.1038/s41586-026-11111-4. Received 13 February 2026, accepted 1 September 2026, open access. Local copy: `docs/papers/minixhofer2026_bolmo_nature.pdf`.

- **Table 1, CUTE:** Bolmo 7B 80.9, Olmo 3 7B 54.7, Olmo 3 7B with continued training (CT) 74.6. Bwen 8B 87.2 against Qwen3 8B 66.9. Blama 8B 87.9 against Llama 3 8B 58.3.
- **Table 1, EXECUTE (multilingual):** Bolmo 75.4, Olmo 3 53.8, CT 66.9.
- **The Olmo 3 CT control shows that most of the CUTE gain comes from the data.** The CT model is not on Hugging Face. Thus we cannot separate data from architecture for the final models. The stage1 contrast is our clean architecture test.
- **The character training data is English only** (75M tokens). The paper still found gains on multilingual EXECUTE. This makes the Hindi tests important.
- **No noise, typo, robustness, Hindi or code-mixing evaluation is in the paper.** The gap is real.
- **Instruction-tuned Bolmo** is possible with task arithmetic: add the weight difference of the post-trained Olmo 3 model. This is an optional extension.
- **Code:** `github.com/allenai/bolmo-core`. **Training data:** `allenai/bolmo_mix`.

### Corrections to the research report

1. The Nature numbers are now verified. Cite the Nature paper, not the preprint. (Preprint CUTE: 78.6 / 56.9. Nature: 80.9 / 54.7.)
2. The Llama model name is `allenai/Llama-3-Blama-8B`. The old "Llama-B-8B" names redirect to it.
3. The report says Qwen3 is very poor on Hindi (4.75 tokens per word). Our one-sentence test shows that Qwen3 uses fewer tokens than the OLMo tokenizer (2.71 against 2.44 bytes per token). Measure a larger sample before you use the claim.
4. The Qwen tokenizer applies NFC. Bwen inherits it. Thus nukta variants are invisible to the Qwen3 and Bwen models.

## 5. Compute plan

| Device | Use | Limits |
|---|---|---|
| Mac M2 Pro, MPS, 17 GB | Pilot and accuracy runs for the 1B set (float32, native xLSTM kernels) | One model at a time. Do not use its times as latency results. |
| Kaggle, 2 × T4, approx. 30 GPU-hours per week | 1B accuracy runs; 8B accuracy runs in float16, one model over both GPUs (`docs/smoke_8b.md`) | No bf16 hardware. Triton does not support compute capability 7.5 officially (it works). An 8B model in float32 does not fit. |
| Rented A100 or L4, 2 to 4 days | All latency results (and 8B runs, if Kaggle is too slow) | Cost. Do the runs in one block. |

## 6. Phases

### Phase 0: Set-up and checks

- [x] Make sure that all repositories exist. Record licenses and gating (`scripts/check_repos.py`).
- [x] Examine the tokenizers (`scripts/inspect_tokenizers.py`). Result: Qwen and Bwen apply NFC.
- [x] Make the T1 data: 1,000 clean items, 36,256 perturbed items.
- [x] Read the Nature paper (section 4).
- [x] Run the 1B smoke test on MPS. All three models operate (native kernels).
- [x] Run the 1B smoke test on a Kaggle T4. Triton and native kernels both operate and give the same outputs as MPS.
- [x] Do an arXiv search for new work. No overlap found; see `docs/novelty_check.md`.
- [x] Pin the model revisions (commit hashes) in `configs/models.yaml`. On 7 October 2026 Ai2 changed the config and code of Bolmo-1B and Bolmo-7B, not the weights. `scripts/check_repos.py` warns if a repo moves.

**Exit:** The 1B set gives outputs on at least one device. The revisions are pinned.

### Phase 1: Pilot of T1 on the 1B set

- [x] Add a metric that does not use generation: gold-answer log-probability in bits per byte. For byte models it uses forced decoding, because teacher forcing leaks the next byte.
- [x] Run 100 clean items and all T1 perturbations. Use copy mode and seed 0. Results: `docs/pilot_t1.md`.
- [x] Make sure that clean accuracy is 0.8 or more for all three models. Parent 0.96, final 0.92, Stage 1 0.56 (a model property; Stage 1 uses conditional retention).
- [x] Examine 50 failures by hand. Make sure that the stop rule and the byte budget operate correctly. No pipeline errors found.
- [x] Calculate the first DiD values. Use them to find the number of items for the main runs (`configs/t1_main.yaml`).
- [x] Write the predictions and the primary contrasts in `docs/preregistration.md`. Frozen on 13 October 2026 (git tag `prereg-t1`).
- [x] Do the preregistered T1 main run (900 new items, Kaggle 2 × T4). Results: `docs/main_t1.md`. H1a 3 of 5, H1b, H2 and H3 supported. Canonical mode is at the floor and cannot answer RQ2 with clean shots.
- [x] Analyse the repeat weakness (`docs/repeat_mechanism.md`). Count errors occur where Bolmo's patches do not follow the parent's tokens (+0.195 within character type and run length).
- [x] Intervention test: force the parent's token boundaries on Bolmo and measure the count errors again (`docs/repeat_mechanism.md`). Partly causal: the parent's boundaries halve the final model's count errors on runs with different patching (0.307 → 0.149); one inverted boundary gives misses at 61% of good runs. Predictions 2–4 supported for the final model; prediction 1 not supported.
- [x] Free generation with the parent's token boundaries in the prefill only (`docs/repeat_mechanism.md`). Final: no change in repeat EM (+0.013 [−0.011, +0.039]; prediction 5 not supported), clean unchanged (prediction 6 supported). Stage 1: +0.12 to +0.22 EM in nine of ten noise cells (antspeak +0.02).
- [x] Forced decoding with output-only and input-only forcing (`docs/repeat_mechanism.md`). Final: neither alone helps, only both together (interaction −0.136 [−0.217, −0.052]); predictions 7–8 not supported. Stage 1: the two parts add up; the input part is larger.

**Exit:** DiD with confidence intervals for 3 or more perturbation types.

**Optional output:** a mentorship draft (introduction, design and the pilot table).

### Phase 2: T2, Devanagari

- [x] Write a loader for MASSIVE hi-IN. Change slot annotations into left + span + right items (`src/bytebench/data/massive_hi.py`).
- [ ] Optional: COMI-LINGUA NER for natural mixed-script text.
- [x] Use the Devanagari perturbations: `nukta_precompose`, `nukta_decompose`, `joiner_insert`, `vowel_split`, `zero_width` (`nfd` is not used: on MASSIVE spans it gives the same draws as `nukta_decompose`).
- [x] Record which perturbations are invisible to each tokenizer (`results/t2_tokenizers.json`: none for the 1B set; both nukta types for the Bwen-8B set).
- [x] Run the 1B set. Three pilots (`docs/pilot_t2.md`; the span and the answers are marked with brackets), then the preregistered main run (`docs/preregistration_t2.md`, tag `prereg-t2`; results `docs/main_t2.md`). H1 not supported; H2 3 of 4 and H3 2 of 3 supported (vowel_split has no effect). Not predicted: the byte model is much worse on precomposed nukta letters (DiD −0.303).

**Exit:** T2 results for the 1B set.

### Phase 3: Scale to 8B

- [x] Run the Bwen-8B set (Qwen3-8B-Base, Bwen-8B-Stage1, Bwen-8B). Smoke test `docs/smoke_8b.md`; preregistration `docs/preregistration_8b.md` (tag `prereg-8b`, code build `build-8485721117bd`); main runs on 28 October 2026 on `hiteshfigureout`, 5 kernels, 22.7 GPU-hours; results `docs/main_8b.md`. The 1B advantages do not replicate: T1-H1a 0 of 5 (random_case opposite), T2-H1 opposite (joiner_insert −0.035, from the virama after a nukta in 19 draws); T1-H1b (repeat) supported; T1-H2 and T1-H3 7 of 9, T2-H2 and T2-H3 1 of 2. Not predicted: T1 zero_width +0.241 (the parent removes U+200B from IDs).
- [ ] Run full T1 and T2: final number of items, both modes, 3 seeds.
- [ ] Before that, change the canonical mode: use shots with noisy text and clean answers (the 1B main run with clean shots was at the floor). Write a new preregistration for it.
  - [x] Design: matched shots (each prompt's shots show the same noise as the test item; clean answers in canonical mode, answers as written in copy mode). Each clean item runs once per noise type with the same shots as its noisy draw. Config: `configs/t1_canonical.yaml` (draft).
  - [x] Pilot 1 on t1-00000..t1-00099 (all 4 shots noisy): the noisy shots change the clean baseline; antspeak, drop and repeat are at the floor (`docs/pilot_canonical.md`).
  - [x] Pilot 2 on the same items: 2 noisy + 2 clean shots fix the clean baseline. Pooled RQ2 contrast (conditional retention) −0.027 [−0.117, +0.059].
  - [x] Preregistration (`docs/preregistration_canonical.md`, tag `prereg-canonical`), then the main run on 900 new items t1-01000..t1-01899 (`docs/main_canonical.md`: P2 supported).
- [ ] Do a human check of 150 items. If possible, use two annotators and report agreement.

**Exit:** Full results for two model sets.

### Phase 4: Cost and latency

- [ ] Use one Ampere GPU and batch size 1.
- [ ] Measure prefill and decode time (median and p90 of 100 or more runs, after warm-up), and peak memory.
- [ ] Measure input length: tokens, bytes and patches. Measure how much noise increases the token count and re-segments words (arXiv 2608.26319).
- [ ] Make a plot of accuracy against milliseconds per 100 bytes.

**Exit:** Cost table and Pareto figure.

### Phase 5: Short paper

- [ ] Run the statistics: DiD with bootstrap CIs, McNemar with Holm correction.
- [ ] Write a 4-page paper in the ACL template. Select non-archival.
  - [x] First full draft (ACL long format, 8 pages + appendix; T1, canonical mode and T2 at 1B, the 8B replication, the repeat mechanism): `paper/main.tex`. Build: `cd paper && latexmk -xelatex -outdir=../build/paper main.tex`. Figures and generated tables: `python scripts/make_figures.py` (numbers in `paper/figures/figure_data.json`).
  - [x] Pre-submission review (2 November 2026): reviewer, methodology, literature and reproducibility critiques. Phase A (no GPU) done: exploratory reanalyses (`python scripts/exploratory.py`; `docs/exploratory.md`), corrected claims, deviations appendix, ethics and AI-assistance statements, new citations.
  - [ ] Phase B (Kaggle; a preregistration addendum before each run):
    - [x] Run 1: copy mode with noisy shots on the T1 main items at 1B (`docs/preregistration_noisy_shots.md`, tag `prereg-noisy-shots`; results `docs/main_noisy_shots.md`). The prediction is supported: −0.063 [−0.086, −0.040]. With noisy shots, no noise type that changes the ID has a significant advantage; the repeat disadvantage stays.
    - [x] Run 2: canonical mode at 8B (`docs/preregistration_canonical_8b.md`, tag `prereg-canonical-8b`; results `docs/main_canonical_8b.md`). The prediction is not supported: −0.002 [−0.013, +0.009]. With noisy shots, both 8B models copy at the ceiling in copy mode and write the clean form in canonical mode.
    - [x] Run 3: the Bolmo-7B triplet (smoke test and dtype check `docs/smoke_7b.md`; `docs/preregistration_7b.md`, tag `prereg-7b`; results `docs/main_7b.md`). The repeat (−0.170) and nukta_precompose (−0.361) disadvantages repeat; 2 of 5 predicted T1 advantages are significant as DiDs, and with retention on the same items only homoglyph is left. Float16 only.
    - [ ] Optional: harder 8B cells, prompt and shot-seed variants.
  - [x] Second pre-submission review (13 November 2026). No overlap in a new literature search. Done without GPU: `docs/exploratory_segmentation.md` (digit segmentation of the parent, repeat cell by character kind, final − parent as conditional retention, log-odds scale, English and Hinglish, one Holm correction over all family-A tests, nukta letters in MASSIVE); paper: new title, three findings, Figure 2 with a retention panel, Figure 3b legend, 8 pages of main text, new citations.
  - [ ] Phase B2 (Kaggle; `docs/preregistration_digits.md`, tag `prereg-digits` before the runs):
    - [x] String probe on the three sets (`kaggle/strings/`, kernels `1b`, `7b`, `8b`; `scripts/confirmatory_digits.py`): all seven predictions supported (`docs/main_digits.md`).
    - [x] Bfloat16 check of the Bolmo-7B set (kernel `7b-bf16`; `scripts/dtype_check_7b.py`): the three results hold (`docs/main_digits.md`, section 7).
    - [x] String probe on the Blama-8B set (Llama 3 parent: separates the tokenizer from parent family and size; `docs/preregistration_blama.md`, tag `prereg-blama`; kernels `blama-smoke`, `blama`, `blama-bf16`; `scripts/confirmatory_blama.py`, `scripts/digit_tokens.py`, `scripts/dtype_check_blama.py`): the Llama 3 tokenizer groups digits by three; all three predictions supported (final − parent −0.350), and the deficit holds in bfloat16 (`docs/main_blama.md`).
    - [ ] Optional: prompt and shot-seed variants, three noise rates.
  - [ ] Phase C (release; done: `LICENSE` (MIT), `docs/dataset_card.md`): CITATION.cff, data on Hugging Face with a Zenodo DOI, README update, pinned environment, preregistration tags on GitHub, anonymous repository for review, `[review]` mode.
- [ ] Submit to the next suitable venue (section 6.1).

### Phase 6: Hinglish and long paper

- [ ] T3: write a loader for Hinglish-TOP. Build a variant lexicon from Dakshina (`VariantLexicon.from_dakshina`).
- [ ] Use `romanized_variant` and `script_switch`.
- [ ] Strong-baseline test: give the parent model character-level or non-canonical tokenization.
- [ ] Optional: the Blama-8B set (needs the Llama 3 license) and the Bolmo-7B set.
- [ ] Optional: the Aleph Alpha TFree-HAT pair (Llama 3.1 8B; base, SFT and DPO). Read its license first. See `docs/novelty_check.md`.
- [ ] Release the benchmark on Hugging Face and the code on GitHub.
- [ ] Submit an 8-page paper through ARR (section 6.1).

### Phase 7: Reviews, other venues and BTech report

- [ ] Reply to the reviews.
- [ ] If necessary, send the paper to another venue in section 6.1.
- [ ] Write the BTech report and prepare the viva.

### 6.1 Venue dates (reference only)

| Venue | Date | Note |
|---|---|---|
| EACL 2027 SRW, mentorship draft | 6 November 2026 | Optional |
| EACL 2027 SRW, submission | 15 December 2026 | 4 or 8 pages; archival or non-archival |
| ARR cycle for ACL 2027 | January 2027 (exact date not published) | ACL 2027: Kyoto, 17–22 August 2027 |
| ACL 2027 SRW | Estimated March–May 2027 | Not announced |
| TokShop, CALCS, WNUT 2027 | Not announced | Workshops that fit the topic |

If we miss a date, we use the next venue in the table.

## 7. Experiment matrix

| Task | Source | Items | Perturbations |
|---|---|---|---|
| T1 Identifiers | Synthetic (9 Indian ID types, English and Hinglish sentences) | 1,000 | drop, repeat, antspeak, random_case, space_insert, space_delete, separator_swap, punct_insert, homoglyph, zero_width |
| T2 Devanagari | MASSIVE hi-IN (CC BY 4.0) | approx. 1,000 | nukta_precompose, nukta_decompose, joiner_insert, vowel_split, nfd, zero_width |
| T3 Hinglish | Hinglish-TOP (Apache-2.0) and Dakshina variants (CC BY-SA 4.0) | approx. 1,000 | romanized_variant, script_switch, space_insert, punct_insert |

| Factor | Levels |
|---|---|
| Model sets | bolmo1b and bwen8b (core); blama8b and bolmo7b (optional) |
| Modes | copy (gold = text as written), canonical (gold = clean form) |
| Seeds | 3 noise draws per item |
| Metrics | Strict EM (primary), normalized EM, CER, input units, bytes per unit, latency, memory |

**Primary contrasts:** DiD for parent → stage1 and parent → final. Use one middle rate per perturbation family and copy mode, on the 1B and Bwen sets. Apply the Holm correction to these contrasts only. All other comparisons are exploratory.

## 8. Structure

### 8.1 Repository

`✓` = exists now; `+` = to be added in the given phase.

```
ByteLLMs/
├── README.md                      ✓
├── pyproject.toml                 ✓
├── configs/
│   ├── models.yaml                ✓  (+ pinned revisions, Phase 0)
│   ├── experiment.yaml            ✓  T1
│   ├── t2_devanagari.yaml         +  Phase 2
│   └── t3_hinglish.yaml           +  Phase 6
├── src/bytebench/
│   ├── schema.py, specs.py        ✓
│   ├── data/identifiers.py        ✓  T1
│   ├── data/massive_hi.py         +  Phase 2
│   ├── data/hinglish_top.py       +  Phase 6
│   ├── perturb/                   ✓  all noise families
│   ├── prompts.py, metrics.py     ✓
│   ├── models.py, runner.py       ✓
│   ├── stats.py                   ✓
│   └── cost.py                    +  Phase 4 (latency protocol, patch counts)
├── scripts/
│   ├── check_repos.py, inspect_tokenizers.py, smoke_test.py   ✓
│   ├── build_data.py, run_eval.py, analyze.py                 ✓
│   ├── build_lexicon.py           +  Phase 6 (Dakshina)
│   ├── make_figures.py            ✓  Phase 5
│   └── exploratory.py             ✓  Phase 5 (not preregistered)
├── kaggle/smoke/                  ✓  T4 test kernel (scripts/kaggle_code.py uploads the code)
├── data/raw, data/processed       ✓  (not in git)
├── results/<task>/<model>.jsonl   ✓  (not in git)
├── docs/
│   ├── research_plan.md           ✓  this file
│   ├── novelty_check.md           ✓  arXiv and citation search, 13 Oct 2026
│   ├── preregistration.md         +  Phase 1
│   ├── decisions.md               +  log of design decisions
│   └── papers/                    ✓  Nature paper
├── paper/                         +  Phase 5 (ACL LaTeX)
├── reports/, research_notes/      ✓  literature research
└── tests/                         ✓
```

### 8.2 Paper outline (8 pages)

1. **Introduction:** messy Indian text; byte models; the gap; contributions.
2. **Background:** byte-level LMs; byteification (Bolmo, Bwen, Blama); tokenization robustness (ByT5, BLT, TokSuite); Hinglish and Devanagari.
3. **Benchmark:** tasks T1–T3; perturbation taxonomy; the two gold definitions; validity filter; human check.
4. **Set-up:** model sets; prompts; byte-matched output budget; metrics; statistics.
5. **Results:** RQ1 to RQ5.
6. **Analysis:** failure types; invisible perturbations (NFC); token inflation; patch counts.
7. **Limitations:** base models only; no released CT control; synthetic noise; few model sets.
8. **Ethics:** synthetic IDs only; no real personal data.

### 8.3 BTech report chapters

1. Introduction and problem statement
2. Literature review (from `reports/`)
3. Benchmark design
4. Implementation (this repository)
5. Experiments and results
6. Discussion and limitations
7. Conclusion and future work

## 9. Fixed design rules

- The output budget is in UTF-8 bytes and is the same for all models.
- All models get the same clean few-shot examples and the same prompt.
- Noise draws that do not change the text are removed.
- Within a model set, all models use the same dtype.
- Latency results come only from one Ampere GPU.
- Record the model revision for each result.

## 10. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Stage 1 generation is weaker, and its batched output differs | Batch size 1; report the bits-per-byte metric next to exact match. |
| Clean accuracy is too low (floor effect) | Change the prompt or number of shots; use Bwen as the main model. |
| The 8B budget is not available | Use the 1B set only; add the ByT5 and mT5 pair. |
| A similar paper appears | Focus on the Indian-text and stage1 parts; publish a preprint early. |
| No significant effect | Report the null result with confidence intervals. |

## 11. Items for the student

1. ~~Kaggle key~~ Done: `~/.kaggle/access_token`. The code goes to the private dataset `hiteshfigureout/bytebench-code` (`scripts/kaggle_code.py`). The T4 test is the kernel `hiteshfigureout/bytebench-smoke-t4` (`kaggle/smoke/`).
2. **Hugging Face:** run `hf auth login`. Accept the Llama 3 license only if you want the Blama set.
3. **GPU rental:** necessary for Phase 3 and Phase 4 only (see section 5).
4. **Guide:** confirm the target venue with your project guide.

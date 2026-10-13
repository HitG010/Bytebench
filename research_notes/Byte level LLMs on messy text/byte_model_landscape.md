# Byte-level / Tokenizer-free LM Landscape and Usable Checkpoints (as of 13 Oct 2026)

Scope: which byte-level/tokenizer-free LMs exist, which checkpoints are publicly usable, and which form "byte model vs matched subword counterpart" pairs for an evaluation-only study of exact-match extraction under messy input (spelling variants, product IDs, Hinglish, Devanagari+Latin mixed script, whitespace/punctuation noise). Dates are marked explicitly. "Verified" = read on the model card / repo / arXiv page during this session (13 Oct 2026).

---

## Q1. The 5 October 2026 paper on scaling and learned structure in byte-level Transformers

### Takeaway
The paper is arXiv:2610.05978, "Byte Language Models: Scaling, Emergent Abstractions, and Information Allocation" (Wang, Luo, Zhang, Wu; East China Normal Univ. and Fudan), submitted 5 Oct 2026. It trains matched Byte vs Subword vanilla Transformers (200M–3B). Byte models win at equal parameter count and on character tasks (CUTE ~99% vs 70–81%), but Subword wins at equal FLOPs. I found no code or checkpoint release, so this paper gives an argument for the study but no models to evaluate.

### Cited Findings
- Exact title: "Byte Language Models: Scaling, Emergent Abstractions, and Information Allocation". arXiv:2610.05978v1, submitted Mon 5 Oct 2026 — [arXiv abs](https://arxiv.org/abs/2610.05978v1)
- Authors: Jie Wang, Shiwei Luo, Yuanbin Wu (School of CS, East China Normal University) and Qi Zhang (School of CS, Fudan University) — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- Headline claim: "byte Transformers consistently outperform subword Transformers as model size scales" when trained with token-superposition training (TST) and hash embeddings — [arXiv abs](https://arxiv.org/abs/2610.05978v1)
- Setup: main suite of 200M–3B params, plus MoE variants (e.g., 1B Byte MoE). Byte and Subword models at each scale use the same number of updates and roughly the same source-text exposure. Scaling analysis uses IsoFLOPs — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- Subword baseline: cosmo2-tokenizer, 49,152 vocab, ~4.56 UTF-8 bytes/token on the pretraining data — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- TST averages bags of 4 consecutive token embeddings and predicts the next 4-token bag. It is used for the first 30% of training (~1.9x text exposure at the same token count). Hash n-gram embeddings follow BLT: Byte uses n=5–8 (4 tables × 32,768 slots), Subword uses n=2 (1 table × 131,072) — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- Scaling nuance: at the same optimal parameter count Byte reaches lower BPB, but **at the same FLOPs budget Subword is better**. Byte optima allocate ~3.2x more source bytes per parameter — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- Character-level downstream: Byte beats Subword on CUTE at every size (~99% vs 70% at 200M; 99.9% vs 80.8% at 3B). Byte also leads on OCRBench and TextVQA, wins on 21 text-only tasks, and is on par on vision-language tasks — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- Learned structure: in a copying task, intermediate-layer attention concentrates on segmentation-like positions even without whitespace. Restricting 7 of 28 layers (layers 21–27, i.e., 25%) to compressed local representations keeps Byte-1B near baseline but substantially degrades Subword — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- Uncertainty concentrates near the learned boundaries. Oracle-simulated speculative decoding accepts ~3.37x more tokens per target pass for Byte (9.53 vs 2.83 with 200M drafts; ~3.38x with 50M drafts) — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- Limitations stated: only vanilla Transformer backbones at the evaluated training/task scales. Noise-robustness and multilingual evaluations were not found in the visible text — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- Code/checkpoints: the abstract page and the first ~100K characters of the HTML link no code, checkpoint, or repository — [arXiv abs](https://arxiv.org/abs/2610.05978v1); [arXiv HTML](https://arxiv.org/html/2610.05978v1)

### Inferences
- This is the cleanest *controlled* byte-vs-subword comparison in the 2026 literature (same data and updates, only the input unit differs). Without released weights, though, it can only motivate the student's hypothesis and serve as a related-work reference, not provide test models.
- The FLOPs-matched result (Subword better) is a fair framing point. The student's question is robustness and exact-match accuracy, not compute efficiency.

### Gaps
- Appendix B (training data and token counts) and the last ~57K characters of the HTML were not read. A release link could appear there. Check the PDF's final pages and the authors' GitHub before saying "no release."
- No noise, Hinglish, or Indic-script evaluation found.

---

## Q2. Ai2 Bolmo: original release (Dec 2025) vs Nature publication and new checkpoints (Oct 2026)

### Takeaway
Bolmo (released 15 Dec 2025) "byteifies" an existing subword LM. It keeps the pretrained Transformer as a global model and adds mLSTM local encoder/decoder layers plus a learned boundary predictor, trained for ~49B extra tokens. On 7 Oct 2026, Ai2 announced the Nature publication along with byteified Qwen3 8B ("Bwen-8B") and Llama 3 8B ("Llama-3-Blama-8B") plus Stage-1 checkpoints for all four models. Every byteified model has a public subword parent on Hugging Face, which makes these the best modern matched pairs. Caveats: all are base (non-instruct) models, need `trust_remote_code` plus `xlstm`, and were trained on extra data that includes CUTE-style character data.

### Cited Findings

**Original release (December 2025)**
- Blog "Introducing Bolmo: Byteifying the next generation of language models", dated 15 Dec 2025. It calls Bolmo 7B and 1B "the first fully open byte-level language models" — [Ai2 blog](https://allenai.org/blog/bolmo)
- Paper: "Bolmo: Byteifying the Next Generation of Language Models", arXiv:2512.15586 (v1 17 Dec 2025; v2 9 Feb 2026). Authors: Benjamin Minixhofer, Tyler Murray, Tomasz Limisiewicz, Anna Korhonen, Luke Zettlemoyer, Noah A. Smith, Edoardo M. Ponti, Luca Soldaini, Valentin Hofmann — [arXiv](https://arxiv.org/abs/2512.15586)
- Base models: Bolmo 7B byteifies Olmo 3 7B (HF model tree: `allenai/Olmo-3-1025-7B`). Bolmo 1B byteifies OLMo 2 1B — [Ai2 blog](https://allenai.org/blog/bolmo); [HF Bolmo-7B](https://huggingface.co/allenai/Bolmo-7B); [HF collection](https://huggingface.co/collections/allenai/bolmo)
- Architecture: UTF-8 byte embedding, then a local encoder (mLSTM stack), then a **non-causal boundary predictor using one byte of future context** that pools bytes into variable-length patches. The Olmo Transformer is the global model. Patches are then depooled and passed to a local decoder (mLSTM stack) and an LM head predicting the next byte and boundary — [Ai2 blog](https://allenai.org/blog/bolmo)
- Paper details: local encoder has 1 mLSTM layer and local decoder has 4 mLSTM layers. Byte vocab is 512 (256 bytes + 256 boundary-fused versions). Params: Bolmo 7B 7.63B vs Olmo 3 7B 7.30B (+~330M, +4.5%). Bolmo 1B 1.47B vs OLMo 2 1B 1.48B (−0.7%) — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2)
- Training: Stage 1 freezes the global Transformer and trains only local encoder/decoder, boundary predictor, and LM head for 9.8B tokens (~43B bytes). Stage 2 unfreezes everything for 39.3B tokens (~173B bytes). Total ≈49.1B tokens — [Ai2 blog](https://allenai.org/blog/bolmo); [arXiv HTML v2](https://arxiv.org/html/2512.15586v2). A secondary summary also gives ~49.1B tokens and calls it "<1% of a typical pretraining budget" — [aiweekly](https://aiweekly.co/alerts/nature-retrofit-converts-llms-to-byte-level-with-1-budget)
- **Data confound:** the training mix is ~172B tokens of Dolma 3 **plus 75M CUTE-style tokens** — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2). Training data is released as `allenai/bolmo_mix` — [HF collection](https://huggingface.co/collections/allenai/bolmo)
- Bolmo 7B vs Olmo 3 7B vs other byte models (Bolmo / EvaByte 6.5B / TFree-Hat 7B / BLT 7B / Olmo 3 7B) — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2):
  - Char aggregate: **75.1** / 47.3 / 47.9 / 49.3 / 56.0
  - CUTE: **78.6** / 50.8 / 54.2 / 52.3 / 56.9
  - EXECUTE: **71.6** / 43.8 / 41.6 / 46.3 / 55.1
  - Code: 40.7 / 31.2 / 36.9 / 31.6 / 39.5
  - Math: 48.9 / 27.0 / 35.8 / 15.7 / **55.3**
  - MC STEM: 65.5 / 54.0 / 62.1 / 49.0 / **66.3**. Bolmo's +16.5 over BLT 7B here matches the "+16.5% STEM" figure in press summaries — [aiweekly](https://aiweekly.co/alerts/nature-paper-retrofits-subword-llms-into-byte-level-models)
  - MC Non-STEM: 75.8 / 63.8 / 66.5 / 56.6 / **77.7**
  - GenQA: 70.9 / 41.4 / 71.3 / 68.4 / **72.4**
  - Selected individual tasks (Bolmo 7B / Olmo 3 7B): GSM8K 68.0 / 73.1; MATH 29.8 / 37.5; HumanEval pass@1 40.6 / 49.0; SQuAD 91.6 / 93.5 (SQuAD is an extractive QA task close to the student's setting)
- Bolmo 1B vs OLMo 2 1B: suite average 58.2 vs 58.3; **CUTE 60.0 vs 27.5**; MMLU 37.2 vs 40.4; DROP 43.1 vs 52.7; CoQA 81.7 vs 77.4. On CUTE, Bolmo 1B also beats H-Net XL 1-stage (17.4), H-Net XL 2-stage (24.2), and BLT 1B (37.6) — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2)
- Ai2's framing: on the character aggregate, Bolmo 7B "improves accuracy by nearly twenty points over Olmo 3" — [Ai2 blog](https://allenai.org/blog/bolmo)
- Instruction following: base Bolmo scores IFEval 31.1% vs 35.4% for base Olmo 3. After task-arithmetic merging of the Olmo 3 post-training weight delta, Bolmo reaches 67.4% vs 66.9% for post-trained Olmo 3. No Bolmo instruct checkpoint was listed — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2); [Ai2 blog](https://allenai.org/blog/bolmo)
- Inference: ~125 bytes/s decoding vs ~150 bytes/s for the subword model at the same compression. Prefill ~1 s for 72K bytes vs ~0.8 s. Bolmo becomes more efficient than the subword model at ~6.6 bytes/patch (raising compression via BPE-style merging) — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2); [Ai2 blog](https://allenai.org/blog/bolmo)
- Spelling and noise robustness are used as motivation, but neither the blog nor the visible paper text reports dedicated spelling-noise or multilingual robustness results (EXECUTE is the closest) — [Ai2 blog](https://allenai.org/blog/bolmo); [arXiv HTML v2](https://arxiv.org/html/2512.15586v2)

**October 2026: Nature publication and new checkpoints**
- Ai2 blog "Now in Nature: Retrofitting language models to operate over bytes", dated **7 Oct 2026**. Nature link: nature.com/articles/s41586-026-11111-4 — [Ai2 blog](https://allenai.org/blog/bolmo-nature)
- New checkpoints "extend the approach beyond the Olmo models to other model families": **Bwen 8B** (byteified Qwen 3 8B, "our strongest byteified model yet"), **Blama 8B** (byteified Llama 3 8B), and **Stage 1 checkpoints** (global model frozen) for faster research starts. Both 8B models "come close to matching the models they were derived from", and Bwen 8B beats Bolmo 7B on Ai2's aggregate suite — [Ai2 blog](https://allenai.org/blog/bolmo-nature)
- No Gemma (or other family) byteified model is mentioned. Only Qwen 3 and Llama 3 are added — [Ai2 blog](https://allenai.org/blog/bolmo-nature); [HF collection](https://huggingface.co/collections/allenai/bolmo)
- Exact HF repos in the `allenai/bolmo` collection (verified 13 Oct 2026): `allenai/Bolmo-7B`, `allenai/Bolmo-1B`, `allenai/Bwen-8B`, `allenai/Llama-3-Blama-8B`, `allenai/Bolmo-7B-Stage1`, `allenai/Bolmo-1B-Stage1`, `allenai/Bwen-8B-Stage1`, `allenai/Llama-3-Blama-8B-Stage1`. The Bwen, Blama, and Stage-1 repos show "last updated Aug 28" (2026), so they were uploaded before the 7 Oct announcement. Bolmo-7B/1B were updated "5 days ago" (~8 Oct 2026) — [HF collection](https://huggingface.co/collections/allenai/bolmo)
- Bwen-8B: Apache 2.0 (research/educational use under Ai2 Responsible Use Guidelines). Base `Qwen/Qwen3-8B-Base`, via `allenai/Bwen-8B-Stage1`. Stored as F32 safetensors — [HF Bwen-8B](https://huggingface.co/allenai/Bwen-8B)
- Llama-3-Blama-8B: **Llama 3 Community License**. Base `meta-llama/Meta-Llama-3-8B`, via `allenai/Llama-3-Blama-8B-Stage1`. The card has naming inconsistencies ("Llama-B 8B", `allenai/Llama-B-8B-Stage1`). F32 — [HF Blama](https://huggingface.co/allenai/Llama-3-Blama-8B)
- Bolmo-7B: Apache 2.0, ~8B listed (7.63B per paper), F32 — [HF Bolmo-7B](https://huggingface.co/allenai/Bolmo-7B)
- Loading (all Bolmo-family cards checked): transformers ≥4.57.3 (tested with Python 3.11), `trust_remote_code=True` for model and tokenizer, and `pip install xlstm==2.0.4` (needs Python ≥3.11). **`max_new_tokens` counts bytes, not tokens.** The cards show generic vLLM/SGLang snippets but **do not confirm** vLLM/SGLang support, and no inference provider hosts the models — [HF Bolmo-7B](https://huggingface.co/allenai/Bolmo-7B); [HF Bwen-8B](https://huggingface.co/allenai/Bwen-8B); [HF Blama](https://huggingface.co/allenai/Llama-3-Blama-8B)
- No eval tables are on the Bwen/Blama cards — [HF Bwen-8B](https://huggingface.co/allenai/Bwen-8B); [HF Blama](https://huggingface.co/allenai/Llama-3-Blama-8B)
- A secondary summary reports parameter overhead from ~1.5% (Bwen) to 4.5% (Bolmo 7B) — [aiweekly](https://aiweekly.co/alerts/nature-paper-retrofits-subword-llms-into-byte-level-models). Only the 4.5% figure was confirmed against the arXiv paper.
- Related follow-ups cited by Ai2: arXiv 2608.03599 (transferring capabilities between byte-level models) and arXiv 2609.00463 (hierarchical-byte efficiency vs fine-grained character understanding). A community fine-tune exists: `AlekseyCalvin/Lyrical_Bolmo_7b_ORPO` — [Ai2 blog](https://allenai.org/blog/bolmo-nature)
- Code: `github.com/allenai/bolmo-core`. Tech report: allenai.org/papers/bolmo — [Ai2 blog](https://allenai.org/blog/bolmo)

### Inferences
- Each byteified model has a public subword parent: Olmo-3-1025-7B, OLMo 2 1B, Qwen3-8B-Base (Apache 2.0, ungated as far as known), and Meta-Llama-3-8B (gated, Llama 3 license). That gives up to **four matched pairs across three model families and two scales**, which is unusually strong for an evaluation-only study.
- The **Stage-1 checkpoints are the most controlled comparison available anywhere**. The global Transformer weights are frozen, i.e., identical to the subword parent, so the only difference is how text enters and leaves (bytes plus learned boundaries vs the BPE tokenizer). The Stage-2 (final) models differ by ~39B more tokens of full fine-tuning. Evaluating parent vs Stage-1 vs Stage-2 separates "tokenization interface" effects from "extra training" effects.
- Confounds the student must report: (a) the byteified models got ~49B extra tokens of training; (b) the mix contains 75M CUTE-style character-manipulation tokens, which may inflate character-task gains; (c) Bolmo 7B's parent is Olmo 3 *base*, while Bolmo models are base models too, so all comparisons should use few-shot prompting of base models rather than chat prompting.
- Bolmo's boundary predictor uses one byte of future context. Prefill is non-causal over that window, which is harmless for prompt-then-extract evaluation.

### Gaps
- The Nature paper's exact title, author list, and publication date could not be read (nature.com redirected to an auth page). Only the Ai2 blog (7 Oct 2026) and the article URL are verified. Press summaries disagree on the exact date.
- Licenses for `allenai/Bolmo-1B` and the Stage-1 repos were not individually checked (Bolmo-7B and Bwen are Apache 2.0, Blama is the Llama 3 license).
- The exact HF repo of OLMo 2 1B used as Bolmo-1B's parent was not verified (likely an `allenai/OLMo-2-...-1B` repo; check the Bolmo-1B model tree).
- Exact parameter counts for Bwen-8B and Blama-8B were not verified (cards round to "8B").
- No Nature-version numbers for Bwen/Blama on CUTE/EXECUTE were found. The Ai2 Oct blog gives no per-task numbers.
- Whether Bolmo supports batching, KV caching, or quantization (bitsandbytes) with its remote code is unverified.

---

## Q3. Inventory of other byte-level / tokenizer-free models and checkpoints

### Takeaway
Besides Bolmo, the usable public byte-level checkpoints are: BLT 1B/7B (Meta, gated, non-standard license, now in transformers), EvaByte 6.5B base/SFT (Apache 2.0, remote code), Aleph Alpha TFree-HAT (7B from scratch, plus Llama-3.1-8B/70B-based HAT models with SFT/DPO variants), H-Net L/XL (Cartesia), MambaByte (small, PG19/code), and the classic ByT5 (vs mT5). MegaByte, SpaceByte, AU-Net, the Oct-2026 Wang et al. models, and the Feb-2026 distillation work have no verified official checkpoints. 2026 research activity is mostly analysis and conversion (byteification, distillation) rather than new from-scratch releases.

### Cited Findings

**Inventory (verified items cited; see Gaps for unverified ones)**

| Model | Org / date | Sizes | HF availability | License | Instruct? | Matched subword baseline? | Tooling |
|---|---|---|---|---|---|---|---|
| Bolmo / Bwen / Blama (+Stage1) | Ai2; Dec 2025 / Oct 2026 | 1B, 7B, 8B, 8B | Yes (`allenai/...`) | Apache 2.0 (Bolmo-7B, Bwen); Llama 3 lic. (Blama) | No (base only) | **Yes: parent models public** | transformers + remote code + xlstm |
| BLT | Meta FAIR; paper Dec 2024 | 1B, 7B (card lists 11B params for blt-7b) | Yes, **gated** (`facebook/blt-1b`, `facebook/blt-7b`) | "other" | Not stated | Paper trains Llama-3-tokenizer baselines; release not verified | Native transformers (`BltForCausalLM`, added 2025-09-19, example `itazap/blt-1b-hf`) or facebookresearch/blt |
| EvaByte | HKUNLP + SambaNova; 2025 | 6.5B | Yes (`evabyte/EvaByte-Phase1`, `evabyte/EvaByte`, `evabyte/EvaByte-SFT`) | Apache 2.0 | SFT variant (Llama-3 chat format) | No | remote code; bf16; batch size 1 decoding |
| TFree-HAT | Aleph Alpha; Sep–Oct 2025; paper Mar 2026 | 7B (scratch), Llama-3.1-8B-based, 70B | Yes (`Aleph-Alpha/llama-3_1-8b-tfree-hat-base/-sft/-dpo`, `llama-tfree-hat-pretrained-7b-dpo`, `llama-3_1-70b-tfree-hat-sft`) | Not shown on org page | SFT/DPO variants | Llama-3.1-8B-derived HAT implies a parent pair (unverified) | HF inference module; vLLM recommended |
| H-Net | Cartesia / Goomba Lab; Jul 2025 | L, XL; 1-/2-stage; XL Chinese/code | Yes (`cartesia-ai/hnet_*`) | Not shown on collection | No | Paper uses compute/data-matched BPE Transformer; baseline release not found | Custom code (goombalab/hnet) |
| MambaByte | Wang et al.; Jan 2024 | ~972M (PG19) + code/arXiv variants | Yes (`JunxiongWang/MambaByte_PG19_972M`, `MambaByte_Code`) | Apache 2.0 (PG19) | No | No | MambaByte_Code shows transformers/vLLM/SGLang instructions |
| ByT5 | Google; May 2021 (TACL 2022) | Small–XXL | Released by authors | — | No (span corruption) | mT5 (see Gaps) | T5 architecture |

Sources for table rows:
- BLT: [HF facebook/blt-7b](https://huggingface.co/facebook/blt-7b) (gated, "License: other", 11B params BF16, points to github.com/facebookresearch/blt); [Transformers BLT docs](https://huggingface.co/docs/transformers/model_doc/blt) (`BltForCausalLM`, example repo `itazap/blt-1b-hf`, separate entropy-model patcher, vocab_size 260, `patching_batch_size` default 1, usage example uses `use_cache=False`); HF docs list BLT added to Transformers on 2025-09-19 — [search result / HF docs v5.13.1](https://huggingface.co/docs/transformers/v5.13.1/model_doc/blt); paper abstract: FLOP-controlled scaling up to 8B params and 4T training bytes, "matches tokenization-based LLM performance at scale" with improved robustness — [arXiv 2412.09871](https://arxiv.org/abs/2412.09871). A third-party mirror describes BLT weights as non-commercial research-only (not verified on the official card) — [search summary](https://https-huggingface_co.proxy.bugsmash.io/Pclanglais/blt-7b)
- EvaByte: 6.5B (file metadata says 6B), 1.5T bytes total (1.2T Phase-1 + annealing runs of 100B and 200B merged), Apache 2.0, `trust_remote_code=True`, bf16 required for multibyte generation, decoding batch size 1 with `attention_mask=None`, `device_map="auto"` unsupported for >2 GPUs, claims "5x less training data" and up to "2x faster" decoding, Llama-3 chat format for SFT — [HF EvaByte-SFT](https://huggingface.co/EvaByte/EvaByte-SFT); [HF EvaByte-Phase1](https://huggingface.co/evabyte/EvaByte-Phase1)
- TFree-HAT: Aleph Alpha 7B base pretrained from scratch on English+German, plus DPO variant. The company claims the DPO model beats Llama 3.1 Instruct on 67% of German benchmarks and is on par in English. vLLM recommended — [Aleph Alpha blog](https://aleph-alpha.com/introducing-tfree-hat-7b-tokenizer-free-models-achieving-top-tier-multilingual-performance/). Paper "A Family of LLMs Liberated from Static Vocabularies", arXiv 2603.15953 (Mar 2026; ~200 pretraining checkpoints released; paper CC BY-NC-SA 4.0) — [arXiv HTML](https://arxiv.org/html/2603.15953v1); [alphaXiv](https://www.alphaxiv.org/abs/2603.15953). HF repo list and dates (Sep 15 and Oct 22, 2025; no license shown) — [HF Aleph-Alpha org](https://huggingface.co/Aleph-Alpha). Earlier HAT architecture paper — [arXiv 2501.10322](https://arxiv.org/abs/2501.10322)
- H-Net: six checkpoints (`hnet_1stage_L`, `hnet_2stage_L`, `hnet_1stage_XL`, `hnet_2stage_XL`, `hnet_2stage_XL_chinese`, `hnet_2stage_XL_code`), all updated Jul 11, 2025, no license or params shown on the collection page — [HF cartesia-ai/h-net](https://huggingface.co/collections/cartesia-ai/h-net). Paper: a 1-stage byte H-Net beats a compute/data-matched BPE Transformer, and a 2-stage H-Net matches a token Transformer ~2x its size (ICLR 2026) — [arXiv 2507.07955](https://arxiv.org/pdf/2507.07955); [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10008794)
- H-Net on character tasks: H-Net XL scores only 17.4 (1-stage) / 24.2 (2-stage) on CUTE vs Bolmo 1B 60.0 and BLT 1B 37.6 — [Bolmo arXiv HTML v2](https://arxiv.org/html/2512.15586v2)
- MambaByte: `JunxiongWang/MambaByte_PG19_972M` (Apache 2.0, PG19), `MambaByte_Code` (transformers/vLLM/SGLang instructions); `MambaByte_Arxiv` may hold only a stub — [HF MambaByte_PG19](https://huggingface.co/JunxiongWang/MambaByte_PG19_972M/blob/fba22658ebe6db391731871e24b0e922876bce25/README.md); [HF MambaByte_Code](https://huggingface.co/JunxiongWang/MambaByte_Code/discussions/1); paper arXiv 2401.13660
- ByT5: "ByT5: Towards a token-free future with pre-trained byte-to-byte models" (Xue, Barua, Constant, Al-Rfou, Narang, Kale, Roberts, Raffel). arXiv 2105.13626, May 2021, TACL 2022. Claims byte models are "competitive with their token-level counterparts", "significantly more robust to noise", and better on tasks "sensitive to spelling and pronunciation". Models, code, and data are released — [arXiv](https://arxiv.org/abs/2105.13626)
- SpaceByte: no official author checkpoints found on HF. Only community Kashmiri SpaceByte models exist (`Omarrran/ks-byte-lm-spacebyte-transformers`, `Faizaniqbal/ks-byte-lm-spacebyte-v1`) — [HF Omarrran](https://huggingface.co/Omarrran/ks-byte-lm-spacebyte-transformers); [HF Faizaniqbal](https://huggingface.co/Faizaniqbal/ks-byte-lm-spacebyte-v1)
- AU-Net ("From Bytes to Ideas: Language Modeling with Autoregressive U-Nets", Videau et al., arXiv 2506.14761, NeurIPS 2025): pools bytes to words to word-pairs to 4-word spans. Shallow hierarchies tie strong BPE baselines. **No confirmed checkpoint release found** — [arXiv](https://arxiv.org/pdf/2506.14761); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/871d547a8922ca600eea526a1bd40b2c-Abstract-Conference.html)
- MegaByte (Meta, arXiv 2305.07185): paper only; no official checkpoint verified — [arXiv](https://arxiv.org/pdf/2305.07185)

**2026 developments (papers)**
- "Distilling Token-Trained Models into Byte-Level Models" (Bao, Leng, Junxiong Wang, Peng, Lu). arXiv 2602.01007, v1 1 Feb 2026, **v2 5 Oct 2026**. Two stages: progressive KD aligning byte representations to teacher token embeddings, then byte-level SFT. Teachers are from the Llama, Qwen, and OLMo families. Retains most teacher performance with ~125B bytes. No code/checkpoint links on the abstract page — [arXiv](https://arxiv.org/abs/2602.01007)
- "Toppling the Hierarchy in Byte-level Language Modeling" (Lukas Edman, Alexander Fraser). arXiv 2609.00463, 31 Aug 2026. Pure byte-level models consistently beat hierarchical (bytes→words→bytes) variants on character manipulation. Byte-level attention is the main driver, which implies an efficiency vs fine-grained-character trade-off — [arXiv](https://arxiv.org/abs/2609.00463)
- Other 2026 titles surfaced but not read: "Scratchpad Patching: Decoupling Compute from Patch Size in Byte-Level Language Models" (arXiv 2605.09630) — [arXiv](https://arxiv.org/pdf/2605.09630); "The Efficiency Gap in Byte Modeling" (arXiv 2605.12928; argues byte modeling has a scaling overhead distinct from quadratic attention) — [arXiv](https://arxiv.org/html/2605.12928v1); "You Can Learn Tokenization End-to-End with Reinforcement Learning" (arXiv 2602.13940) — [arXiv](https://arxiv.org/pdf/2602.13940); "Adaptive Targeted Dynamic Chunking for Tokenization-Free Hierarchical Model" (arXiv 2605.30080) — [arXiv](https://arxiv.org/pdf/2605.30080); Ai2-cited arXiv 2608.03599 on transferring capabilities between byte-level models — [Ai2 blog](https://allenai.org/blog/bolmo-nature)

### Inferences
- The field's 2025–26 trend is **conversion of strong subword models into byte models** (Bolmo/Bwen/Blama, Aleph Alpha's Llama-3.1 HAT models, the Bao et al. distillation) rather than from-scratch byte pretraining. Conversion naturally produces matched pairs, which suits the student's design.
- Edman & Fraser (Aug 2026) and the poor H-Net CUTE scores suggest that **hierarchical/patching byte models do not automatically inherit byte-level character robustness**. That makes the student's question ("do byte-level LLMs keep exact-match accuracy better?") open and publishable, especially for long product IDs and mixed-script spans that patchers may merge into large patches.
- For Hinglish and Devanagari: TFree-HAT is English/German-focused, Bolmo uses English-heavy Dolma 3, and H-Net has only an extra Chinese variant. Only ByT5/mT5 (mC4, which includes Hindi) and Qwen3-derived Bwen are plausibly multilingual. Devanagari is 3 bytes per character in UTF-8, so byte sequences for Hindi are ~3x longer than for Latin text.

### Gaps
- **ByT5 vs mT5 matching details** (same mC4 data, same number of training steps, parameter-matched sizes small/base/large/XL/XXL; HF repos `google/byt5-*` and `google/mt5-*`, Apache 2.0, native transformers T5 classes) come from prior knowledge of the paper body and were **not re-verified this session**. The fetched abstract does not mention mT5.
- **CANINE** (Google, encoder-only, character-level; believed to be `google/canine-s`/`google/canine-c` in transformers, compared against mBERT on TyDi QA) was **not verified this session**.
- **Charformer** (Google, GBST soft tokenization) and **hourglass transformers** (Nawrot et al.): no checkpoint search was done. I believe no official HF LM checkpoints exist, but this is unverified.
- MegaByte, SpaceByte, and AU-Net: no official checkpoints found, which is not proof of absence.
- BLT license specifics (the card says only "other") and whether Meta released the matched BPE baselines are unverified. The `facebook/blt-1b` card was not read (param count unknown).
- Licenses for TFree-HAT and H-Net weights were not shown on the org/collection pages. Check individual cards.
- Whether `Aleph-Alpha/llama-3_1-8b-tfree-hat-*` was converted from Meta Llama 3.1 8B weights (as the name suggests) or only uses a Llama-style architecture was not verified (the org page lists them as "7B").
- H-Net L/XL parameter counts and loading dependencies (believed to need goombalab/hnet + mamba-ssm) were not verified.

---

## Q4. Practical inference: memory, speed, and student-hardware feasibility

### Takeaway
Bolmo-1B (1.47B) and its OLMo 2 1B parent run easily on a free T4. The 7–8B byteified models (~15–17 GB of bf16 weights) do not fit comfortably on a single 16 GB T4 and need an A100/L4-class GPU, a 2×T4 split, or quantization (untested with their remote code). Byte models decode slightly slower per byte than their subword parents. All Bolmo-family and EvaByte models need custom remote code, and vLLM support is unconfirmed. BLT is the only modern byte LLM with native transformers classes.

### Cited Findings
- Bolmo decodes at ~125 bytes/s vs ~150 bytes/s for the matched subword model. Prefill takes ~1 s for 72K bytes vs ~0.8 s for the subword model. Hardware is not specified in the visible text — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2); [Ai2 blog](https://allenai.org/blog/bolmo)
- Bolmo gets faster with more bytes per patch and overtakes the subword model at ~6.6 bytes/patch — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2)
- Bolmo/Bwen/Blama checkpoints are stored in **F32** safetensors and require `xlstm==2.0.4` (Python ≥3.11), transformers ≥4.57.3, and `trust_remote_code=True`. `max_new_tokens` counts bytes — [HF Bolmo-7B](https://huggingface.co/allenai/Bolmo-7B); [HF Bwen-8B](https://huggingface.co/allenai/Bwen-8B)
- Param counts: Bolmo 7B 7.63B, Bolmo 1B 1.47B — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2). `facebook/blt-7b` lists 11B params (BF16) — [HF blt-7b](https://huggingface.co/facebook/blt-7b). EvaByte is 6.5B — [HF EvaByte-SFT](https://huggingface.co/EvaByte/EvaByte-SFT)
- EvaByte needs bf16 for multibyte generation and decodes at batch size 1 only — [HF EvaByte-SFT](https://huggingface.co/EvaByte/EvaByte-SFT)
- BLT in transformers: two models (entropy patcher + main model), `patching_batch_size` default 1, and the docs' usage example sets `use_cache=False` — [Transformers BLT docs](https://huggingface.co/docs/transformers/model_doc/blt)
- Byte sequences are longer than token sequences: the Oct-2026 paper's subword tokenizer averages ~4.56 bytes/token, so a pure byte Transformer sees ~4.5x more positions for the same text — [arXiv 2610.05978 HTML](https://arxiv.org/html/2610.05978v1). BLT's entropy patching gives longer patches where data is predictable to save compute — [arXiv 2412.09871](https://arxiv.org/abs/2412.09871)

### Inferences
- Weight-memory estimates (params × 2 bytes for fp16/bf16, excluding activations/cache):
  - Bolmo-1B ≈ 3 GB. Fits a T4 (16 GB) with lots of room, and so does OLMo 2 1B.
  - Bolmo-7B ≈ 15.3 GB; Bwen/Blama ≈ 16+ GB. These **do not reliably fit a single 16 GB T4**. Use an A100 40/80 GB, an L4 24 GB, or Kaggle's 2×T4 with `device_map="auto"`. The subword parents (Olmo 3 7B, Qwen3-8B-Base, Llama-3-8B) have the same constraint.
  - EvaByte ≈ 13 GB (tight on a T4; bf16 requirement is a problem because T4 GPUs lack native bf16).
  - BLT-7B (11B listed) ≈ 22 GB: A100-class GPU only.
  - F32 downloads are ~4 bytes/param: ~30 GB for the 7–8B Bolmo-family models and ~6 GB for Bolmo-1B, which matters on Colab/Kaggle disk quotas.
- For short extraction tasks (prompt of a few hundred bytes, output under ~50 bytes), the ~17% decoding slowdown (125 vs 150 bytes/s) is negligible. Thousands of evaluation items per condition are feasible in a few GPU-hours even at batch size 1.
- Recommended feasible plan: run **Bolmo-1B vs OLMo 2 1B (+ Bolmo-1B-Stage1)** on a free T4, plus **ByT5 vs mT5 small/base**, which can be fine-tuned on a T4. Add the 7–8B pairs (Bwen vs Qwen3-8B-Base is the strongest and Apache-licensed) on a rented A100 or Kaggle 2×T4 if budget allows.
- Python ≥3.11 is required for `xlstm`. Check the Colab/Kaggle runtime Python version before planning.

### Gaps
- No measured GPU memory, tokens/s on T4/A100, or quantization compatibility was found for any Bolmo/Bwen/Blama checkpoint.
- Whether xlstm 2.0.4's mLSTM kernels run on Turing (T4, compute capability 7.5) is unverified. This could block T4 use entirely and should be smoke-tested first.
- vLLM support for Bolmo-family models is not confirmed (cards show only generic snippets). vLLM support for BLT/EvaByte is unverified. TFree-HAT claims vLLM via Aleph Alpha contributions — [Aleph Alpha blog](https://aleph-alpha.com/introducing-tfree-hat-7b-tokenizer-free-models-achieving-top-tier-multilingual-performance/)
- Hardware behind Bolmo's 125/150 bytes/s figures was not located in the visible text.

---

## Q5. Ranking of the cleanest "byte vs matched subword" pairs

### Takeaway
For an evaluation-only study, the best pairs are, in order: (1) Ai2 Stage-1 byteified checkpoints vs their exact subword parents (identical global weights, only the byte interface differs); (2) the final Bolmo/Bwen/Blama vs parents (same lineage, plus ~49B extra tokens); (3) ByT5 vs mT5 (independently pretrained on the same data, but seq2seq and needs fine-tuning); (4) Aleph Alpha Llama-3.1-8B TFree-HAT vs Llama 3.1 8B (likely conversion, unverified). BLT, EvaByte, H-Net, and MambaByte lack released matched baselines. The Oct-2026 Wang et al. models would be the cleanest of all but have no verified release.

### Cited Findings
- Stage-1 checkpoints freeze the original global model while the byte components train — [Ai2 Nature blog](https://allenai.org/blog/bolmo-nature); [Ai2 blog](https://allenai.org/blog/bolmo). Stage-1 repos exist for all four models — [HF collection](https://huggingface.co/collections/allenai/bolmo)
- Public parents: `allenai/Olmo-3-1025-7B` (Bolmo-7B) — [HF Bolmo-7B](https://huggingface.co/allenai/Bolmo-7B); `Qwen/Qwen3-8B-Base` (Bwen-8B) — [HF Bwen-8B](https://huggingface.co/allenai/Bwen-8B); `meta-llama/Meta-Llama-3-8B` (Blama-8B) — [HF Blama](https://huggingface.co/allenai/Llama-3-Blama-8B); OLMo 2 1B (Bolmo-1B) — [HF collection](https://huggingface.co/collections/allenai/bolmo)
- Final byteified models add Stage 2 (39.3B tokens full fine-tuning) on a mix with 75M CUTE-style tokens — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2)
- The Bolmo pairs already show large character-level gaps (CUTE 60.0 vs 27.5 at 1B; 78.6 vs 56.9 at 7B) with near-parity on aggregate suites (58.2 vs 58.3 at 1B) — [arXiv HTML v2](https://arxiv.org/html/2512.15586v2)
- ByT5 releases models/code/data and reports noise robustness and spelling sensitivity vs token-level counterparts — [arXiv 2105.13626](https://arxiv.org/abs/2105.13626)
- Wang et al. 2026 match Byte vs Subword on updates and source-text exposure at 200M–3B, but no release link was found — [arXiv HTML](https://arxiv.org/html/2610.05978v1)
- H-Net's paper compares against compute/data-matched BPE Transformers, but the HF collection contains only H-Net checkpoints — [HF cartesia-ai/h-net](https://huggingface.co/collections/cartesia-ai/h-net); [arXiv 2507.07955](https://arxiv.org/pdf/2507.07955)
- BLT's paper runs FLOP-controlled scaling vs tokenizer models, but the official HF release is the BLT models only (verified for blt-7b) — [arXiv 2412.09871](https://arxiv.org/abs/2412.09871); [HF blt-7b](https://huggingface.co/facebook/blt-7b)

### Inferences
Ranking for "only tokenization differs" (most to least controlled, among usable checkpoints):
1. **Bolmo-1B-Stage1 / Bolmo-7B-Stage1 / Bwen-8B-Stage1 / Llama-3-Blama-8B-Stage1 vs their parents.** Same global Transformer weights, so the only difference is the input/output interface. Caveat: Stage-1 models may be weaker overall because the local modules were trained for only 9.8B tokens.
2. **Bolmo-1B, Bolmo-7B, Bwen-8B, Llama-3-Blama-8B vs parents.** Same initialization and data lineage, near-parity on aggregate benchmarks, but extra training (and CUTE-style data). Bwen-8B vs Qwen3-8B-Base is the strongest and most permissively licensed pair, and Qwen3 is the most multilingual parent, which matters for Hinglish/Devanagari. Bolmo-1B vs OLMo 2 1B is the cheapest (T4-friendly).
3. **ByT5 vs mT5 (small/base on T4).** Independently pretrained from scratch on the same multilingual corpus with parameter matching (per paper; matching details not re-verified this session). Cleanest *from-scratch* pair, and mC4 includes Hindi. But these are span-corruption seq2seq models, so the student must fine-tune both identically on the extraction task, which turns this into a fine-tuning robustness study. That is still valid and cheap.
4. **Aleph-Alpha `llama-3_1-8b-tfree-hat-base/sft/dpo` vs Llama 3.1 8B (base/instruct).** Possibly a converted pair with instruct variants, which is useful for zero-shot extraction. Conversion provenance and license are unverified, and the models are English/German-focused.
5. **BLT-1B/7B, EvaByte, H-Net, MambaByte vs "similar-size" subword models.** Not matched: different data, compute, and recipes. Useful only as an "other byte architectures" panel. Note that H-Net (CUTE 17–24) and BLT-1B (37.6) were weak on character tasks in Bolmo's evaluation.
6. **Not usable (no verified weights):** Wang et al. 2026 (arXiv 2610.05978), Bao et al. 2026 distillation (2602.01007), AU-Net, MegaByte, SpaceByte (official), Charformer, hourglass.

Design implications for the student:
- A three-way evaluation (parent → Stage-1 → final) per family is a novel, publishable angle. It separates the effect of the byte interface from the effect of extra training, directly on messy-input exact match.
- Because all Ai2 models are base models, use identical few-shot prompts and byte-exact string matching. Generation length must be set in bytes for byte models and tokens for parents, so cap outputs by stop sequence rather than length.
- Report the CUTE-style training-data confound, and consider the Edman & Fraser (2026) finding that hierarchical (patching) byte models lose some character precision. Bolmo is hierarchical, so a null or mixed result on product IDs and mixed-script text would itself be informative.

### Gaps
- No released model pair was found that is evaluated on Hinglish, romanized Hindi, or Devanagari+Latin mixed-script robustness. This appears to be an open gap, which supports publishability.
- Whether Ai2 will release instruct/merged Bolmo-family checkpoints is unknown. None were listed as of 13 Oct 2026.
- The Llama 3.1 TFree-HAT conversion recipe and the existence of its matched Llama baseline evaluation were not verified.

# Methodology, Perturbation Tooling, Datasets, Statistics, Compute, and Venues for a Byte-level vs Subword LLM Study on Messy Text

(Research date: 13 October 2026. "Estimate" = inferred from previous years' schedules, not an announced date.)

## 1. Fair budget comparison: how byte vs subword models have been compared, and a defensible "inference budget"

### Takeaway
The byte-level papers do not compare models at equal token counts. They normalize by bytes of text, using bits-per-byte (BPB) for modeling quality, FLOPs per byte for theoretical cost, average bytes per token or patch for compression, and wall-clock at a fixed number of prefill or decode bytes for latency. Bolmo's authors argue explicitly that FLOPs are a weak proxy for speed and should be backed by wall-clock numbers. A defensible budget for this study fixes the text, not the units: same input bytes, same output byte allowance. Report a cost vector (encoded length, FLOPs/byte, latency, peak memory) and do not collapse it into one number. The strongest fairness control is the Bolmo-family matched pairs: each byteified model sits next to the subword parent it was made from.

### Cited Findings
**BLT (Meta, Byte Latent Transformer, arXiv 2412.09871)**
- BLT reports bits-per-byte instead of perplexity because "Perplexity only makes sense in the context of a fixed tokenizer." BPB is cross-entropy normalized by byte count and ln(2), so it is tokenizer-independent. — [BLT paper (HTML)](https://arxiv.org/html/2412.09871v1)
- BLT's comparisons are FLOP-controlled. The BPE baselines use Llama 3's compute-optimal token-to-parameter ratio. Each BLT Latent Transformer matches the size and architecture of its BPE counterpart. Average bytes per batch are held constant: 8k-byte context on Llama 2 data, 16k on BLT-1T. — [BLT paper](https://arxiv.org/html/2412.09871v1)
- "Inference flop are inversely proportional to the average patch size." An 8-byte average patch gives close to 50% inference-FLOP savings. Average bytes per token: Llama 2 tokenizer 3.7, Llama 3 tokenizer 4.4. Average bytes per patch on the training mix: BLT-Entropy about 4.5, BLT-Space about 6.1. — [BLT paper](https://arxiv.org/html/2412.09871v1)
- BLT claims it "matches training flop-controlled performance of Llama 3 while using up to 50% fewer flops at inference." The paper says its FLOP counts are theoretical (embedding lookup counted as 0 FLOPs, backward pass as 2x forward) and that "our implementations may yet not be at parity with tokenizer-based models in terms of wall-clock time." — [BLT paper](https://arxiv.org/html/2412.09871v1)

**Bolmo (Ai2, arXiv 2512.15586)**
- Bolmo pools bytes into patches and sets the target compression (bytes per patch) with a boundary criterion; BPE-based merges worked best. Bolmo "can be arbitrarily further sped up by training with higher ratios of bytes per patch." It starts to beat the subword model on inference efficiency at about 6.6 bytes per patch. — [Bolmo paper (HTML)](https://arxiv.org/html/2512.15586)
- Measured speeds: decoding about 125 bytes/s for Bolmo versus about 150 bytes/s for the subword model at the same compression; prefill of 72K bytes takes about 1 s versus about 0.8 s. Recorded "with batchsize=1 on H100 GPUs." — [Bolmo paper](https://arxiv.org/html/2512.15586)
- The authors argue FLOPs are a weak proxy for speed (R² ≈ 0.63–0.66 in their experiments) and recommend wall-clock measurement. They also note that linear-RNN chunk sizes "further muddies the relationship between FLOPs and wallclock times." — [Bolmo paper](https://arxiv.org/html/2512.15586)
- The appendix gives a worked FLOPs-per-byte example: one model "is considered to require 0.42 GFLOPs/byte," and the input embedding contributes "2×1536×128256/4.6≈0.085 GFLOPs/byte" (vocabulary 128,256, 4.6 bytes/token). For byte models the embedding share is "negligible." The fetched excerpt was truncated, so which model the 0.42 figure refers to is unclear. — [Bolmo paper](https://arxiv.org/html/2512.15586)
- Competitive throughput is shown only at batch size 1, which the authors call "sufficient for edge applications." Fast batched inference of latent-tokenizer LMs would need PagedAttention and continuous batching, which the models' dynamic patching complicates. — [Bolmo paper](https://arxiv.org/html/2512.15586)
- Bolmo uses mLSTM local encoder/decoder layers implemented with Tiled Flash Linear Attention, chosen because they gave higher wall-clock decode throughput than Mamba2 or Gated DeltaNet at equal FLOPs per byte. — [Bolmo paper](https://arxiv.org/html/2512.15586)

**ByT5 (Google, arXiv 2105.13626)**
- ByT5 is parameter-matched to mT5. Vocabulary parameters move into the transformer, and the encoder has 3x the decoder's depth (Large is 36/12). mT5's SentencePiece averages 4.1 bytes per token, ranging from 2.5 (Maltese) to 9.0 (Khmer), so byte sequences run about 4x longer. — [ByT5 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.13626)
- Inference slowdowns versus mT5 depend heavily on the task: grapheme-to-phoneme 0.8–1.0x (about parity), Dakshina transliteration 1.5–2.6x slower, GEM-XSum 3.7–6.4x slower, XNLI 6.4–9.5x slower, "up to 10× slower" overall. ByT5 is most competitive with short inputs and/or long targets. XNLI is the worst case because it has long sentence-pair inputs and single-token labels. — [ByT5 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.13626)
- Pre-training: about 1.2x more operations, about 0.75x the sequences per second, about +33% wall time. — [ByT5 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.13626)

**Tokenizer compression and length disparity**
- The same content can produce token counts that differ by up to about 15x across languages, even with multilingual tokenizers. Character- and byte-level models also show more than 4x encoding-length differences for some language pairs. The authors tie this to cost, latency, and context limits. — [Petrov et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/74bb24dca8334adce292883b4b651eda-Abstract.html); [arXiv 2305.15425](https://arxiv.org/abs/2305.15425v1)
- Tokenizer compression correlates with downstream performance, more strongly for generation than classification and for smaller models. The authors propose compression as an intrinsic indicator of tokenizer quality. — [Goldman et al., Findings ACL 2024](https://arxiv.org/abs/2403.06265)

**Matched-pair checkpoints**
- The Bolmo Hugging Face card lists Bolmo 1B, Bolmo 7B (from Olmo 3 7B), Bwen-8B (from Qwen3-8B-Base) and Llama-B-8B (from Meta-Llama-3-8B), each with a Stage1 checkpoint. — [allenai/Bolmo-7B model card](https://huggingface.co/allenai/Bolmo-7B)
- Bolmo 7B is byteified from Olmo 3 7B and Bolmo 1B from OLMo 2 1B. The paper compares against an Olmo 3 model continue-trained on the same data for the same token count. — [Bolmo paper](https://arxiv.org/html/2512.15586)

### Inferences
- **Proposed definition of "inference budget":** the compute, time, and memory needed to process a fixed piece of input text and emit a fixed allowance of output text, both measured in UTF-8 bytes (or Unicode characters). Report for each model and condition:
  - (a) encoded length per input: tokens or patches, and bytes/unit (the compression rate);
  - (b) theoretical FLOPs per byte, BLT/Bolmo-style;
  - (c) wall-clock prefill and decode latency per example at batch 1, plus throughput at a fixed batch size;
  - (d) peak GPU memory;
  - (e) accuracy.
  
  Then compare accuracy at matched cost, either along a Pareto frontier or as "accuracy at ≤X ms per 100 input bytes."
- **Output budget must also be byte-matched.** Bolmo's `max_new_tokens` counts bytes ([model card](https://huggingface.co/allenai/Bolmo-7B)). Setting `max_new_tokens=32` for both model types would let the subword model emit about 4x more text. Cap generation at the same number of output bytes, e.g., k × the gold length in bytes, and truncate subword outputs after decoding.
- **Perturbations change the cost itself.** Noise usually lowers subword compression (typos fragment into more tokens), so subword cost rises on perturbed inputs while byte cost stays flat per byte. Report the change in encoded length from clean to perturbed as its own result. This plausibly explains part of any robustness effect. The BLT/ByT5 bytes-per-token figures (3.7–4.4 for English) are the baseline to compare against.
- **Mixed-script cost asymmetry.** Devanagari characters take 3 bytes in UTF-8 (a standard property of the encoding), so byte models pay about 3x per Hindi-script character, while Latin-script Hinglish costs 1 byte per character. Petrov et al.'s observation that byte models also show more than 4x length disparity across languages supports reporting budgets per script.
- **Model pairing.** Use the Bolmo-family pairs (Bolmo-1B vs OLMo-2-1B, Bolmo-7B vs Olmo-3-7B, Bwen-8B vs Qwen3-8B-Base, Llama-B-8B vs Llama-3-8B) as the primary controlled comparison: same parent weights and data lineage, only the input representation differs. Treat BLT and ByT5 as secondary, uncontrolled comparisons.
- Since ByT5 is slowest on long-input, short-output tasks, and short extraction/copying is exactly that shape, latency results for this study may favor subword models even where accuracy favors bytes. That tension is the "advantage depends on inference budget" hypothesis.

### Gaps
- The Bolmo paper's exact kernels and per-model FLOPs-per-byte table were in truncated portions; check the PDF appendix directly.
- I found no source reporting Bolmo or BLT latency on consumer or Colab GPUs (T4, L4, A100).
- The claim that Bolmo was published in Nature (7 Oct 2026) comes only from a secondary aggregator ([aiweekly](https://aiweekly.co/alerts/nature-paper-retrofits-olmo-qwen-and-llama-into-byte-llms)); not verified against the journal.
- I could not confirm whether Bwen-8B and Llama-B-8B are the "October 2026 checkpoints" the student refers to, or their release dates.

## 2. Perturbation generation: tools, citable taxonomies, and preserving the gold answer

### Takeaway
Two noise taxonomies are directly citable for byte vs subword comparisons and nearly identical: ByT5's five noise types and BLT's noised HellaSwag (Drop, Repeat, AntSpeak, UpperCase, RandomCase). Extend them with realistic noise from NL-Augmenter (butter-fingers keyboard typos, whitespace), nlpaug (KeyboardAug, OcrAug, random insert/substitute/swap/delete, SpellingAug), and Unicode attacks from "Bad Characters" (homoglyphs, invisible characters, reorderings). Make perturbations seeded and parameterized by rate, and check that each one preserves the answer.

### Cited Findings
- **ByT5 noise taxonomy:**
  - Drop: each character dropped with 10% probability.
  - Repetitions: 20% of characters selected; each gets 1–3 repeats, equally likely.
  - Antspeak: every character capitalized and space-padded ("an owl" → "A N   O W L").
  - Uppercase.
  - Random case.
  
  Case noise applies only to cased scripts. There are two settings: "learnable" (noise at fine-tune and eval) and "unseen" (eval only; XNLI only, because generative TyDiQA outputs can't be expected to undo unseen corruptions). — [ByT5 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **ByT5 results:** under random-case noise, mT5 loses "−25.7 and −14.3 points" while ByT5 "only drops by −1.5 and −0.2 points." Clean XNLI is 81.1 for mT5 and 79.7 for ByT5. — [ByT5 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **BLT noised HellaSwag:** AntSpeak; Drop (10% of characters); RandomCase (50/50); Repeat (20% of characters, up to 4 times); UpperCase. — [BLT paper](https://arxiv.org/html/2412.09871v1)

  Scores for Llama 3 (1T tokens) / Llama 3.1 (16T) / BLT (1T):

  | Noise | Llama 3 1T | Llama 3.1 16T | BLT 1T |
  |---|---|---|---|
  | Average | 56.9 | 64.3 | 64.3 |
  | AntSpeak | 45.6 | 61.3 | 57.9 |
  | Drop | 53.8 | 57.3 | 58.2 |
  | RandomCase | 55.3 | 65.0 | 65.7 |
  | Repeat | 57.0 | 61.5 | 66.6 |
  | UpperCase | 72.9 | 76.5 | 77.3 |

  The text claims an "average advantage of 8 points," but the table difference is 7.4. Note too that Llama 3.1, trained on 16x more data, matches BLT's average: data scale can substitute for byte-level input.
- **BLT on CUTE:** average 54.1 for BLT vs 27.5 (Llama 3) and 20.0 (Llama 3.1). BPE models are better on Del Word and Ins Word. — [BLT paper](https://arxiv.org/html/2412.09871v1)
- **Bolmo on character tasks:** Bolmo 7B scores CUTE 78.6 and EXECUTE 71.6, vs Olmo 3 7B at 56.9 and 55.1 and BLT 7B at 52.3 and 46.3. Bolmo trained on about 75M tokens of CUTE-style synthetic data, which the authors credit for the skill. That is a confound when attributing character skill to bytes alone. — [Bolmo paper](https://arxiv.org/html/2512.15586)
- **NL-Augmenter** (participatory framework): 117 transformations and 23 filters, many modeling noise and human error. `butter_fingers_perturbation` swaps letters with QWERTY neighbors (p = 0.05). `whitespace_perturbation` adds or removes spaces (p_add = 0.05, p_remove = 0.1, as used in a secondary paper). — [NL-Augmenter arXiv 2112.02721](https://arxiv.org/abs/2112.02721v1); defaults as reported in [arXiv 2403.17220](https://arxiv.org/pdf/2403.17220)
- **nlpaug** (MIT license; cite as Edward Ma, 2019): character-level KeyboardAug (nearby-key typos), OcrAug (OCR confusions), RandomAug (insert/substitute/swap/delete); word-level SpellingAug (dictionary of common misspellings). — [nlpaug GitHub](https://github.com/makcedward/nlpaug)
- **TextFlint:** universal and task-specific transformations, all "linguistically based," each with human evaluation, plus subpopulations and adversarial attacks. The authors ran over 67,000 evaluations; BERT accuracy fell by "more than 50%" on some tasks. — [TextFlint arXiv 2103.11441](https://arxiv.org/abs/2103.11441)
- **"Bad Characters":** invisible characters, homoglyphs, reorderings, and deletions. One imperceptible edit noticeably degrades models and three edits break most of them, including commercial systems. — [Boucher et al., arXiv 2106.09898](https://arxiv.org/abs/2106.09898?context=cs); code at [nickboucher/imperceptible](https://github.com/nickboucher/imperceptible)
- **Unicode confusables:** the standard reference is Unicode Technical Standard #39 (Unicode Security Mechanisms) and its confusables data. — [UTS #39](https://www.unicode.org/reports/tr39/)
- **"Tokenization Falling Short"** (Findings EMNLP 2024): character- and token-level typo noise injected into MMLU, TruthfulQA, GSM8K, HumanEval. Scaling helps but does not remove the problem; BPE-dropout mitigates it. Code and data are in TKEval. — [arXiv 2406.11687](https://arxiv.org/pdf/2406.11687); [ACL Anthology](https://preview.aclanthology.org/dashboard/2024.findings-emnlp.86)
- **Frameworks to cite for invariance-style testing:**
  - CheckList: behavioral testing with invariance (INV) tests — [Ribeiro et al., ACL 2020](https://aclanthology.org/2020.acl-main.442/)
  - TextAttack: attacks and augmentation — [Morris et al., EMNLP 2020 demos](https://aclanthology.org/2020.emnlp-demos.16/)
  - Robustness Gym: unifies subpopulations, transformations, eval sets, and attacks — [Goel et al., NAACL 2021 demos](https://aclanthology.org/2021.naacl-demos.6/)

### Inferences
- **Suggested taxonomy** with citations: (i) ByT5/BLT synthetic set (Drop, Repeat, AntSpeak, UpperCase, RandomCase); (ii) realistic typos (keyboard neighbor, transposition, OCR confusion, common misspelling); (iii) formatting (whitespace insert/delete, punctuation insert/delete/swap such as hyphens in SKUs, case); (iv) Unicode (homoglyph per UTS #39, zero-width characters, NFC/NFKC variation, Devanagari/Latin script mixing); (v) naturally occurring variation (Hinglish spelling variants, transliteration). Sweep the noise rate (e.g., 0, 2.5, 5, 10, 20% of characters) to get degradation curves, not single points.
- **Two different gold definitions; keep them separate:**
  - Copy fidelity: the gold is the perturbed span exactly as it appears ("copy the model number from the text").
  - Canonical recovery: the gold is the clean canonical form ("what product ID is the user asking about?").
  
  Byte models may excel at the first and not the second. Mixing them would confound results.
- **Ways to preserve the gold answer:**
  - (1) For recovery tasks, perturb only the context and not the answer span, using MAVE's character offsets or other protected spans, or perturb the span on purpose and keep the canonical gold.
  - (2) Use CheckList-style INV logic: the gold must stay unchanged.
  - (3) Programmatically reject perturbations that create a different valid answer, e.g., a typo that turns one SKU into another existing SKU, a homoglyph that changes digits, or a deleted hyphen that merges two tokens into a different ID.
  - (4) Human-validate a sample (e.g., 100–200 items) and report the agreement rate.
  - (5) Fix seeds and release the perturbation scripts and the perturbed sets.
- Because Bolmo trained on CUTE-style data, character-manipulation results may reflect training data rather than the byte interface. Messy-text copying and extraction is not the CUTE format, which makes it a cleaner test.

### Gaps
- I did not verify current defaults in the NL-Augmenter repository (the probabilities above come from a secondary paper) or TextFlint's exact transformation counts. The arXiv abstract gives none.
- I found no off-the-shelf, citable Hinglish or Devanagari-specific perturbation tool in this search (another researcher covers Hinglish datasets).
- ByT5's Table 6 cells were partially garbled in extraction; only the text-stated random-case numbers are reliable.

## 3. Datasets for product identifiers/names and short extraction

### Takeaway
For product identifiers, the strongest candidates are Amazon ESCI (Apache-2.0, real messy shopping queries), MAVE (character-offset attribute spans on about 2.2M Amazon products, good for exact-match span extraction, but the text must be reconstructed from Amazon 2018 metadata), and WDC Products (cross-shop offers of the same product, good for name and identifier variation). Add synthetic structured extraction (order IDs, emails, phone numbers, SKUs). It is easy to generate, has exact gold, and has no license problems.

### Cited Findings
- **Amazon ESCI (Shopping Queries Dataset):** about 130K queries and 2.6M relevance judgements in English, Japanese, and Spanish; Apache-2.0 license. — [ESCI paper (ar5iv 2206.06588)](https://ar5iv.arxiv.org/html/2206.06588); license per [esci-data mirror](https://github.com/Pixee-Bot-Python/esci-data) and the [eCeLLM dataset table](https://arxiv.org/pdf/2402.08831)
- **MAVE:**
  - About 3M attribute-value annotations over 2.2M cleaned Amazon product profiles, 1,257 categories, 705 unique attributes, plus a negative set (1.25M products with no evidence for the attribute).
  - JSON Lines; each evidence span has a paragraph id and character `begin`/`end` offsets, so it fits span extraction.
  - The repo ships labels only. Product text must be rebuilt from Amazon Review Data (2018) `All_Amazon_Meta.json`, which requires access, using an Apache Beam script.
  
  — [MAVE GitHub](https://github.com/google-research-datasets/MAVE)
- **WDC Products:**
  - Built from schema.org-annotated offers from 3,259 e-shops (extracted 2020): 11,715 offers describing 2,162 product entities.
  - 27 variants that vary corner-case share, the share of unseen entities, and dev-set size; pair-wise and multi-class formulations.
  - All matchers struggle with unseen entities.
  
  — [WDC Products arXiv 2301.09521](https://arxiv.org/abs/2301.09521v2); [Uni Mannheim announcement](https://www.uni-mannheim.de/dws/news/multi-dimensional-entity-matching-benchmark-wdc-products-released/)
- **Noisy NER:** WNUT 2017 (novel and emerging entities in user-generated text) is the standard citable set. — [Derczynski et al., W17-4418](https://aclanthology.org/W17-4418/)
- The WNUT workshop scope explicitly includes NER, normalization, and other core NLP tasks over social media, forums, reviews, and similar text. — [WNUT CFP](https://aclweb.org/portal/node/5980)

### Inferences
- **Suggested test-set construction** (2–4 k items per set is feasible; see the statistics section):
  - (A) Product ID copy and extraction: pull model numbers and SKUs from ESCI product titles or WDC offers, frame as "extract the model number," perturb with section 2's taxonomy.
  - (B) Attribute extraction: MAVE spans with clean and perturbed context; strict exact match on the span.
  - (C) Synthetic structured extraction: template-generated order IDs, emails, phone numbers (Indian formats), PIN codes, and UPI-like handles embedded in noisy sentences. Gold is exact, there is no licensing risk, and the data can be released freely.
  - (D) Hinglish and mixed-script queries (from other researchers' datasets).
- WDC's "unseen entities" split is a natural hook: identifiers the model has never seen are where byte-level copying should help most.
- **Licensing:** release perturbation scripts plus IDs for MAVE and Amazon-derived text instead of redistributing the text. Release the synthetic set and ESCI-derived items (Apache-2.0) in full.
- Extractive QA (SQuAD-style) is a reasonable generic control task, but I did not research its license or size here.

### Gaps
- No license found for MAVE (the GitHub page links a License section but the text wasn't retrieved) or for WDC Products; check the repos and pages directly.
- Did not research Amazon Product QA, SQuAD, or CoNLL details (sizes, licenses) in this pass.
- No public SKU or model-number benchmark designed for exact-match copying turned up. That gap could be part of the paper's contribution.

## 4. Evaluation protocol for exact-match/copying and statistical rigor

### Takeaway
Use base models with identical few-shot prompts and greedy decoding, and an output cap measured in bytes. Score strict exact match as primary, with normalized EM and character error rate (CER) as secondary. Define the robustness gap as clean accuracy minus perturbed accuracy on the same items. Test differences with paired methods: McNemar for one model clean vs perturbed or two models on the same items, and paired bootstrap CIs for gaps and differences-in-gaps. Run a power analysis up front; Card et al. show underpowered NLP comparisons are common.

### Cited Findings
- No instruct variants of Bolmo are listed on the Hugging Face card. — [Bolmo-7B card](https://huggingface.co/allenai/Bolmo-7B)
- The authors report that adding an instruction-tuned Olmo 3's weight delta to base Bolmo transfers instruction following. — [Bolmo summary](https://www.alphaxiv.org/abs/2512.15586.md)
- Task-arithmetic post-training "does not always work" (Appendix D). — [Bolmo paper](https://arxiv.org/html/2512.15586)
- Bolmo's `generate` example uses `max_new_tokens` counted in bytes and sampling at temperature 0.1. It loads with `trust_remote_code=True` and needs `xlstm==2.0.4` and transformers ≥ 4.57.3. — [Bolmo-7B card](https://huggingface.co/allenai/Bolmo-7B)
- ByT5 was evaluated after fine-tuning (learnable noise applied during fine-tuning); its noise results are not zero-shot prompting results. — [ByT5 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **Statistical power (Card et al., EMNLP 2020):** underpowered experiments are common in NLP. Small GLUE test sets mean most comparisons to state of the art lack power. A 2,000-sentence MT test set gives about 75% power to detect a 1 BLEU difference. The authors release power-analysis notebooks. — [Card et al. 2020](https://aclanthology.org/2020.emnlp-main.745); [arXiv 2010.06595](https://arxiv.org/pdf/2010.06595); notebooks at [github.com/dallascard/NLP-power-analysis](https://github.com/dallascard/NLP-power-analysis)
- **Significance-test guidance for NLP:** [Dror et al., ACL 2018, "The Hitchhiker's Guide to Testing Statistical Significance in NLP"](https://aclanthology.org/P18-1128/); paired bootstrap resampling: [Koehn, EMNLP 2004](https://aclanthology.org/W04-3250/)

### Inferences
- **Prompting:**
  - Use base models (all Bolmo-family pairs are base) with a fixed 3–5-shot format.
  - Delimit the answer, e.g., `Answer: <...>` followed by a newline stop.
  - Use greedy decoding. Don't copy the model card's temperature 0.1 sampling.
  - Use the same few-shot exemplars for every model; the exemplars should be clean.
  - Stop at the first newline. Strict EM compares the raw string after stripping only leading and trailing whitespace.
  - Report normalized EM (case-fold, Unicode NFKC, collapse whitespace, strip punctuation) as secondary. The gap between strict and normalized EM is itself a finding about formatting fidelity.
  - Add CER (character edit distance divided by gold length) to separate near-misses from failures.
- **Constrained decoding:** offer it as an ablation only. Constraining output to substrings of the input turns extraction into selection, which removes the copying difference being measured. Byte vs token-level constraints also aren't comparable implementations.
- **Robustness metrics:**
  - Absolute gap: Δ = Acc_clean − Acc_perturbed.
  - Relative retention: Acc_perturbed / Acc_clean, so models with different clean accuracy can be compared.
  - Test the main hypothesis as a difference-in-differences: Δ_subword − Δ_byte within each matched pair.
  - Use a paired bootstrap over items (resample item IDs, recompute both models' clean and perturbed accuracy, 10k resamples) for a 95% CI on the difference-in-differences.
  - Use McNemar's exact test for single paired comparisons, with Holm–Bonferroni correction across the many (model × noise type × rate) tests.
- **Rough sample sizes** (my calculation with the standard McNemar formula, not from a fetched source; verify with Card et al.'s notebooks): at α = 0.05 and 80% power, detecting a 5-point accuracy difference with about 15% discordant pairs needs roughly 470 paired items. Detecting 3 points with about 10% discordance needs roughly 870. Differences-in-differences need more. Budget about 1,000–2,000 items per task × condition. A few thousand items per task is a reasonable target.
- **Seeds:** with greedy decoding the only randomness is the perturbation sampling. Generate 3–5 independently seeded perturbed copies of each test set and report the mean ± SD across them, in addition to the item-level bootstrap.
- **Latency protocol:**
  - Warm up first and synchronize the GPU before timing.
  - Report batch-1 prefill and decode separately, plus batch-N throughput.
  - Use the same precision (bf16) and attention implementation for each pair.
  - Report median and p90 over at least 100 runs.
  - Disclose kernels: Bolmo uses custom mLSTM kernels, BLT and HF use their own paths.
  - Because Bolmo only showed competitive speed at batch 1, present batch-1 and batched results separately and state that byte-model inference stacks are less mature.

### Gaps
- I did not fetch a source giving McNemar sample-size tables or worked examples for differences-in-differences in NLP; the numbers above are my own back-of-envelope calculations.
- I found no published protocol specific to exact-copy evaluation of byte vs subword LLMs; the protocol above is synthesized.
- Did not verify whether BLT or Bolmo have instruct versions usable for zero-shot prompting.

## 5. Compute feasibility (Colab/Kaggle/T4/A100) and latency pitfalls

### Takeaway
Inference-only evaluation of 1B–8B models on a few thousand short examples is feasible on a single 24–80 GB Ampere-or-newer GPU (L4, A10, A100) in tens of GPU-hours. Free tiers (Kaggle T4×2 or P100, about 30 h/week; Colab T4) work for the 1B models but are awkward for 7–8B ones. T4 lacks bf16 and FlashAttention-2, and the byte models' custom kernels may not run on it. Latency numbers from T4s won't be comparable to the papers' H100 figures. Measure accuracy on whatever hardware is available, and measure latency on one consistent Ampere+ GPU.

### Cited Findings
- **Kaggle free GPU:** commonly reported as about 30 GPU-hours/week (resetting Saturday UTC; some users get 30–41 h), with one P100 (16 GB) or two T4s, and session limits of 9–12 h. Kaggle doesn't publish a fixed number and quotas change. — [gpuperhour](https://gpuperhour.com/blog/free-cloud-gpus-and-credits); [aimultiple](https://aimultiple.com/free-cloud-gpu); [towardsdatascience](https://towardsdatascience.com/?p=111441); [PyPI kgz](https://pypi.org/p/kgz)
- **FlashAttention-2** supports Ampere, Ada, and Hopper (A100, RTX 3090/4090, H100). Turing GPUs (T4, RTX 2080) were not supported in the README versions found, which pointed users to FlashAttention 1.x. bf16 requires Ampere or newer. — [flash-attn PyPI (2.5.3 README)](https://pypi.org/project/flash-attn/2.5.3)
- **Bolmo 7B** weights are stored as F32 safetensors (about 8B parameters). It needs `trust_remote_code`, `xlstm==2.0.4`, and Python ≥ 3.11. No Inference Provider serves it, and vLLM/SGLang support isn't confirmed. — [Bolmo-7B card](https://huggingface.co/allenai/Bolmo-7B)
- **Bolmo throughput reference:** about 125 bytes/s decode at batch 1 on an H100. Batched inference isn't yet efficient, and Aleph Alpha's vLLM fork is the only cited attempt at efficient batched latent-tokenizer inference. — [Bolmo paper](https://arxiv.org/html/2512.15586)
- **BLT** says its implementation may not match tokenizer models on wall-clock. — [BLT paper](https://arxiv.org/html/2412.09871v1)
- **ByT5** inference is up to about 10x slower than mT5 on long-input, short-output tasks. — [ByT5 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2105.13626)

### Inferences
- **Memory:** in bf16, 8B parameters is about 16 GB of weights plus a small KV cache for short prompts. That fits a 24 GB L4/A10 or an A100. On a single 16 GB T4 it doesn't fit without 8-bit or 4-bit quantization, which would add a confound unless applied identically to both members of a pair. Kaggle's 2×T4 can shard an 8B model, but sharding distorts latency. 1B models (Bolmo-1B 1.47B, OLMo-2-1B) fit comfortably on a T4 in fp16.
- **Time estimate (order of magnitude, extrapolated from Bolmo's H100 figure):** a short example has about 200–500 prompt bytes with few-shot context and about 20–50 output bytes, so byte-model decode is about 0.2–0.4 s at about 125 bytes/s plus small prefill, about 0.5 s per example on an H100.
  - 3,000 items × about 6 conditions × 8 models × 0.5–2 s ≈ 40–160 GPU-hours on lesser GPUs.
  - Subword models with batching are much faster.
  - So accuracy runs for all models fit in roughly 1–3 weeks of Kaggle quota, or a few days on a rented A100 or L4. Cut costs by trimming conditions (fewer noise rates) and by batching the subword models for accuracy runs; time latency only on a subsample (e.g., 200 items).
- **Pitfalls to document in the paper:**
  - Batching: Bolmo is optimized for batch 1, while subword HF and vLLM paths are optimized for batching.
  - Padding: byte models have very different sequence lengths.
  - KV-cache and attention backends differ (FA2 vs SDPA vs eager).
  - First-call compilation and Triton JIT need warm-up.
  - Precision: F32 checkpoints must be cast to bf16, or fp16 on T4, with possible numerical issues.
  - `max_new_tokens` semantics differ (bytes vs tokens).
  - T4 vs H100 numbers are not comparable to the papers'.
- **Hardware recommendation:** if any budget exists, a few dollars per hour of A100 or L4 time (Colab Pro, or credits through an institute) makes the 7–8B pairs practical. Otherwise restrict to the Bolmo-1B vs OLMo-2-1B pair plus 4-bit 7–8B pairs, with quantization disclosed.

### Gaps
- No official Kaggle or Colab quota documentation was retrieved, and current Colab free-tier GPU types and limits were not verified.
- Whether Bolmo's xlstm/TFLA kernels and BLT's code run on Turing (T4) or need Ampere+ was not confirmed.
- No measured T4, L4, or A100 latency for Bolmo, BLT, or ByT5 was found.

## 6. Publication venues (late 2026 – 2027) and what each values

### Takeaway
The most concrete near-term target is the **EACL 2027 Student Research Workshop**: undergraduate first authors are eligible, it explicitly encourages negative results, it offers a pre-submission mentorship deadline of 6 Nov 2026, and direct submission closes 15 Dec 2026. Next come the **ACL 2027 SRW** (Kyoto, Aug 2027; deadline estimated around March 2027) and a **January 2027 ARR submission targeting ACL 2027 or Findings** if results are strong. A **2027 TokShop** (the tokenization workshop, non-archival, ran at ICML 2025 and COLM 2026) would be the ideal topical venue if it recurs, along with ACL-family workshops like CALCS and WNUT. The October 2026 ARR cycle (for NAACL/COLING 2027) closed on 12 Oct 2026.

### Cited Findings
**ARR main conferences**
- The October 2026 ARR cycle: submission Oct 12, reviews due Nov 16, author response Nov 24–30, meta-reviews Dec 17, cycle end Dec 20. NAACL 2027 and COLING 2027 have final ARR submission Oct 12, 2026 and commitment Dec 23, 2026. EACL 2027's final ARR submission was Aug 3, 2026 (commitment Oct 11, 2026). For ACL 2027 the page lists only "January 2027" as the final ARR submission, with no exact day. — [ARR dates](https://aclrollingreview.org/dates)
- NAACL 2027 runs 1–5 June 2027 in San Francisco (from a mailing-list CFP). — [NAACL 2027 CFP posting](https://list.sigdial.org/empathy/thread/HMN4FJ3FJ6OM6KZHGI5UVD3UR7DOQ64M)
- ACL 2027 (65th Annual Meeting) is in Kyoto, Japan, 17–22 August 2027. Its ARR and commitment deadlines are listed as TBA. — [2027.aclweb.org](https://2027.aclweb.org/); [ACL meetings page](https://www.aclweb.org/portal/acl)
- A third-party newsletter projects the ACL 2027 deadline as January 2027; this is an estimate. — [OpenCurious](https://www.opencurious.com/ai-conference-deadlines/acl-2027)

**EACL 2027 SRW (confirmed)**
- Eligibility: undergraduate to senior PhD; "the first author MUST be a student (undergraduate or graduate)."
- Formats: short papers of 4 pages (+1 page if accepted), long papers of 8 (+1), and thesis proposals.
- Papers can be archival or non-archival; non-archival papers may go to any future venue except another SRW. ARR-reviewed papers can be committed.
- Deadlines (AoE):
  - Mentorship draft: Nov 6, 2026
  - Mentor feedback: Dec 5, 2026
  - Direct submission: Dec 15, 2026
  - ARR commitment: listed as "December 22, 2027," almost certainly a typo for 2026
  - Notification: Jan 5, 2027
  - Camera-ready: Jan 19, 2027
  - Grant application: Jan 21, 2027
- The conference runs March 9–14, 2027 (Athens, per search summary). The call states: "we encourage the submission of studies with negative results." Accepted papers are presented in main-conference poster sessions.

— [EACL 2027 SRW call](https://2027.eacl.org/calls/srw/)

**Other SRWs**
- ACL 2026 SRW deadline: 18 March 2026; ACL 2024 SRW: 1 June 2024. The ACL 2027 SRW call wasn't found. Estimate: March–May 2027. — [ACL SRW 2026 portal](https://www.aclweb.org/portal/node/14392); [ACL 2026 SRW page](https://2026.aclweb.org/calls/student_research_workshop/)
- No NAACL 2027 SRW call found. The NAACL 2025 SRW deadline was 1 Dec 2024 (5-page limit), so a NAACL 2027 SRW deadline around Dec 2026 – Jan 2027 is an estimate. — [NAACL SRW 2025](https://aclweb.org/portal/node/5968)

**Workshops**
- **TokShop:** the 2nd Tokenization Workshop ran at COLM 2026 (San Francisco, 9 Oct 2026).
  - Deadline was 23 June, extended to 26 June 2026; notification 24 July 2026.
  - Non-archival: research papers up to 9 pages, extended abstracts up to 2 pages; OpenReview, double-blind.
  - Topics explicitly include "alternative input representations, such as patches, bytes, or pixels," multilingual tokenization and failure modes, and statistical analysis such as compression.
  - The 1st TokShop was at ICML 2025 (deadline 30 May 2025). No 2027 edition announced.
  
  — [TokShop site](https://tokenization-workshop.github.io/); [ACL portal TokShop @ COLM 2026](https://www.aclweb.org/portal/node/14503)
- **CALCS** (code-switching): 7th edition at NAACL 2025 (3 May 2025). It accepted regular (archival), non-archival, and cross-submitted papers, and ran a shared task on evaluating synthetic code-switched text. No 2026 or 2027 call found. — [CALCS 2025 CFP](https://aclweb.org/portal/node/6048); [ACL Anthology CALCS](https://aclanthology.org/venues/calcs)
- **WNUT:** 10th edition at NAACL 2025 (deadline 30 Jan 2025; 17 papers in proceedings); 2024 at EACL. Scope covers core NLP over user-generated text, including normalization. No 2026 or 2027 edition found. — [WNUT CFP](https://aclweb.org/portal/node/5980); [ACL Anthology WNUT](https://aclanthology.org/venues/wnut)
- **Insights from Negative Results in NLP:** most recent CFP found was Insights 2025 at NAACL (deadline 30 Jan 2025). It values negative results, ablations showing components matter less than reported, and suspiciously strong trivial baselines. Short papers of up to 4 pages in 2022. No 2026 or 2027 call found. — [ACL portal Insights](https://www.aclweb.org/portal/node/5984); [Insights 2025 proceedings](https://preview.aclanthology.org/fix-sig-urls/2025.insights-1.pdf)
- **ICLR:** the standalone Tiny Papers track (2023–2024) was folded into workshops from ICLR 2025, with each workshop encouraged to run its own tiny or short paper track. The ICLR 2026 and 2027 workshop guides repeat this and bar AI-generated papers in those formats. — [ICLR 2025 Tiny Papers call](https://iclr.cc/Conferences/2025/CallForTinyPapers); [ICLR 2027 workshop guidelines](https://iclr.cc/Conferences/2027/WorkshopGuidelines)
- The ACL workshop-proposal deadline for the 2027 cycle was 4 Sep 2026, so 2027 workshop CFPs aren't out yet. — [Joint call for workshop proposals 2027](https://www.aclweb.org/portal/content/joint-call-workshops-proposals-2027)

**Indian venues**
- **FIRE 2026:** 18th edition, 17–20 December 2026, Kolkata. The 2025 edition ran a Code-Mixed IR (CMIR) track; no 2026 code-mixed track was confirmed. FIRE working notes appear in CEUR-WS. — [FIRE 2026 EasyChair CFP](https://easychair.org/cfp/FIRE2026); [CEUR Vol-4173](https://ceur-ws.org/Vol-4173/T3-1.pdf)
- **ICON 2026:** no details found. Past editions run in December in India with deadlines around late September–October, and are indexed in the ACL Anthology (ICON 2024: AU-KBC Chennai, 19–22 Dec 2024). — [ICON 2024](https://www.au-kbc.org/icon2024/); [ICON 2021 CFP](https://www.aclweb.org/portal/node/4899)
- **CODS-COMAD:** no 2027 call found; the CODS 2026 main-track call was "to be announced soon." Past calls ran June–August for December or January conferences. — [CODS 2026 call](https://ikdd.acm.org/cods-2026/call-for-main-track-papers.php); [CODS-COMAD 2024 CFP](https://www.acm.org/articles/acm-india-bulletins/2023/cods-comad-2024)

**Journals**
- TMLR (Transactions on Machine Learning Research) accepts rolling submissions; no fixed deadline. — [TMLR](https://jmlr.org/tmlr/)

### Inferences
**Suggested timeline**

| When | Step |
|---|---|
| Nov 6, 2026 | Submit a draft (pilot results on 1B pairs plus one or two tasks) to the EACL 2027 SRW mentorship program |
| Dec 15, 2026 | Submit a 4-page short paper to EACL 2027 SRW, or non-archival if planning to extend |
| Jan 2027 | If results are strong, extend to an 8-page paper for ARR January 2027 → ACL 2027 / Findings (estimate) |
| ~Mar–May 2027 | Fallback: ACL 2027 SRW (estimate) |
| 2027 | Present at TokShop 2027 if announced (non-archival, so it doesn't block archival publication), and at code-switching or noisy-text workshops co-located with ACL/EMNLP 2027 |
| Dec 2026 or later | FIRE/ICON for the Hinglish component |

**What each venue values**
- SRWs: student-led, clean methodology, mentorship; negative results welcomed at EACL.
- TokShop: tokenization-specific analysis, including bytes and compression.
- CALCS: code-switching resources and evaluation.
- WNUT: noisy user-generated text and normalization.
- Insights: well-explained negative or null results.
- ICON/FIRE: Indian-language resources and shared tasks.
- TMLR: correctness over novelty; accepts solid empirical studies without a novelty bar (this characterization isn't verified in this pass).

### Gaps
- No 2027 calls found for ACL SRW, NAACL SRW, TokShop, CALCS, WNUT, Insights, MRL, LoResLT, VarDial, GEM, or BlackboxNLP; these workshops weren't searched individually beyond those listed.
- ICON 2026 and CODS-COMAD 2027 dates not found.
- ICLR 2027 workshop paper deadlines (historically around early February) weren't retrieved; treat as an estimate.
- The EACL 2027 location (Athens) comes from a search summary, not the fetched SRW page.

## 7. What makes a small evaluation paper publishable (with examples)

### Takeaway
Small tokenization and robustness evaluation papers get into top venues when they offer at least one of:
- a reusable benchmark (CUTE),
- a clear controlled comparison that isolates one variable (BLT's same-data Llama 3 baseline; Bolmo's parent vs byteified pairs),
- a careful negative or nuanced result,
- an analysis that changes how people measure things (Petrov's cross-language length disparity, Goldman's compression-performance link).

For this student, the publishable package is: a released messy-text exact-match benchmark (product IDs, Hinglish, mixed-script, structured extraction) with perturbation scripts; a matched-pair design using byteified checkpoints and their parents; byte-normalized cost reporting; and an honest account of where byte models don't win.

### Cited Findings
- **CUTE** (Edman, Schmid, Fraser; EMNLP 2024 main, pp. 3017–3026, about 10 pages): a small synthetic benchmark (spelling, inverse spelling, containment, similarity, insertion/deletion/substitution/swap). Key finding: LLMs know their tokens' spellings but struggle to use that knowledge. — [ACL Anthology 2024.emnlp-main.177](https://aclanthology.org/2024.emnlp-main.177); [arXiv 2409.15452](https://arxiv.org/abs/2409.15452v1)
- CUTE was then adopted as a headline metric by both BLT and Bolmo, showing that small benchmarks get reused. — [BLT paper](https://arxiv.org/html/2412.09871v1); [Bolmo paper](https://arxiv.org/html/2512.15586)
- **"Tokenization Falling Short"** (Findings EMNLP 2024): an evaluation-only study (typo injection into existing benchmarks plus probing) that released its code and data (TKEval). It found scaling helps, typos still hurt, and BPE-dropout mitigates. — [arXiv 2406.11687](https://arxiv.org/pdf/2406.11687)
- **Petrov et al.** (NeurIPS 2023): pure tokenization-length analysis with no model training, published at a top venue. — [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/74bb24dca8334adce292883b4b651eda-Abstract.html)
- **Goldman et al.** (Findings ACL 2024): a controlled study varying only the tokenizer and linking compression to downstream performance. — [arXiv 2403.06265](https://arxiv.org/abs/2403.06265)
- **BLT's controlled-baseline lesson:** BLT's noise advantage is clear against the same-data Llama 3 (1T tokens), but Llama 3.1 trained on 16T tokens ties BLT on average noise robustness (64.3 vs 64.3). — [BLT paper](https://arxiv.org/html/2412.09871v1)
- **Bolmo's confounds:** CUTE gains are partly attributed to about 75M tokens of CUTE-style training data. The authors also note some claims, such as more diverse outputs, are "not yet established." — [Bolmo paper](https://arxiv.org/html/2512.15586)
- **What venues ask for:** the EACL SRW explicitly encourages negative results, and the Insights workshop solicits ablations and negative findings. — [EACL 2027 SRW](https://2027.eacl.org/calls/srw/); [Insights 2025](https://preview.aclanthology.org/fix-sig-urls/2025.insights-1.pdf)
- **Statistical rigor:** reviewers increasingly expect power and significance analysis, since underpowered comparisons are common in NLP. — [Card et al. 2020](https://aclanthology.org/2020.emnlp-main.745)

### Inferences
- **Candidate novelty claims** (none found already done in this search; verify with the literature-review researcher):
  - (1) The first matched-pair (parent vs byteified) evaluation of exact-match copying and extraction under realistic messy-text noise, including Hinglish and Devanagari–Latin mixed script.
  - (2) Robustness reported as accuracy against byte-normalized cost (a Pareto view), not at equal tokens.
  - (3) Separating "copy fidelity" from "canonical recovery" (section 2). These are plausibly opposite effects for byte models.
  - (4) A released benchmark: product IDs, synthetic structured fields, Hinglish/mixed-script, seeded perturbation suite.
- **Expected-result framing:** the BLT and Llama 3.1 tie and ByT5's task-dependent slowdowns make a "byte models win on accuracy for X but lose on latency for Y, and data scale closes Z" result likely and still publishable. Negative-result-friendly venues (EACL SRW, Insights) reduce the risk if the hypothesis is only partly supported.
- **Rigor checklist reviewers will look for:**
  - matched pairs;
  - byte-matched input and output budgets;
  - strict vs normalized EM;
  - paired bootstrap CIs and McNemar tests with multiple-comparison correction;
  - several perturbation seeds;
  - human validation that gold answers are preserved;
  - latency methodology disclosure (hardware, batch, kernels, precision);
  - a limitations section on immature byte-model inference stacks and training-data confounds (CUTE-style data in Bolmo).

### Gaps
- I didn't retrieve reviewer guidelines or acceptance statistics for SRWs or workshops.
- I didn't find a recent (2025–2026) small evaluation paper specifically comparing Bolmo or BLT with subword parents on messy real-world text. This could be the novelty, or the search may have missed it; the literature-review researcher should check.

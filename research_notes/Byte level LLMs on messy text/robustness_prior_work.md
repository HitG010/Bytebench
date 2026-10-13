# Prior Work on Byte-Level vs Subword Robustness to Messy Text, and the Novelty Gap

Scope: the general robustness literature (byte/char/tokenizer-free vs subword) and what is still untested. Indic/Hinglish specifics and model-checkpoint availability are covered by other researchers. Research date: 13 Oct 2026. Each finding is dated by its paper's arXiv or venue date. Findings marked "(snippet)" come from search-result excerpts of the primary paper, not a full-text read. Treat their exact numbers as provisional until checked against the PDF.

---

## Q1. What did ByT5 (Xue et al., 2021 arXiv / TACL 2022) show about robustness to synthetic noise vs mT5, and at what cost?

### Takeaway
ByT5 was much more robust than parameter-matched mT5 to five synthetic character-noise types. Random case: −1.5 vs −25.7 XNLI points when the noise is learnable. The exception is unseen "Antspeak" spacing noise, which still cost ByT5 24.4 points. The price is high: 6.4–9.5× slower inference on XNLI classification and 3.7–6.3× slower on summarization. mT5 also still wins English classification at Large scale and above.

### Cited Findings
- **Noise types (May 2021 arXiv; TACL 2022).** Applied per character/codepoint:
  - *Drop*: 10% chance per character.
  - *Repetitions*: 20% chance; if selected, 1–3 repeats are appended.
  - *Antspeak*: each character is uppercased and padded with spaces ("A N   O W L").
  - *Uppercase*: every character uppercased.
  - *Random case*: each character's case set at random.

  — [ByT5, Xue et al.](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **Two settings.** In "learnable noise", noise is applied during fine-tuning and evaluation (XNLI zero-shot, TyDiQA-GoldP). In "unseen noise", it is applied at evaluation only (XNLI only). Note: TweetQA was *not* used in the noise experiments. — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **Table 6, degradation from clean** (Large models; clean XNLI mT5 81.1 / ByT5 79.7; clean TyDiQA F1 mT5 85.3 / ByT5 87.7). Columns are mT5 vs ByT5. — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)

  | Noise | Learnable XNLI | Learnable TyDiQA | Unseen XNLI |
  |---|---|---|---|
  | Drop | −10.2 vs −8.2 | −24.0 vs −19.5 | −18.3 vs −11.4 |
  | Repetitions | −8.5 vs −4.1 | −9.5 vs −3.0 | −12.3 vs −5.9 |
  | Antspeak | −32.0 vs −8.7 | −27.7 vs −4.8 | −34.4 vs **−24.4** |
  | Uppercase | −7.0 vs −1.5 | −8.0 vs −0.5 | −8.1 vs −1.7 |
  | Random case | −25.7 vs −1.5 | −14.3 vs −0.2 | −19.2 vs −5.9 |

- **Word-level and character-sensitive tasks favour ByT5 strongly.**
  - Dakshina transliteration CER: Small 20.7 (mT5) vs 9.8 (ByT5); XXL 16.6 vs 9.6.
  - Sigmorphon G2P WER: XXL 40.1 vs 13.8.
  - Inflection accuracy: XXL 78.0 vs 90.9.

  — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **Generation favours ByT5 at all sizes.** TweetQA BLEU-1: XXL 70.8 vs 72.0. DROP F1: Small 40.0 vs 66.6; XXL 71.2 vs 80.0. — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **Where mT5 wins.**
  - English classification at Large and above. GLUE: Large 87.6 vs 87.0; XXL 90.7 vs 90.1.
  - XNLI zero-shot at Large and above: XXL 85.0 vs 83.7.
  - XNLI translate-train at Base and above.

  — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **Compute caveats.**
  - Pre-training uses about 1.2× more operations at about 0.75× the sequences/sec (roughly +33% wall time).
  - Inference throughput, mT5 vs ByT5 (examples/sec):
    - XNLI: Small 8632 vs 1339 (6.4×); Large 1598 vs 168 (9.5×); XXL 261 vs 33 (8.0×).
    - GEM-XSum: 3.7–6.3× slower for ByT5.
    - Dakshina: 1.5–2.6× slower for ByT5.
    - G2P: about 1.0×, i.e. parity on short word-level inputs.
  - Fine-tuning steps for ByT5-Large vs mT5-Large: 1.2× on XNLI, 2.6× on TyDiQA, 4.5× on XSum; 2.5× *fewer* on Dakshina.

  — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **Matching method.** Models are parameter-matched, not FLOP-matched. ByT5 moves the vocabulary parameters (42% of mT5-Large) into a heavier 3:1 encoder:decoder stack. The authors attribute part of the gains to that heavier encoder. — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)

### Inferences
- ByT5's robustness gain is largest for case and spacing noise, which change subword segmentation drastically. It is smallest for deletion, which destroys information for any model. Whitespace-insertion-style perturbation of identifiers ("WH-1000XM5" → "WH 1000 XM5") is closest to Antspeak. That is the one noise type where even ByT5 lost heavily when the noise was unseen.
- Latency cost is task-shape dependent: near parity for short inputs and outputs (G2P), up to about 9.5× for longer classification inputs. Short product-ID extraction tasks are likely near the cheap end. This is a testable prediction, not a finding.

### Gaps
- ByT5 only tested *synthetic* noise, on classification and extractive QA. It did not test exact-match copying of alphanumeric strings, punctuation perturbation, or natural (human) misspellings.

---

## Q2. What did BLT, Bolmo (plus the Oct 2026 Nature version), EvaByte, MambaByte, SpaceByte and H-Net report on robustness and character-level tasks?

### Takeaway
Every recent byte-level architecture paper that tested noise reports better relative robustness than a subword baseline: BLT, MambaByte, H-Net, and SpaceByte (via the H-Net table). But:
- Llama 3.1, trained on 16× more data, *ties* BLT on noised HellaSwag.
- At small scale, absolute noisy accuracies are near chance for every model.
- Bolmo (the newest and strongest byte model) and EvaByte report **no noise or robustness evaluation at all**, only CUTE/EXECUTE character-manipulation results.

### Cited Findings
**BLT (Meta, Dec 2024)**
- **Noised HellaSwag**, Llama 3 BPE 8B (1T tokens) / Llama 3.1 8B (16T tokens) / BLT 8B (1T):

  | | Llama 3 (1T) | Llama 3.1 (16T) | BLT (1T) |
  |---|---|---|---|
  | Clean | 79.1 | 80.7 | 80.6 |
  | **Noise avg** | **56.9** | **64.3** | **64.3** |
  | AntSpeak | 45.6 | 61.3 | 57.9 |
  | Drop | 53.8 | 57.3 | 58.2 |
  | RandomCase | 55.3 | 65.0 | 65.7 |
  | Repeat | 57.0 | 61.5 | 66.6 |
  | UpperCase | 72.9 | 76.5 | 77.3 |

  Llama 3.1 beats BLT on AntSpeak. — [BLT, Pagnoni et al.](https://arxiv.org/html/2412.09871)
- **CUTE overall:** Llama 3 27.5, Llama 3.1 20.0, BLT 54.1.
  - BLT dominates spelling (99.9 vs 1.1) and inverse spelling (99.9 vs 30.1).
  - BLT also leads substitute char (48.7 vs 0.4) and contains char (55.9 vs 0.0).
  - BPE does *better* on word deletion (75.5/84.5 vs 56.1) and word insertion (33.5/63.3 vs 31.2).
  - Swap char is low for all (BLT 11.5).

  — [BLT](https://arxiv.org/html/2412.09871)
- **Other BLT results.** Phonology G2P: Llama 3 11.8, Llama 3.1 18.9, BLT 13.0. FLORES-101: BLT +1.9 BLEU into English (14.0 vs 12.1) and +0.5 from English. — [BLT](https://arxiv.org/html/2412.09871)
- **BLT caveats.**
  - Efficiency is measured in FLOPs. The authors say wall-clock parity "may yet not be" achieved.
  - Evaluation used an entropy threshold of 0.1 instead of 0.6 at inference. This improves task performance "at the cost of more inference steps", so inference budget is a tunable knob.

  — [BLT](https://arxiv.org/html/2412.09871)

**Bolmo (Ai2, arXiv Dec 2025; v2 9 Feb 2026)**
- **Character results (preprint).** "Byteified" Olmo 3, i.e. the subword backbone was converted to bytes:

  | Model | Char aggregate | CUTE | EXECUTE |
  |---|---|---|---|
  | Bolmo 7B | 75.1 | 78.6 | 71.6 |
  | Olmo 3 7B | 56.0 | 56.9 | 55.1 |
  | BLT 7B | 49.3 | 52.3 | 46.3 |
  | TFree-Hat 7B | 47.9 | 54.2 | 41.6 |
  | EvaByte 6.5B | 47.3 | 50.8 | 43.8 |

  At 1B scale, CUTE is 60.0 for Bolmo 1B vs 27.5 for OLMo 2 1B, 37.6 for BLT 1B, and 17.4–24.2 for H-Net variants. — [Bolmo, Minixhofer et al.](https://arxiv.org/html/2512.15586)
- **Bolmo costs and trade-offs.**
  - It loses on Math (48.9 vs 55.3) and on 1B MMLU (−3.2).
  - Decoding is about 125 bytes/s vs about 150 for the subword model at equal compression.
  - Prefill of 72K bytes takes about 1.0 s vs 0.8 s.
  - FLOPs correlate imperfectly with measured speed (R² ≈ 0.63–0.66), and the authors recommend wall-clock measurement.

  — [Bolmo](https://arxiv.org/html/2512.15586)
- **No robustness evaluation.** The Bolmo preprint contains no noisy-input or robustness evaluation, and its tokenization-bias argument is not tested empirically. — [Bolmo](https://arxiv.org/html/2512.15586); a third-party summary also lists noisy/edge-Unicode robustness as an open question ([Emergent Mind](https://www.emergentmind.com/papers/2512.15586)).
- **Nature version (secondary report; not verified from the primary source).** The Nature article page redirected to a login, so these details come from news write-ups.
  - Reported as "Retrofitting language models to operate over bytes", *Nature*, 7 Oct 2026. It adds Bwen 8B (byteified Qwen3 8B) and Blama 8B (byteified Llama 3 8B).
  - CUTE: Blama 87.9, Bwen 87.2, Bolmo 80.9, an **Olmo 3 control trained on the same extra character data 74.6**, Qwen3 8B 66.9, Llama 3 8B 58.3, Olmo 3 54.7, BLT 7B 48.0.
  - So most of the CUTE gain (≈19.9 of ≈26.2 points) came from the added character-exercise data, and the byte architecture added ≈6.3.
  - Again, no noise, robustness or misspelling tests are reported.
  - Code: pass@1 is lower than the subword model (Bolmo 27.6 vs 31.1); pass@16 is higher (56.4 vs 49.7).

  — [Progressive Robot (secondary), 9 Oct 2026](https://www.progressiverobot.com/2026/10/09/byte-level-model-spelling-backward-ai-sees-every-letter/); [Nature URL as cited](https://www.nature.com/articles/s41586-026-11111-4). A second secondary source gives 49.1B extra training tokens, which conflicts with the preprint's 39.3B ([AI Weekly](https://aiweekly.co/alerts/bolmo-7b-retrofitting-subword-llms-to-operate-over-bytes)).

**MambaByte (Cornell, Jan 2024; v3 Aug 2024)**
- **Setup.** Subword Mamba-1.03B vs MambaByte-972M. Metric: word-level perplexity increase on PG19 (clean chunks measured after noised context chunks).
- **Perplexity increase (Mamba vs MambaByte):**

  | Noise | Mamba-1.03B | MambaByte-972M |
  |---|---|---|
  | Drop 0.05 | +16.9 | +8.5 |
  | Drop 0.3 | +213.2 | +31.7 |
  | Repeat 0.05 | +6.3 | +6.2 |
  | Repeat 0.3 | +28.4 | +26.6 |
  | Antspeak | +58,300 | +28.3 |
  | Uppercase 0.05 | +5.4 | +1.6 |
  | Uppercase 0.3 | +18.3 | +5.5 |
  | Random case | +20.8 | +7.7 |
  | Swap 0.05 | +29.0 | +9.3 |
  | Swap 0.3 | +630.6 | +28.7 |

- Repetition is the one noise type with essentially no advantage for bytes.

— [MambaByte, Wang et al.](https://arxiv.org/html/2401.13660)

**H-Net (Hwang, Wang, Gu; Jul 2025; ICLR 2026 poster)**
- **Setup.** Models are matched for data (100B FineWeb-Edu) and FLOPs against GPT-3 Large/XL references.
- **Perturbed HellaSwag, Large scale** (average accuracy over 5 perturbations / robustness score):

  | Model | Avg accuracy | Robustness score |
  |---|---|---|
  | BPE Transformer (GPT-2 tokenizer, 760M) | 30.9 | 20.2 |
  | LlamaByte | 30.7 | 36.9 |
  | MambaByte | 30.9 | 34.5 |
  | SpaceByte | 34.3 | 38.1 |
  | H-Net 1-stage | 36.4 | 37.2 |
  | H-Net 2-stage | 38.0 | 39.0 |

  At XL scale: Transformer 32.3 / 22.2 vs H-Net 2-stage 42.8 / 40.9. The authors state that all byte-level models are more robust than the tokenizer-based Transformer. — [H-Net](https://arxiv.org/html/2507.07955v1); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10008794)
- **Robustness score definition (snippet).** One follow-up defines it as 100 × (perturbed acc − 0.25) / (clean acc − 0.25), i.e. normalized against HellaSwag chance (25%). — [Distilling Token-Trained Models into Byte-Level Models](https://arxiv.org/pdf/2602.01007)

**EvaByte (Jan 2025) and SpaceByte (2024)**
- The EvaByte model card (6.5B, 1.5T bytes) stresses coding and decoding speed and reports nothing on noisy or code-mixed input. — [EvaByte model card](https://huggingface.co/evabyte/EvaByte-Phase1)
- EvaByte's CUTE (50.8) and EXECUTE (43.8) are reported in the Bolmo paper. — [Bolmo](https://arxiv.org/html/2512.15586)
- SpaceByte's only robustness numbers I found are in the H-Net table above.

**Other 2025–2026 byte or hierarchical models with robustness claims**
- Hierarchical Autoregressive Transformers (Aleph Alpha, Jan 2025; the TFree-HAT line). Perturbations: permuting, randomizing or deleting 10% of characters per word. The model is "significantly more robust to perturbations than the tokenizer-based model" (snippet). — [Neitemeier et al.](https://arxiv.org/pdf/2501.10322)
- Distilling Token-Trained Models into Byte-Level Models (Feb 2026; v2 5 Oct 2026). On perturbed HellaSwag, Qwen-3 4B scores 68.29 (baseline) vs 65.83 (Stage 1). Stage 2 robustness is *lower*, which the authors attribute to boundary fragility from fine-tuning (snippet). — [Bao et al.](https://arxiv.org/pdf/2602.01007)
- Adaptive Targeted Dynamic Chunking (May 2026). Under perturbation, Llama 3.2 averages ≈27.7% vs ≈31.6% for an H-Net 1.3B (snippet). — [arXiv 2605.30080](https://arxiv.org/pdf/2605.30080)
- Proxy Compression (Feb 2026, ICML 2026), on ReCode HumanEval code perturbations:
  - The byte-level 7B model has *lower* clean pass@1 but higher worst-case robust pass@1: 18.7 vs 14.9 for the tokenizer baseline.
  - **Format perturbations produced the largest gap** (snippet; the abstract only says the model retains "the inherent robustness of byte-level modeling").

  — [Zheng et al.](https://arxiv.org/pdf/2602.04289)
- Breaking the Token Ceiling (Meta/UW, 11 Sep 2026). Distilled byte models (End-Of-Token-1B) overtake distilled token models with more compute, matching them with about 1/6 the data. The abstract reports no robustness or character evaluation. — [Marathe et al.](https://arxiv.org/abs/2609.12303)
- Disentangling Language Modeling and Boundaries (4 Aug 2026). A position/proposal paper that cites robustness only as a motivation and reports no robustness results. — [Haltiuk](https://arxiv.org/abs/2608.03599)

### Inferences
- Across BLT, MambaByte and H-Net, byte models are most robust to case noise, spacing (Antspeak) and character swaps. Repetition shows small or no advantage in MambaByte. Llama 3.1 matches or beats BLT on AntSpeak, so the effect is noise-type specific.
- The headline CUTE gains of the strongest public byte model (Bolmo) appear to be mostly data-driven, per the Nature control as reported secondhand. That implies "byte models are better at characters" partly confounds architecture with character-focused training data.
- The newest byte LMs (Bolmo, Bwen, Blama, EvaByte, the distilled byte models) have **not** been evaluated on noisy or perturbed input. This is a clear, current gap.

### Gaps
- I could not access the Nature Bolmo article directly. All Nature numbers (control 74.6, Bwen/Blama scores) are from secondary reports and must be verified.
- I could not confirm the full Stage-2 robustness numbers in 2602.01007, or the ReCode per-perturbation breakdown in 2602.04289.
- I found no robustness evaluation in the SpaceByte or EvaByte primary papers. This is based on search, not a full read.

---

## Q3. What do 2023–2026 tokenization-robustness papers find, and were byte models included?

### Takeaway
A substantial literature (2024–2026) shows subword LLMs are brittle to typos, format variation and non-canonical tokenization. But most of it evaluates *only* subword models. TokSuite (Dec 2025; v2 Jul 2026) is the main controlled study that includes a byte-level tokenizer. It found byte-level robust on orthographic and multilingual noise but *not* the most robust overall: ByT5-tokenizer drop 0.22 vs TokenMonster 0.17.

### Cited Findings
- **TokSuite (Altıntaş, …, Raffel; Dec 2025, v2 Jul 2026). Setup.**
  - 14 ~1B Llama-3.2-style models that differ *only* in tokenizer (shared init, architecture, data).
  - Training: 100B tokens; 40B English plus 15B each of Chinese, Turkish, Italian and Farsi.
  - Robustness set of about 5,000 perturbed multiple-choice items.
- **TokSuite perturbation categories:**
  - romanization (Pinyin, Finglish)
  - script variants
  - code-switching
  - zero-width characters and homoglyphs
  - space deletion/permutation and OCR-style errors
  - punctuation errors
  - abbreviations and emoji
  - styled Unicode
  - LaTeX/STEM notation

  — [TokSuite](https://arxiv.org/html/2512.20757)
- **TokSuite results.**
  - Byte-level (ByT5 tokenizer) average relative drop is 0.22, tied with XGLM, BLOOM and Comma.
  - TokenMonster is best (0.17); Tekken is worst (0.27); the mean across models is 0.24.
  - The byte model's drop on orthographic errors is 0.04 (English) and 0.06 (non-English). On multilingual noise it averages 0.18, the best in that category.
  - Styled Unicode remains hard for everyone (byte drop 0.53).
  - The byte model handles romanized Pinyin well. No separate code-switching or mixed-script result was extracted.

  — [TokSuite](https://arxiv.org/html/2512.20757)
- **TokSuite caveat.** Models are matched on *token* budget, so the byte model sees about 100 GB of text vs 471 GB for Gemma-2's tokenizer. The authors say a text-matched ablation suggests this does not explain the robustness differences. — [TokSuite](https://arxiv.org/html/2512.20757)
- **Tokenization Falling Short (Chai et al., EMNLP Findings 2024).**
  - The "curse of tokenization": LLMs remain sensitive to typos and text-format variations, and are oblivious to the internal structure of tokens.
  - Scaling mitigates but does not remove this.
  - **BPE-dropout mitigates it.**
  - Subword-only study.

  — [Chai et al.](https://arxiv.org/abs/2406.11687)
- **CUTE and EXECUTE (Edman, Schmid, Fraser).**
  - EXECUTE (Findings ACL 2025) extends CUTE to many languages and scripts.
  - Difficulties are not always character-level as in English: "some languages show word-level processing issues, some show no issues at all."
  - CUTE is the de facto character benchmark used by BLT and Bolmo.

  — [EXECUTE](https://arxiv.org/abs/2505.17784); CUTE usage in [BLT](https://arxiv.org/html/2412.09871)
- **Adversarial Tokenization (Geh, Shao, Van den Broeck; ACL 2025).** Non-canonical tokenizations of the same string can bypass safety alignment, because alignment is done on canonical tokenizations. Subword-only. — [arXiv 2503.02174](https://arxiv.org/pdf/2503.02174)
- **Broken Tokens? (Zheng et al., NeurIPS 2025).** Instruction-tuned subword LLMs retain up to 93.4% of performance under random non-canonical tokenization, and 90.8% under character-level tokenization. Robustness falls as tokenization departs further from canonical. — [NeurIPS 2025](https://mlanthology.org/neurips/2025/zheng2025neurips-broken)
- **Stochasticity in Tokenisation Improves Robustness (Apr 2026).**
  - Evaluating a canonically trained Llama-1B on uniformly sampled non-canonical tokenizations cuts accuracy by 29.8%.
  - Training with stochastic tokenization (StochasTok-style) improves robustness to random and adversarial perturbations "without increasing inference cost".

  — [arXiv 2604.16037](https://arxiv.org/pdf/2604.16037)
- **Kronecker Embeddings (May 2026).** Uses 110 clean/typo prompt pairs (single-character substitution or transposition). A byte-structured embedding kept the original top prediction about 8 pp more often than a BPE baseline (snippet). Both arms used the GPT-2 tokenizer, so this is not a byte-LM comparison. — [arXiv 2605.29459](https://arxiv.org/pdf/2605.29459)
- **Exact copying (Jan 2026).** A verbatim-transcription stress test asks models to copy decimal values into Python. Accuracy collapses with list length: at 500 values, the best gpt-oss reaches about 54% (best run), about 36% on average. Subword models only. — [arXiv 2601.03640](https://arxiv.org/html/2601.03640v1)
- **Biomedical identifiers (bioRxiv, Feb 2026).** Gene names, chemical formulas and mixed alphanumeric identifiers are split inconsistently by tokenizers. Word-level alignment of LLM-extracted spans missed about half of targets, while subword alignment recovered over 97%. This concerns verifying extraction, not model robustness. — [Token Alignment for Verifying LLM-Extracted Text](https://www.biorxiv.org/content/10.64898/2026.02.06.704502v2.full)
- **MolLangBench (May 2025).** Attributes some enumeration errors to BPE merging adjacent atom indices into one token. This is a tokenization-induced copying failure for numeric identifiers. — [arXiv 2505.15054](https://arxiv.org/pdf/2505.15054)

### Inferences
- Byte models appear in only a handful of the tokenization-robustness studies: TokSuite (controlled 1B), BLT/H-Net/MambaByte (self-reported), and some distillation papers. None of the LLM "typo sensitivity" or "exact copy" studies (Chai et al.; 2601.03640; bioRxiv identifiers) include a byte-level model as a comparator.
- "Broken Tokens" and the stochastic-tokenization results suggest subword LLMs already have, or can cheaply acquire, much of the character-level robustness that byte models are credited with. Any byte-vs-subword claim should include a subword-regularized or stochastic-tokenization baseline, or at least discuss one.

### Gaps
- I did not verify "Tokenization Matters! Degrading LLMs through challenging their tokenization" (2024), "Spelling Bee", or "StringBench"-style string-manipulation benchmarks, and so have no numbers for them.
- I found no "token healing"-specific paper evaluating identifier copy failures.
- Two possibly useful leads were found by title only and not read:
  - "perturber: A Stateless Service for Semantics-Preserving Text Perturbations" (Oct 2026, [arXiv 2610.12667](https://arxiv.org/html/2610.12667)), possibly useful tooling.
  - "Continual Pre-training on Character-level Noisy Texts" (TACL, [MIT Press](https://direct.mit.edu/tacl/article-pdf/doi/10.1162/TACL.a.21/2540096/tacl.a.21.pdf)), a subword-side robustness intervention.

---

## Q4. Has anyone evaluated byte-level vs subword on (a) product identifiers/alphanumeric codes, (b) exact copying under whitespace/punctuation perturbation, (c) code-mixed/romanized text, (d) mixed-script text?

### Takeaway
I found no paper that compares byte-level and subword LMs on (a) product identifiers/SKUs or (b) exact-match extraction or copying under whitespace/punctuation perturbation. For (c) and (d), the closest work is:
- TokSuite's romanization, code-switching, script-variant and homoglyph categories: 1B controlled models; languages EN/ZH/FA/IT/TR; MCQ accuracy rather than exact-match generation. No Hindi or Hinglish.
- ByT5's Dakshina transliteration task: a transliteration task, not robustness of understanding.

No evaluation of BLT, Bolmo, EvaByte or H-Net on code-mixed, romanized or mixed-script input was found.

### Cited Findings
- **(a) Identifiers.** No byte-vs-subword study found. The nearest subword-only evidence:
  - Decimal-value verbatim copying collapses with length ([arXiv 2601.03640](https://arxiv.org/html/2601.03640v1)).
  - Alphanumeric biomedical identifiers are tokenized inconsistently ([bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.02.06.704502v2.full)).
  - BPE merges adjacent numeric indices ([MolLangBench](https://arxiv.org/pdf/2505.15054)).
- **(b) Whitespace/punctuation.**
  - TokSuite includes space deletion/permutation and punctuation errors, scored by relative MCQ accuracy drop. It gives a Turkish example ("gün sayısı" with a spacing error) that fragments into unfamiliar subwords for mBERT/Llama-3.2 but is handled more gracefully by the byte tokenizer. — [TokSuite](https://arxiv.org/html/2512.20757)
  - ByT5's Antspeak (spacing) noise was scored on classification and extractive QA. — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)
  - Proxy Compression reports that format perturbations on code (ReCode) give the largest byte-over-token robustness gap (snippet). — [arXiv 2602.04289](https://arxiv.org/pdf/2602.04289)
  - None of these measure exact-match copying of a perturbed span.
- **(c) Code-mixed and romanized.**
  - TokSuite covers romanization (Pinyin, Finglish) and code-switching. The byte tokenizer "handles romanized Pinyin well". — [TokSuite](https://arxiv.org/html/2512.20757)
  - ByT5 Dakshina transliteration (romanized ↔ native script for South Asian languages): CER 9.6–10.6 vs mT5's 16.6–20.7. — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)
  - A Hindi-English romanized code-mixed MT paper uses a SentencePiece baseline. It argues that lexical, phonetic and orthographic variation perturbs words only at character level, so subwords stay similar "to some extent". No byte comparison. — [arXiv 2403.16771](https://arxiv.org/pdf/2403.16771)
  - A WAT 2025 review of code-mixed Indo-Aryan MT and transliteration surveys datasets and metrics, but not byte LMs. — [WAT 2025](https://preview.aclanthology.org/setup/2025.wat-1.6)
- **(d) Mixed-script.** TokSuite has script variants (traditional vs simplified Chinese), homoglyphs and zero-width characters. The byte tokenizer slightly *improved* with zero-width characters in Turkish and Chinese (−0.11 drop). — [TokSuite](https://arxiv.org/html/2512.20757)
- **Unverified claim.** One aggregator page claims ByT5 is robust to "code-mixed script" but gives no experiment. — [Emergent Mind ByT5 topic](https://www.emergentmind.com/topics/byt5)

### Inferences
- The student's combination appears unoccupied as of 13 Oct 2026:
  - public, modern byte LMs (BLT/Bolmo/EvaByte/H-Net), each paired with its closest subword counterpart;
  - exact-match identifier copying and extraction under whitespace/punctuation/case perturbation;
  - Hinglish spelling variation and Devanagari–Latin mixed script;
  - latency and input-size accounting.
- TokSuite is the closest prior work and should be cited and positioned against. It uses controlled 1B models, MCQ accuracy and no Indic languages. The student would use deployed checkpoints, exact-match generation and Indic code-mixing.

### Gaps
- Search coverage of ACL Anthology for "byte-level" combined with "Hinglish/code-mixed" was limited. The Indic researcher should confirm there is no 2025–2026 ByT5 or Bolmo Hinglish study, e.g. in shared-task baselines.
- I did not find any e-commerce, product-search or entity-matching paper using byte-level models.

---

## Q5. What are the counter-findings: cases where byte models are not more robust, where gains vanish under matched compute/data, or where subword regularization closes the gap?

### Takeaway
There are six notable counter-findings:
1. Data scale closes the gap: Llama 3.1 at 16T tokens ties BLT on noised HellaSwag.
2. At small scale, absolute noisy accuracy for BPE and some byte models is identical. The "robustness score" advantage partly reflects byte models' lower clean accuracy.
3. Byte tokenization is not the most robust tokenizer in TokSuite.
4. Character-level MT showed no domain-robustness gain.
5. Bolmo's character gains are largely data-driven, per the secondhand Nature report.
6. Subword regularization (BPE-dropout, stochastic tokenization) gives cheap robustness without the inference cost.

### Cited Findings
- **Data scale substitutes for bytes.**
  - Llama 3.1 8B (16T tokens) noise average 64.3 = BLT 8B (1T) 64.3, and Llama 3.1 is better on AntSpeak (61.3 vs 57.9).
  - BLT's 8-point advantage holds only against the same-data Llama 3 (1T).

  — [BLT](https://arxiv.org/html/2412.09871)
- **Near-chance confound.** In H-Net's FLOP- and data-matched Large-scale table, the BPE Transformer's average perturbed accuracy (30.9) equals MambaByte's (30.9) and exceeds LlamaByte's (30.7). Yet the robustness scores are 20.2 vs 34.5/36.9, because the score is normalized by each model's clean accuracy above chance. — [H-Net](https://arxiv.org/html/2507.07955v1); score definition per [2602.01007](https://arxiv.org/pdf/2602.01007) (snippet)
- **Not the most robust tokenizer.** TokSuite: byte-level drop 0.22 vs TokenMonster 0.17 and a 0.24 mean, so it is mid-pack. — [TokSuite](https://arxiv.org/html/2512.20757)
- **Unseen spacing noise still hurts.** ByT5 loses 24.4 XNLI points on unseen Antspeak. MambaByte's repetition degradation is about equal to subword Mamba's (+26.6 vs +28.4 at 0.3). BLT loses to BPE on CUTE word insertion and deletion. — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626); [MambaByte](https://arxiv.org/html/2401.13660); [BLT](https://arxiv.org/html/2412.09871)
- **Character-level MT (Findings ACL 2022).**
  - Character-level systems show "neither better domain robustness, nor better morphological generalization". They do handle source-side noise somewhat better.
  - Earlier WNUT 2021 work found character-based MT fails catastrophically on unseen characters.

  — [Libovický, Schmid, Fraser](https://arxiv.org/abs/2110.08191); [Rosales Núñez et al. WNUT 2021](https://aclanthology.org/2021.wnut-1.23)
- **Synthetic vs natural noise.** Belinkov & Bisk found that NMT breaks on both synthetic and natural noise, and that training on synthetic noise does not fully transfer. — [Belinkov & Bisk](https://ar5iv.labs.arxiv.org/html/1711.02173)
- **Mixed evidence in MT.** A 2024 MT-robustness study describes the evidence that byte/char models are more robust as "mixed" and notes they are much slower. — [Did Translation Models Get More Robust…](https://arxiv.org/html/2403.03923v2)
- **Bolmo's character gains are mostly data (secondary, unverified).** An Olmo 3 control with the same character-exercise data reached CUTE 74.6 vs Bolmo 80.9 (base Olmo 3 54.7). — [Progressive Robot](https://www.progressiverobot.com/2026/10/09/byte-level-model-spelling-backward-ai-sees-every-letter/)
- **Subword regularization helps.**
  - BPE-dropout (ACL 2020) improves robustness to misspellings. — [Provilkov et al.](https://arxiv.org/pdf/1910.13267)
  - "Tokenization Falling Short" finds BPE-dropout mitigates typo sensitivity in LLMs. — [Chai et al.](https://arxiv.org/abs/2406.11687)
  - Stochastic tokenization improves robustness with no inference-cost increase. — [arXiv 2604.16037](https://arxiv.org/pdf/2604.16037)
  - A May 2026 low-resource study recommends BPE-dropout pretraining as low-overhead robustness. — [arXiv 2605.13436](https://arxiv.org/html/2605.13436v1)
- **But regularization did not fully close the gap in at least one comparison.** In MT, BPE-dropout gave improvements but did not match visual-text models' robustness to induced noise. — [Salesky et al. 2021](https://arxiv.org/pdf/2104.08211)
- **Fine-tuning can erode byte robustness.** The distilled byte model's Stage-2 (byte SFT) robustness was lower than Stage 1 (snippet). — [Bao et al. 2026](https://arxiv.org/pdf/2602.01007)
- **Lower clean accuracy.** Proxy-compressed byte models have lower clean pass@1 than tokenizer baselines while being more robust in the worst case (snippet). Bolmo trails Olmo 3 on math and pass@1 code. — [arXiv 2602.04289](https://arxiv.org/pdf/2602.04289); [Bolmo](https://arxiv.org/html/2512.15586)

### Inferences
- A defensible study must report absolute perturbed accuracy *and* degradation, not only normalized robustness scores. It should include at least one strong, heavily trained subword model (e.g. a Llama 3.1/Qwen3-class model) besides the "same-data" counterpart. Otherwise a positive result may reflect undertrained baselines.
- The student's hypothesis ("advantage depends on task and inference budget") is well supported as a *framing* by these counter-findings.

### Gaps
- I found no compute-matched study showing BPE-dropout *fully* closes the byte gap. Equally, no study shows it cannot at LLM scale.
- One Aug 2026 preprint ("Nested Byte-Level Vocabularies…: A Pre-Registered Negative Result", [arXiv 2608.28151](https://arxiv.org/pdf/2608.28151)) appeared with BPE-dropout comparison numbers. I could not verify its claims, and the search tool flagged it as unusual, so I excluded it.

---

## Q6. What methodological criticisms exist about comparing byte vs subword models?

### Takeaway
The main pitfalls are:
- matching on parameters or tokens instead of FLOPs, bytes of text, or wall-clock time;
- FLOPs being a poor proxy for real latency;
- training-data and data-scale confounds;
- normalized robustness scores near chance level;
- synthetic noise that may not reflect natural variation;
- the patching/entropy threshold acting as a hidden inference-budget knob.

### Cited Findings
- **Parameter-matched is not compute-matched.** ByT5 matched parameters but used about 1.2× the FLOPs, a heavier encoder, and about 4× less raw text. The authors credit part of the gains to these differences. — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626)
- **Token-budget matching under-feeds byte models on text.** TokSuite's byte model saw about 100 GB of text vs 471 GB for Gemma-2's tokenizer at the same 100B-token budget. The authors report a text-matched ablation showing this does not drive the robustness differences. — [TokSuite](https://arxiv.org/html/2512.20757)
- **Unmatched baselines.** BLT's strongest subword comparator (Llama 3.1) is trained on 16× more data and is not FLOP-matched. BLT's same-data comparator (Llama 3 1T) is a weaker model. — [BLT](https://arxiv.org/html/2412.09871)
- **FLOPs vs wall-clock.** BLT reports FLOP efficiency and concedes no wall-clock parity. Bolmo finds FLOPs predict measured speed only moderately (R² ≈ 0.63–0.66) and recommends wall-clock measurement. — [BLT](https://arxiv.org/html/2412.09871); [Bolmo](https://arxiv.org/html/2512.15586)
- **Inference-time knobs change accuracy and cost.** BLT changes the entropy threshold at inference (0.6 → 0.1) to trade more steps for accuracy. Bolmo only beats subword inference speed at about 6.6 bytes per patch or more. — [BLT](https://arxiv.org/html/2412.09871); [Bolmo](https://arxiv.org/html/2512.15586)
- **Metric comparability.** MambaByte reports *word-level* perplexity to compare byte and subword models. H-Net reports bits-per-byte (BPB) for Chinese and code. Both are tokenizer-independent normalizations, which is the standard remedy for comparing perplexities across tokenizers. — [MambaByte](https://arxiv.org/html/2401.13660); [H-Net](https://arxiv.org/html/2507.07955v1)
- **Robustness-score normalization.** Robustness scores of the form (perturbed − chance)/(clean − chance) can rank models differently from absolute perturbed accuracy (H-Net Large-scale table; see Q5). — [H-Net](https://arxiv.org/html/2507.07955v1)
- **Data confound in character skills.** CUTE-like training data explains most of Bolmo's CUTE gain (secondary). Bolmo's own preprint attributes character gains partly to CUTE-style synthetic data. — [Bolmo](https://arxiv.org/html/2512.15586); [Progressive Robot](https://www.progressiverobot.com/2026/10/09/byte-level-model-spelling-backward-ai-sees-every-letter/)
- **Synthetic noise generalization.** Belinkov & Bisk: synthetic-noise robustness does not guarantee natural-noise robustness. — [Belinkov & Bisk](https://ar5iv.labs.arxiv.org/html/1711.02173)
- **Fine-tuning confound.** Byte models need more fine-tuning steps on long-output tasks (4.5× on XSum for ByT5). Byte-level SFT can reduce robustness (Bolmo-style distillation, 2602.01007, snippet). So "base vs base" and "instruct vs instruct" comparisons can disagree. — [ByT5](https://ar5iv.labs.arxiv.org/html/2105.13626); [Bao et al.](https://arxiv.org/pdf/2602.01007)

### Inferences
- For a small evaluation study, the cleanest design is:
  - **Pairs that share a backbone and data**, so the main difference is the tokenizer/byteification: Bolmo vs Olmo 3, Bwen vs Qwen3, Blama vs Llama 3 (if released), BLT 7B vs a Llama 3 1T-data baseline (if available), and H-Net vs a matched BPE baseline. The checkpoint researcher should confirm availability.
  - **Matched clean accuracy**, or reporting both absolute and relative drops.
  - **Wall-clock latency and bytes or tokens processed**, measured on the same hardware.
  - **A patch-size or entropy-threshold sweep** for byte models.

### Gaps
- I found no paper explicitly titled as a critique of byte-vs-subword evaluation methodology. The points above are drawn from caveats inside the primary papers.

---

## Q7. What gaps remain that a small evaluation study could fill and plausibly publish?

### Takeaway
As of 13 Oct 2026, no published work evaluates modern byte LMs on exact-match identifier copying or extraction under realistic formatting perturbations, or on Hinglish/romanized spelling variation and Devanagari–Latin mixed script. Modern byte LMs here means Bolmo/Bwen/Blama, BLT, EvaByte and H-Net. Nor does any work tie robustness to an inference-budget knob such as patch size or entropy threshold, measured in wall-clock time. Each is a concrete, publishable gap (workshop or Findings scale).

### Cited Findings
- Bolmo (Dec 2025 preprint, and the Oct 2026 Nature version as secondhand reported) reports **no robustness or noise evaluation**. Its claimed tokenization-bias benefits are untested. — [Bolmo](https://arxiv.org/html/2512.15586); [Emergent Mind summary](https://www.emergentmind.com/papers/2512.15586); [Progressive Robot](https://www.progressiverobot.com/2026/10/09/byte-level-model-spelling-backward-ai-sees-every-letter/)
- The Nature version reportedly lists "character training exercises were English only" as a limitation (secondary). — [Progressive Robot](https://www.progressiverobot.com/2026/10/09/byte-level-model-spelling-backward-ai-sees-every-letter/)
- The BLT, H-Net and MambaByte robustness evaluations use only the five ByT5-derived synthetic noise types (plus swap), on HellaSwag or PG19. None covers identifiers, exact copying or code-mixing. — [BLT](https://arxiv.org/html/2412.09871); [H-Net](https://arxiv.org/html/2507.07955v1); [MambaByte](https://arxiv.org/html/2401.13660)
- TokSuite covers romanization, code-switching and whitespace, but with 1B controlled models in five non-Indic languages and MCQ scoring. — [TokSuite](https://arxiv.org/html/2512.20757)
- The exact-copy literature (decimals, biomedical IDs) is subword-only. — [arXiv 2601.03640](https://arxiv.org/html/2601.03640v1); [bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.02.06.704502v2.full)
- BLT's inference-time entropy threshold and Bolmo's bytes-per-patch break-even (about 6.6) show that byte-model accuracy and cost are tunable at inference. No paper sweeps this knob against robustness. — [BLT](https://arxiv.org/html/2412.09871); [Bolmo](https://arxiv.org/html/2512.15586)
- I found no BLT or EvaByte evaluation on code-mixed, romanized or transliterated text. — search summary, cf. [EvaByte model card](https://huggingface.co/evabyte/EvaByte-Phase1)

### Inferences
Candidate novel contributions, ranked by novelty and feasibility:
1. **Identifier fidelity benchmark** (SKUs, model numbers such as "WH-1000XM5", part numbers, IFSC/PNR-style codes).
   - Perturbations: whitespace insertion/removal, hyphen and punctuation changes, case changes, look-alike characters (0/O, 1/l), full-width or zero-width Unicode.
   - Metrics: exact-match copy and extraction accuracy, character error rate, latency, and input length in tokens vs bytes.
   - Models: byte LMs vs their paired subword parents.
   - No prior byte-vs-subword study found.
2. **Hinglish spelling-variation and mixed-script robustness of modern byte LMs.** Examples: "kya"/"kyaa"/"kia"; Devanagari–Latin switching. TokSuite and Dakshina are the closest prior work. Neither covers deployed byte LLMs or Hindi code-mixing.
3. **Inference-budget sweep.** Robustness gain vs wall-clock latency as the BLT entropy threshold or Bolmo patch size varies. This tests the student's "depends on inference budget" hypothesis directly. It is unexplored, and it answers the FLOPs-vs-wall-clock criticism.
4. **Data vs architecture disentanglement on noise.** If the Nature paper's Olmo 3 + character-data control checkpoint is released, compare Bolmo, the control and Olmo 3 on the same perturbations. This separates byte-architecture effects from character-data effects on robustness, extending the CUTE-only analysis.
5. **Strong-baseline check.** Include a heavily trained subword model (Qwen3/Llama 3.1 class) and, if feasible, a subword model probed with character-level or non-canonical tokenization (per "Broken Tokens"). Robustness claims would then survive the BLT-vs-Llama 3.1 and BPE-dropout counter-findings.
6. **Reporting standard.** Report absolute and relative drops, chance-adjusted scores, wall-clock latency on fixed hardware, and bytes/tokens per input. These address the methodological criticisms catalogued in Q6.

### Gaps
- I could not verify whether Bwen, Blama or the Nature control checkpoints are publicly downloadable. That is deferred to the checkpoint researcher.
- I could not rule out a very recent (Aug–Oct 2026) workshop paper on byte LMs for e-commerce or Indic code-mixing that is not indexed in web search. A final arXiv listing search (cs.CL, "byte-level" + "code-mixed"/"Hinglish"/"identifier") right before submission is advisable.

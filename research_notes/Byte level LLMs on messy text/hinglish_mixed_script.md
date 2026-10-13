# Hinglish and Hindi–English Mixed-Script Text: Tokenization, Byte-Level Modeling, and Evaluation Resources

*Research notes compiled 13 Oct 2026. Every item is dated where the date matters. Items marked "(snippet)" come from search-result summaries and not from a full-text read, so verify them before quoting.*

---

## 1. Tokenization cost for Hindi: the byte premium versus subword fertility

### Takeaway
Measured on parallel text (NLLB), Hindi in UTF-8 has a **byte premium of about 2.37x relative to English**. Every Devanagari code point takes 3 bytes, while Hindi still uses 1-byte ASCII spaces and punctuation. Subword fertility for Hindi now depends heavily on the tokenizer. Gemma-3 and Sarvam reach about 1.4 tokens per word, close to English. Llama-3.1 is at about 2.7, Qwen3 at about 4.75, and Llama 2 at about 7.4. Much of the remaining gap comes from how the pre-tokenizer regex treats Devanagari vowel signs, not from vocabulary size.

### Cited Findings
**Bytes and the byte premium**
- UTF-8 encodes code points U+0800–U+FFFF as 3 bytes ([RFC 3629](https://www.rfc-editor.org/rfc/rfc3629)). The Devanagari block is U+0900–U+097F ([Unicode chart](https://www.unicode.org/charts/PDF/U0900.pdf)), so every Devanagari consonant, matra, virama and nukta takes 3 bytes. Romanized Hindi is ASCII and takes 1 byte per character.
- Arnett, Chang & Bergen (SIGUL 2024), "A Bit of a Problem: Measurement Disparities in Dataset Sizes across Languages", define the **byte premium** as the ratio of bytes needed to encode content-matched text. They compute it for 1,155 languages and release a tool at github.com/catherinearnett/byte-premium-tool ([ACL Anthology](https://aclanthology.org/2024.sigul-1.1); [arXiv 2403.00686](https://arxiv.org/html/2403.00686v1)).
- Byte premiums relative to English (Table A.1, NLLB parallel data, mean over the first 100K segments): **Hindi (hin_Deva) 2.37**, Marathi 2.48, Bengali 2.43, Telugu 2.62, Tamil 2.73, Urdu (Arabic script) 1.71 ([arXiv 2403.00686](https://arxiv.org/html/2403.00686v1)).
- Arnett & Bergen's later preprint (arXiv 2511.01380) reports that the apparent effect of morphological typology on LM performance disappears once byte premiums are accounted for. In other words, the comparisons were confounded by how dataset size was measured (snippet) ([arXiv 2511.01380](https://arxiv.org/pdf/2511.01380)).
- Petrov et al. (NeurIPS 2023), "Language Model Tokenizers Introduce Unfairness Between Languages", find token counts for the same text varying up to **15x** across languages. They also find that **byte-level models show more than a 4x gap** for some language pairs ([arXiv 2305.15425](https://arxiv.org/abs/2305.15425v1)). For ByT5 (UTF-8 bytes) the premium relative to English ranges from 0.87 (Yue Chinese) to 3.94 (Shan). MuRIL's premium for Hindi is 1.16, and Odia costs 13.38x on GPT-2 ([paper text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/NeurIPS/2023/language_model_tokenizers_introduce_unfairness_between_languages__40c63e9e.txt); [repo with per-language data](https://github.com/AleksandarPetrov/tokenization-fairness)).

**Subword fertility for Hindi in specific LLM tokenizers (tokens per word, lower is better)**
- BrahmicTokenizer-131K (Shravan, arXiv 2605.29379, May 2026), Table 4, on FLORES-200 dev+devtest (2,009 sentences). Values are Hindi / English:

  | Tokenizer | Hindi | English |
  |---|---|---|
  | Sarvam-30B | 1.39 | 1.24 |
  | Gemma-3-1B | 1.39 | 1.24 |
  | Sarvam-1 | 1.40 | 1.43 |
  | IndicBERTv2 | 1.25 | 1.35 |
  | GPT-OSS-120B (o200k_harmony) | 1.64 | 1.22 |
  | Tekken/Sarvam-m | 1.94 | 1.27 |
  | **Llama-3.1-8B** | **2.67** | 1.24 |
  | DeepSeek-R1 | 2.95 | 1.23 |
  | Krutrim-1 | 3.30 | 1.33 |
  | **Qwen3-8B** | **4.75** | 1.26 |

  o200k_base itself was left out of the ranked fertility table ([arXiv 2605.29379](https://arxiv.org/html/2605.29379)).
- MUTANT (Krutrim AI, arXiv 2511.03237; v2 dated 22 Mar 2026; v1 was listed as "IndicSuperTokenizer") reports a different corpus. Hindi / English: Gemma-3 1.47/1.39, GPT-OSS 1.72/1.33, LLaMA-4 1.83/1.34, Sarvam 1.53/1.66, Sutra 1.62/1.17, MUTANT-Indic 1.23/1.12. Its Stage-1 pre-tokenization comparison gives Hindi **2.47 with GPT-2 regex rules versus 1.36 with the LLaMA-4 regex** ([arXiv 2511.03237](https://arxiv.org/html/2511.03237); [v1 listing](https://papers.cool/arxiv/2511.03237)).
- RomanSetu (AI4Bharat, ACL 2024) measures the **Llama 2** tokenizer on FLORES-200. Native Hindi fertility is **7.36**. IndicXlit-romanized Hindi is **2.98**, and ITRANS-romanized Hindi is 3.91 ([arXiv 2401.14280](https://arxiv.org/html/2401.14280v1); [ACL 2024](https://preview.aclanthology.org/add_acl24_videos/2024.acl-long.833)).
- Tamang & Bora (arXiv 2411.12240, Nov 2024) report normalized sequence length (NSL) for Hindi on 12 tokenizers. Examples: GPT-4o 0.41, Llama-3.1 0.59, GPT-4 1.0, Aya-23 1.05, Project Indus 0.32. SUTRA was best in 14 of 22 Indian languages ([arXiv 2411.12240](https://arxiv.org/html/2411.12240v1)).
- Sarvam's own claim (Oct 2024) is fertility of **1.4–2.1** across 10 Indic languages, against **4–8** for existing multilingual models. This is a vendor claim, but the independent BrahmicTokenizer table (Sarvam-1 Hindi = 1.40) is consistent with it ([Sarvam blog](https://sarvam.ai/blogs/sarvam-1)).

**Why fertility is high: pre-tokenizer regex versus matras**
- "Vowel Signs Are Not Letters" (Regmi et al., arXiv 2608.26449, 26 Aug 2026) explains the mechanism. The HuggingFace ByteLevel pre-tokenizer inherits GPT-2's `\p{L}+` word class. Abugida vowel signs are combining marks (`\p{M}`), not letters, so the regex **splits each word at every vowel sign**. BPE never merges across pre-tokens, so this sets a fertility floor that no vocabulary size or data mix can remove.
- The same paper finds all 17 abugidas tested affected (1.47x to 9.02x inflation), with Latin, Cyrillic, Hangul and Han at exactly 1.00x. Its evidence is Nepali, which is also written in Devanagari. It found the letters-only word class in **63.3% of the most-downloaded text-generation models on HuggingFace (72.5% of downloads)**, and notes that **GPT-4o's o200k regex is already mark-aware** ([arXiv 2608.26449](https://arxiv.org/abs/2608.26449)).

### Inferences
- Comparing ratios across these sources, a pure byte model's Hindi/English length ratio (~2.37x by byte premium) is **worse than modern Indic-aware subword tokenizers** (Gemma-3: 1.39/1.24 ≈ 1.1x) and **roughly on par with Llama-3.1** (2.67/1.24 ≈ 2.15x). It is **better than Qwen3** (4.75/1.26 ≈ 3.8x) and far better than Llama 2. Fertility per word and byte premium per parallel segment are not strictly the same metric, so treat these as orders of magnitude.
- Romanized Hindi removes the 3-byte penalty because it is ASCII. For a byte model, a Devanagari↔Roman script switch changes input length by about 2–3x for the same content. For a subword model it changes which vocabulary pieces are used. These are different failure surfaces, which is useful for the study design.
- Tokenizers built on the GPT-2 or Llama-style `\p{L}+` regex fragment Devanagari at every matra, so their tokenization of the same word can change sharply under small Unicode perturbations around matras. This is an inference from the "Vowel Signs" mechanism and is not directly tested for Hindi.

### Gaps
- I found no single 2025–2026 source with Hindi fertility for **mT5, OLMo 2/Olmo 3 (the dolma2 tokenizer), Qwen2.5, or o200k_base** under one protocol. The student can compute these directly in a few lines; that is not done here.
- I could not read the Hindi row of Petrov et al.'s cl100k appendix table because the extracted text was garbled.
- I did not verify whether the Llama 3 or Qwen pre-tokenizer regexes use the letters-only class. The "Vowel Signs" paper names o200k as mark-aware but did not, in the parts read, list the others.

---

## 2. Are byte-level models fairer or better for Indic? ByT5 vs mT5, BLT, Bolmo, and any Hinglish evaluation

### Takeaway
There is strong but old evidence that byte models excel at **Indic transliteration**: ByT5 roughly halves mT5's character error rate on Dakshina. BLT matches Llama 3 on Hindi translation and wins big on lower-resource Indic scripts such as Bengali. Bolmo was **not evaluated on any multilingual or Indic data**. I found **no published evaluation of any modern byte-level LLM (ByT5, BLT, Bolmo, EvaByte, MyT5) on Hinglish or Hindi–English mixed-script text**.

### Cited Findings
- **ByT5 vs mT5 on Dakshina transliteration** (Xue et al., TACL 2022). ByT5 has lower character error rate at every size: mT5 goes from 20.7 CER (Small) to 16.6 (XXL), while ByT5 goes from 9.8 (Small) to 9.6 (XXL), computed on the Dakshina dev set ([arXiv 2105.13626](https://arxiv.org/pdf/2105.13626); search-summary figures (snippet)).
- **BLT vs Llama 3 on FLORES-101** (Meta, arXiv 2412.09871, Dec 2024). Both models are 8B and trained on 1T tokens; the metric is SentencePiece BLEU, 4-shot.
  - Hindi→English: Llama 3 20.7 vs BLT 20.9. English→Hindi: 7.8 vs 7.2.
  - Bengali→English: 4.7 vs **12.7**. Georgian→English: 1.7 vs 7.4.
  - Averages: into English 12.1 vs 14.0; out of English 5.9 vs 6.4.
  - The evaluated languages include Hindi, Bengali, Gujarati, Kannada, Malayalam, Odia, Assamese and Urdu ([arXiv 2412.09871](https://arxiv.org/html/2412.09871)).
- **BLT robustness evaluations are English-only.** Noised HellaSwag (AntSpeak, Drop, RandomCase, Repeat, UpperCase) averages 56.9 for Llama 3 and 64.3 for BLT. CUTE averages 27.5 vs 54.1. Both are English-based ([arXiv 2412.09871](https://arxiv.org/html/2412.09871)).
- **Bolmo** (Ai2, arXiv 2512.15586, Dec 2025) byteifies Olmo 3 7B and OLMo 2 1B. Results reported:
  - CUTE: 78.6 vs 56.9 at 7B; 60.0 vs 27.5 at 1B.
  - **EXECUTE** (character understanding "in English and across other languages"): Bolmo 7B 71.6 vs Olmo 3 7B 55.1.
  - **No multilingual benchmark results** are reported.
  - The paper states that because UTF-8 "is designed primarily for the Latin script", inefficiency in other languages "might persist".
  - The pretraining mix is about 172B tokens from Dolma 3, which is mostly English ([arXiv 2512.15586](https://arxiv.org/html/2512.15586); [Ai2 blog](https://allenai.org/blog/bolmo)).
- **MYTE / MyT5** (Limisiewicz et al., ACL 2024) replaces UTF-8 bytes with morpheme-based byte codes. It reports shorter encodings for all 99 languages analyzed, with the largest gains for non-European and non-Latin-script languages, and a smaller perplexity gap. MyT5 small, base and large are released under MIT ([ACL Anthology](https://aclanthology.org/2024.acl-long.804); [arXiv 2403.10691](https://arxiv.org/abs/2403.10691)).
- **MAGNET** (Ahia et al., NeurIPS 2024) identifies over-segmentation of non-Latin scripts as the main bias in byte-level models with learned boundaries. It routes bytes through script-specific boundary predictors to equalize segmentation, at some downstream trade-off ([arXiv 2407.08818](https://arxiv.org/pdf/2407.08818); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5572bc595de865c1450868fd5391e9c5-Abstract.html)).
- **Other Indic byte-level precedents**
  - ByT5-Sanskrit (EMNLP Findings 2024) is state of the art on Sanskrit word segmentation, Vedic dependency parsing and OCR post-correction ([arXiv 2409.13920](https://arxiv.org/pdf/2409.13920)).
  - BanglaByT5 (2025) beats IndicBART and BanglaT5 at similar size (snippet) ([arXiv 2505.17102](https://www.arxiv.org/pdf/2505.17102)).
- **Closest work to "byte-level on informal or romanized Hindi"**: Ravikiran et al., "Do Tokenizers Fail on Informal Hindi Expressions?" (LoResLM 2026, March 2026).
  - It evaluates multilingual (mBERT, XLM-R), Indic (MuRIL, IndicBERT) and **byte-level tokenizers**.
  - Its robustness section covers orthographic variation, romanization and noisy spelling.
  - It finds **all tokenizers degrade severely under romanization, with phrase-integrity rates approaching zero**.
  - The abstract does not name the byte-level model, and I could not extract the PDF text ([ACL Anthology](https://aclanthology.org/2026.loreslm-1.2/)).
- Hinglish modeling work still relies on subword encoders and LLMs. Examples: HingBERT/HingRoBERTa for NER, where they beat zero-shot Gemini ([arXiv 2509.02514](https://arxiv.org/html/2509.02514v1)), and mT5 for English→Hinglish MT at 12.67 BLEU (snippet) ([paper](https://cs.paperswithcode.com/paper/exploring-text-to-text-transformers-for)).

### Inferences
- Taken together, these results suggest byte models help most where subword vocabularies are weakest: transliteration, low-resource scripts and character-level tasks. For high-resource Hindi in Devanagari, BLT is merely at parity. A Hinglish/mixed-script exact-match study would therefore test the regime the byte-level thesis predicts should favor bytes (spelling noise in Latin-script Hindi), against a regime where bytes pay a 3x length tax (Devanagari).
- Both BLT's entropy patcher and Bolmo's boundary predictor were trained on predominantly English data. How they segment romanized Hindi, and especially Devanagari bytes, is an open empirical question. MAGNET's finding about over-segmentation of non-Latin scripts suggests Devanagari spans may get many small patches.

### Gaps
- I found **no paper** evaluating ByT5, BLT, Bolmo, EvaByte or MyT5 on Hinglish (romanized) QA, intent or slot tasks, or on Devanagari+Latin mixed-script input. The LoResLM 2026 paper is the nearest, and it is tokenizer- and encoder-level.
- I did not verify BLT's per-language results beyond the six rows shown, or whether the released BLT checkpoints match the paper's 1T-token models.
- I did not find whether Bolmo's EXECUTE results include Hindi.

---

## 3. Devanagari Unicode issues as natural perturbations

### Takeaway
Devanagari has many **visually identical but byte-different** encodings:
- precomposed vs decomposed nukta letters;
- atomic independent vowels vs vowel + matra sequences;
- invisible ZWJ/ZWNJ that change only the rendering of conjuncts;
- variable matra and virama ordering.

NFC unifies only some of these. These are cheap, realistic perturbations for an exact-match robustness study. **No study was found that measures LLM or byte-model robustness to them in Hindi.**

### Cited Findings
- **Nukta letters**
  - क़ can be encoded as U+0958 or as KA + NUKTA (U+0915 U+093C).
  - NFC does **not** recompose the pair, because U+0958–U+095F are on the composition-exclusion list. NFC output is therefore the decomposed form.
  - A Unicode-list reply suggests the reason is a historical preference for decomposed forms, partly because ISCII used a combining nukta ([Unicode mailing list, Apr–May 2025](https://corp.unicode.org/pipermail/unicode/2025-April/011441.html); [reply](https://corp.unicode.org/pipermail/unicode/2025-May/011442.html)).
- **ZWJ/ZWNJ**
  - ZWNJ after a dead consonant blocks conjunct formation, leaving a visible virama.
  - ZWJ after a dead consonant requests a half-form.
  - RA + virama + ZWJ yields the "eyelash RA".
  - If a font lacks the glyph, the text falls back to half-forms or a visible virama ([Unicode Standard 16.0, Ch. 12](https://www.unicode.org/versions/Unicode16.0.0/core-spec/chapter-12/)).
- **"Do not use" sequences**: the Unicode Standard says that, for example, आ should be U+0906 and not <U+0905, U+093E>, and ऐ should be U+0910 and not <U+090F, U+0947>. It also says a dead consonant should not be followed by an independent vowel or vowel sign ([Unicode Ch. 12](https://www.unicode.org/versions/Unicode16.0.0/core-spec/chapter-12/)).
- **Observed model behavior**: a Devanagari post-OCR correction study (arXiv 2609.21595, Sept 2026) applies NFC to model outputs before scoring. It also strips ZWJ (U+200D) and ZWNJ (U+200C), because **some models insert them between akshara components** (snippet) ([arXiv 2609.21595](https://arxiv.org/pdf/2609.21595)).
- **Developer guidance**: precomposed and decomposed Devanagari compare unequal until both are normalized, and a single visible akshara can span several code points ([unicodefyi guide](https://unicodefyi.com/guide/devanagari-script-guide)).
- **TokSuite** (arXiv 2512.20757, Dec 2025) trains 14 otherwise identical models that differ only in tokenizer and tests them on a real-world perturbation benchmark. It covers **English, Chinese, Farsi, Italian and Turkish, not Hindi** ([arXiv 2512.20757](https://arxiv.org/abs/2512.20757)). It notes that a vocabulary without normalization can hold several visually identical tokens with different bytes (snippet) ([arXiv PDF](https://arxiv.org/pdf/2512.20757)).
- **Pre-tokenizer splitting at matras** (Section 1) means these perturbations, which sit next to combining marks, change subword segmentation ([arXiv 2608.26449](https://arxiv.org/abs/2608.26449)).

### Inferences
Three perturbation classes follow from this, plus one scoring rule:
- **(a) Canonical-equivalent swaps** (NFC ↔ NFD, precomposed ↔ decomposed nukta). A model can only "see" these differently if no normalizer is applied. Check each tokenizer's normalizer. SentencePiece-based mT5 and ByT5 pipelines may differ from tiktoken-style tokenizers that skip normalization.
- **(b) Non-equivalent lookalikes** (आ vs अ+ा). These survive NFC, so they test genuine robustness.
- **(c) Invisible characters** (ZWJ/ZWNJ/ZWSP inserted). Byte models see +3 bytes per insertion. Subword models may produce rare tokens.
- **Scoring**: exact-match must NFC-normalize and strip ZWJ/ZWNJ on both gold and prediction, otherwise invisible differences are counted as errors.
- A related general-domain attack literature exists (imperceptible homoglyph and invisible-character attacks). It is not Indic-specific and other researchers cover it.

### Gaps
- I found **no empirical study** of how LLMs or byte models handle Devanagari NFC/NFD, nukta or ZWJ/ZWNJ variants in Hindi. This is a clear novelty opportunity.
- I did not verify which major tokenizers (Llama 3, Qwen, Gemma, OLMo) apply NFC or NFKC normalization, or how ByT5 and BLT preprocess raw text.

---

## 4. Spelling variation in romanized Hindi: quantification and variant datasets

### Takeaway
Romanized Hindi has **no standard orthography**. Dakshina's attested romanizations (multiple annotators per word, with counts) and Aksharantar's 26M pairs are the best sources of *natural* variant spellings. HingCorpus (52.9M tweets) and hinglishNorm (13.5K normalized segments) provide in-the-wild variation. I found no recent paper giving a clean "average variants per word" statistic for Hindi.

### Cited Findings
- **Dakshina** (Google, LREC 2020; v1.0 released 27 May 2020; **CC BY-SA 4.0**) covers 12 South Asian languages.
  - Its romanization lexicon pairs native-script words with **attested romanizations, each with an attestation count**. Training has 25,000 word types, and dev and test 2,500 each.
  - Most words got romanizations from more than one annotator.
  - It also has about 10,000 manually romanized Wikipedia sentences per language (dev/test) and native-script Wikipedia text.
  - Download: storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar ([GitHub](https://github.com/google-research-datasets/dakshina); [arXiv 2007.01176](https://arxiv.org/pdf/2007.01176)).
- **Aksharantar** (AI4Bharat) has 26M Indic↔English transliteration pairs across 20–21 languages.
  - Hindi: 1.299M train / 6K valid / 5,693 test.
  - Sources: Dakshina, IndicCorp, Samanantar, Wikidata, plus manually collected named-entity, uniform and frequent-word sets.
  - License: **CC-BY for manually collected data, CC0 for mined data**.
  - The viewer shows the same native word with different romanizations ([HF card](https://huggingface.co/datasets/ai4bharat/Aksharantar)).
- **hinglishNorm** (Makhija, Kumar & Gupta, COLING 2020 Industry) has **13,494** Hinglish segments with human-normalized forms. Baselines: WER 15.55, BLEU 71.2. The license was not found ([ACL Anthology](https://preview.aclanthology.org/setup/2020.coling-industry.13)).
- **COMI-LINGUA** (EMNLP Findings 2025) includes a **Text Normalization (TN)** subset of about 29.5K rows on HF. Its data covers both Roman and Devanagari script, under CC-BY-4.0 ([HF](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA); [ACL](https://aclanthology.org/2025.findings-emnlp.422/)).
- **L3Cube-HingCorpus** (WILDRE 2022) has **52.93M** Roman-script Hinglish tweets (1.04B tokens). **L3Cube-HingLID** has 31,756/6,420/6,279 train/test/val samples. Both are **CC BY-NC-SA 4.0**. The HingBERT, HingRoBERTa, HingMBERT and HingGPT models are on HF ([GitHub](https://github.com/l3cube-pune/code-mixed-nlp); [arXiv 2204.08398](https://arxiv.org/pdf/2204.08398)).
- **Variation in benchmark data**: Hinglish-TOP's own examples show "Muje"/"Mujhe" and "bajhe"/"baje" for the same words ([CST5 paper](https://ar5iv.labs.arxiv.org/html/2211.07514)).
- **Illustrative variant cluster** (from a tool, not peer reviewed): the `dhvani` package lists बहुत ("very") typed online as *bahut, bohot, boht, bhot, bahot, bht, bhaut*. It canonicalizes spellings via IPA and generates 10 romanized variants per word from Hindi Wikipedia ([PyPI dhvani](https://pypi.org/project/dhvani/)).
- **Other work on variation**
  - Earlier normalization work describes inconsistent spelling of romanized Hindi and uses noisy-channel normalization ([arXiv 1604.03136](https://arxiv.org/pdf/1604.03136); [Singh, Choudhary & Shrivastava, CICLing 2018, arXiv 1804.00804](https://arxiv.org/abs/1804.00804)).
  - Gharami et al. (arXiv 2511.22769, Nov 2025) release about 1.8M Hindi transliteration pairs. They target the lack of spelling and pronunciation diversity in existing resources (snippet) ([arXiv 2511.22769](https://arxiv.org/html/2511.22769v1)).
- **RomanSetu** compares "natural" romanization (IndicXlit) with deterministic ITRANS. They behave differently (Llama 2 fertility 2.98 vs 3.91) ([arXiv 2401.14280](https://arxiv.org/html/2401.14280v1)).
- **Transliteration benchmarking** (arXiv 2505.19851, May 2025) found GPT-family models generally beat the specialized IndicXlit on most Indian-language transliteration instances (snippet) ([arXiv 2505.19851](https://arxiv.org/pdf/2505.19851)).

### Inferences
- A principled variant-perturbation generator can be built from **Dakshina's attested romanizations with frequency counts**. Sampling a less-frequent attested variant for a word is "natural noise" with an empirical prior. Aksharantar adds coverage. HingCorpus can supply real-world variant clusters such as kya/kia/kyaa and nahi/nhi/nahin by clustering on edit distance plus a phonetic key.
- The common variation patterns (vowel doubling, h-dropping, a/u alternation, consonant clusters) are 1–2 character edits. Byte models should in principle be less sensitive to them than subword models. This is the core hypothesis to test.

### Gaps
- I found no recent, citable statistic for the average number of distinct romanizations per Hindi word, either from Dakshina or social media. I could not extract the Dakshina PDF text to check the paper's own counts. The student could compute this directly from the Dakshina lexicon files.
- hinglishNorm's license and download location were not confirmed.

---

## 5. Short-answer / exact-match datasets that could be perturbed (sizes and licenses)

### Takeaway
The best ready-made **exact-match** resource for romanized Hinglish is **Hinglish-TOP** (Apache-2.0, ~10.9K human utterances, EM metric). For Devanagari and mixed script, **MASSIVE hi-IN** (CC BY 4.0, intent + slot exact match) and **COMI-LINGUA** (CC-BY-4.0, NER/LID/TN, both scripts) fit. Natural Hinglish QA is scarce: the 2018 Code-Mixed QA set has 1,694 Hinglish questions, and a Sept 2026 paper says it had to synthesize Hinglish QA.

### Cited Findings
| Dataset | Script | Task / metric | Size | License | Source |
|---|---|---|---|---|---|
| **Hinglish-TOP** (Google; CST5, TLLM 2023) | Romanized Hinglish | Task-oriented semantic parsing; **exact-match accuracy** | ~10,896 human (≈2,993 train / 1,390 val / 6,513 test) + ~170K synthetic; TSV with English query, CS query, both parses, domain (from TOPv2) | **Apache-2.0** | [GitHub](https://github.com/google-research-datasets/Hinglish-TOP-Dataset); [paper](https://ar5iv.labs.arxiv.org/html/2211.07514) |
| **MASSIVE hi-IN** (Amazon, ACL 2023) | Devanagari Hindi | Intent (60) + slots (55); paper reports **exact-match accuracy**, intent accuracy, slot F1 | 11,514 / 2,033 / 2,974 | **CC BY 4.0** | [HF](https://huggingface.co/datasets/AmazonScience/massive); [arXiv 2204.08582](https://arxiv.org/pdf/2204.08582) |
| **COMI-LINGUA** (IIT Gandhinagar, EMNLP Findings 2025) | Roman + Devanagari; many examples are Devanagari Hindi with embedded Latin English (mixed script) | LID, MLI, POS, NER, TN, MT | 376K annotations (paper); HF shows 181,463 rows (LID 35.5K, MLI 31.2K, MT 29.7K, NER 24.9K, POS 30.6K, TN 29.5K) | **CC-BY-4.0** | [HF](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA); [arXiv 2503.21670](https://arxiv.org/html/2503.21670v3) |
| **Code-Mixed QA Challenge** (Chandu et al., CALCS 2018) | Romanized Hinglish (+ Tenglish, Tamlish) | Factoid QA | 1,694 Hinglish questions | not found | [ACL W18-3204](https://aclanthology.org/W18-3204/) |
| **GLUECoS** (Microsoft, ACL 2020) | Hi-En CS | LID, POS, NER, sentiment, **QA**, **NLI** | varies; QA and NLI hardest | sources vary; "all datasets publicly available", NLI release planned | [arXiv 2004.12376](https://arxiv.org/pdf/2004.12376) |
| **LinCE** (LREC 2020) | Hi-En CS | LID, POS, NER (+ sentiment for other pairs) | 10–11 corpora, 4 language pairs | leaderboard at ritual.uh.edu/lince (liveness unverified) | [ACL 2020.lrec-1.223](https://aclanthology.org/2020.lrec-1.223) |
| **IndicGenBench** XQuAD-IN / XorQA-IN (Google, ACL 2024) | Native scripts, 29 languages | Short-answer span QA | multi-way parallel | XorQA-IN mirror lists MIT; Flores-IN CC-BY-SA-4.0 (verify) | [GitHub](https://github.com/google-research-datasets/indic-gen-bench/); [HF](https://www.huggingface.co/datasets/google/IndicGenBench_xorqa_in/blame/main/README.md) |
| **Aksharantar / IndicXlit test** | Roman ↔ Devanagari | Word transliteration (exact match / CER) | Hindi test 5,693 | CC-BY / CC0 | [HF](https://huggingface.co/datasets/ai4bharat/Aksharantar) |
| **Dakshina** | Roman ↔ Devanagari | Word and sentence transliteration | 25K / 2.5K / 2.5K words; ~10K sentences | CC BY-SA 4.0 | [GitHub](https://github.com/google-research-datasets/dakshina) |
| **PHINC** (W-NUT 2020) | Romanized Hinglish → English | MT | 13,738 pairs | CC-BY-4.0 (HF mirror) | [arXiv 2004.09447](https://arxiv.org/pdf/2004.09447); [Zenodo](https://zenodo.org/records/3605597) |
| **HinGE** (INLG 2021) | Hinglish (human + rule-generated from parallel Hi-En) | Generation / evaluation | — | not verified | [ar5iv 2107.03760](https://ar5iv.arxiv.org/html/2107.03760) |
| **FIRE 2013 Transliterated Search** | Hi-En queries, word-level tags, Hindi words transliterated | Query LID / back-transliteration | 500 dev + 406 test queries | non-commercial research only | [IIT KGP](https://cse.iitkgp.ac.in/resgrp/cnerg/qa/fire13translit/index.html) |
| CodeMix_Query_Normalization_India (HF) | Hinglish / Punjabi queries → English, incl. e-commerce | Normalization | 100 samples | Apache-2.0 | [HF](https://huggingface.co/datasets/karanverma19/CodeMix_Query_Normalization_India/blob/main/README.md) |

- The Code-Mixed QA set and the HingLID data are **romanized-script only**. COMI-LINGUA is the only large, CC-BY, human-annotated set found with **genuine Devanagari+Latin mixed-script** sentences ([HF](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA)).
- **E-commerce**: one Indian platform's analysis found about **21% of non-English queries are Hinglish**. It proposes Hinglish→English query translation but releases no large public query set (snippet) ([arXiv 2208.03713](https://arxiv.org/pdf/2208.03713)). I found **no large public Hinglish product-search dataset with relevance labels**.
- **"Does the Truthfulness Signal Survive Code-Mixing?"** (arXiv 2609.22138, Sept 2026) builds a 5,674-item QA benchmark from XQuAD-hi, IndicQA-hi and XQuAD-en. The Hinglish portion (~2,242 items) is synthesized by swapping ~40% of content words via MUSE. The authors say they **could not find naturally occurring Hindi–English code-mixed QA data** (snippet) ([arXiv 2609.22138](https://arxiv.org/pdf/2609.22138)).
- **Baseline difficulty**: in CST5, the XXL model with augmentation reaches about 60% EM at 100 seed examples, and gains of more than 40 points are cited at that size ([CST5](https://ar5iv.labs.arxiv.org/html/2211.07514)).

### Inferences
- The most efficient design for a quick study:
  - **(i) Hinglish-TOP test set (6.5K)** as the romanized exact-match core. Perturb Hindi tokens with Dakshina/Aksharantar attested variants.
  - **(ii) MASSIVE hi-IN test (2,974)**, transliterated to Roman, partially re-scripted to create Devanagari+Latin mixed script, and with Unicode perturbations (Section 3).
  - **(iii) COMI-LINGUA NER/TN** for in-the-wild mixed script.
  - All three are permissively licensed (Apache-2.0 / CC BY / CC-BY).
- Use a short-answer format (intent label, slot values, parse string) with normalized exact match (NFC + ZWJ/ZWNJ stripping + casefold for Roman). That fits generative decoder models such as BLT and Bolmo through prompting or light fine-tuning.

### Gaps
- Licenses for the Code-Mixed QA set, hinglishNorm, HinGE and GLUECoS's Hinglish NLI were not confirmed.
- I did not verify whether the LinCE leaderboard still accepts submissions or whether its test labels are public.
- "CodeMixBench: Evaluating Code-Mixing Capabilities of LLMs Across 18 Languages" (arXiv 2507.18791, July 2025) appeared in results, but I did not read its contents or license ([arXiv 2507.18791](https://arxiv.org/pdf/2507.18791)).

---

## 6. LLM robustness to code-mixing and transliteration (2024–2026): what exists and where the gap is

### Takeaway
2024–2026 work consistently shows that LLMs **degrade on romanized and code-mixed Indic input**:
- 5–12 F1 below native script on real WhatsApp messages;
- monotonic drops as code-mixing density rises;
- phonetic-misspelling jailbreaks exploiting tokenization;
- near-zero phrase integrity under romanization.

**None of these studies evaluates a byte-level LLM.** The gap is a controlled comparison of byte-level vs subword models, on exact-match tasks, under natural Hinglish spelling variants, script switches and Devanagari Unicode perturbations.

### Cited Findings
- **Script Gap** (Khullar et al., Univ. of Pittsburgh; arXiv 2512.10780, Dec 2025)
  - Data: about 3,156 real WhatsApp maternal-health messages in English, Hindi, Telugu, Kannada, Marathi, Punjabi and Nepali.
  - Romanized messages trail native script by **5–12 F1**.
  - Models usually recover the intent of romanized messages, but their labels are brittle under "orthographic noise", and romanized messages are over-assigned "Insufficient Information".
  - Code-mixed romanized messages scored 80.3 F1 vs 70.4 F1 for non-code-mixed romanized ones, because English words act as anchors.
  - Script normalization recovers most of the gap.
  - Models tested: GPT-4o, Claude Sonnet 4.5, DeepSeek V3, Llama 4 Maverick, Qwen3-80B, GPT-OSS-20B, Mixtral, Qwen2.5-7B, Sarvam. **No byte-level models** ([arXiv 2512.10780](https://arxiv.org/html/2512.10780v1)).
- **Indi-RomCoM** (Das et al., arXiv 2606.30790, 29 June 2026): 7 instruction-following tasks, 4 Indic languages, 3 controlled code-mixing intensity levels.
  - LLMs consistently underperform on romanized code-mixed instructions, and degradation grows with mixing density.
  - Reasoning tasks degrade less than detection tasks.
  - Models: proprietary, open-weight and Indic LLMs; no byte-level model mentioned. Data license not stated ([arXiv 2606.30790](https://arxiv.org/abs/2606.30790)).
- **CodeMixBench** (arXiv 2505.05063, May 2025) builds BigCodeBench prompts in Hinglish, Spanish-English and Pinyin-English. Code-mixed prompts lower Pass@1 for 1.5B–15B models, with larger drops at higher mixing ([arXiv 2505.05063](https://arxiv.org/html/2505.05063v1)).
- **Code-Mixed Phonetic Perturbations for Red-Teaming LLMs** (Aswal & Jaiswal, arXiv 2505.14226, May 2025; v4 retitled)
  - Combines Hinglish code-mixing with phonetic misspellings such as "haet" for "hate" to jailbreak LLMs.
  - Frames this as a **tokenizer-level vulnerability**.
  - Claims it generalizes to Gemini-3-Pro; a vulnerability database lists GPT-4o and Llama-3-8B-Instruct ([arXiv 2505.14226](https://arxiv.org/abs/2505.14226v4); [promptfoo DB](https://promptfoo.dev/lm-security-db/vuln/code-mixed-phonetic-attack-ec098e20)).
- **Informal Hindi tokenizer study** (LoResLM 2026): all tokenizers, including byte-level ones, degrade severely under romanization, with phrase integrity near zero ([ACL](https://aclanthology.org/2026.loreslm-1.2/)).
- **COMI-LINGUA** (2025): closed-weight LLMs significantly beat open-weight ones zero-shot, one-shot prompting helps, and fine-tuned open models reach 95.25 NER F1 ([arXiv 2503.21670](https://arxiv.org/html/2503.21670v3)).
- **RomanSetu** (ACL 2024)
  - With few-shot prompting, base Llama 2 does far worse on romanized Hindi→English translation than on native script: 6.4 vs 16.7 BLEU (1-shot).
  - After continual pretraining and SFT on romanized data, romanized beats native: 28.6 vs 25.3.
  - Romanized embeddings align more closely with English ([arXiv 2401.14280](https://arxiv.org/html/2401.14280v1)).
- **Sister-language analogues**
  - Bangla: "Robustness of LLMs to Transliteration Perturbations" (BLP 2025) uses realistic and adversarial (salience-ranked) word transliteration ([ACL](https://aclanthology.org/2025.banglalp-1.27/)).
  - Nepali (CHIPSAL 2026): back-transliterating romanized input to Devanagari improves mBERT/MuRIL sentiment accuracy (snippet) ([ACL](https://aclanthology.org/2026.chipsal-1.12/)).
  - Sinhala (NeurIPS 2026 listing): much of the reported romanized-vs-native perplexity gap is an artifact of the unit of measurement (snippet) ([NeurIPS](https://neurips.cc/virtual/2026/162626)).
- **TokSuite** (Dec 2025) is the closest controlled "tokenizer-only" robustness study, but it **excludes Hindi** ([arXiv 2512.20757](https://arxiv.org/abs/2512.20757)).
- **BLT's and Bolmo's** robustness and character evaluations are English, or English plus generic multilingual character tasks (EXECUTE). Neither covers Indic code-mixing ([BLT](https://arxiv.org/html/2412.09871); [Bolmo](https://arxiv.org/html/2512.15586)).

### Inferences
- **Novel contribution space** (not covered by any work found):
  - A matched comparison of byte-level LLMs (ByT5, BLT, Bolmo, plus any 2026 byteified checkpoints) against their subword parents (Llama 3 for BLT, Olmo 3 / OLMo 2 for Bolmo, mT5 for ByT5).
  - Run on exact-match Hinglish tasks under (a) natural spelling-variant substitution with attested-frequency priors, (b) Roman↔Devanagari script switching and intra-sentence mixed script, and (c) Unicode-equivalence and invisible-character perturbations.
  - The Bolmo/Olmo and BLT/Llama pairings give a near-controlled "same data, different input unit" contrast that existing Indic robustness papers lack.
- The Sinhala result implies that **perplexity comparisons across scripts must use bits-per-byte (or bits-per-character)**, not per-token loss. Exact-match accuracy avoids this issue, which is a methodological argument for the student's choice of metric.
- Script Gap's finding that code-mixed romanized text does *better* than pure romanized text suggests mixing intensity should be a controlled variable, as Indi-RomCoM does.

### Gaps
- I could not confirm which byte-level tokenizer the LoResLM 2026 paper evaluated, or its numbers (PDF not extractable).
- I did not read the full Indi-RomCoM paper for its languages, models or data release.
- I found no 2024–2026 Hinglish exact-match QA benchmark with *natural* (non-synthetic) code-mixing.

---

## 7. Venues, workshops and shared tasks with Hinglish / code-mixed data

### Takeaway
CALCS (the NAACL/ACL code-switching workshop) is the core venue. LoResLM, BLP, CHIPSAL and IndoNLP have hosted 2025–2026 Indic romanization and robustness papers. FIRE 2025's code-mixed tasks focused on Dravidian languages rather than Hinglish. Hinglish shared tasks are mostly 2021–2022 (HinglishEval, WMT22 MixMT).

### Cited Findings
- **CALCS 2025** (7th workshop) was held with NAACL 2025 in Albuquerque on 3 May 2025. It ran a **Shared Task on Automatic Evaluation for Code-Switched Text Generation**, with data on the HF org "CALCS2025". The workshop page is code-switching.github.io/2025 ([ACL events](https://aclanthology.org/events/calcs-2025/); [LINGUIST List](https://linguistlist.org/issues/36/647/); [HF](https://huggingface.co/CALCS2025)). The 2018 CALCS hosted the Code-Mixed QA Challenge ([W18-3204](https://aclanthology.org/W18-3204/)).
- **FIRE 2025** (Varanasi, 17–20 Dec 2025) had Dravidian code-mixed tasks: WILD word-level LID for Tamil, Telugu, Malayalam, Kannada and Tulu mixed with English, and offensive language identification. **No FIRE 2025 Hinglish task was found** (snippet). FIRE 2013 ran a Transliterated Search track with Hindi-English queries ([IIT KGP](https://cse.iitkgp.ac.in/resgrp/cnerg/qa/fire13translit/index.html)).
- **WMT 2022 MixMT**: English/Hindi→Hinglish and Hinglish→English translation ([statmt.org](https://statmt.org/wmt22/code-mixed-translation-task.html)).
- **HinglishEval** (INLG 2022): quality rating of synthetic Hinglish ([arXiv 2206.08053](https://arxiv.org/pdf/2206.08053)).
- **IndoNLP 2025** (COLING 2025 workshop): back-transliteration of romanized Indic text, e.g. Hindi Roman→Devanagari with LLaMA ([ACL 2025.indonlp-1.15](https://aclanthology.org/2025.indonlp-1.15)).
- **LoResLM 2026** (Rabat, March 2026) hosted the informal-Hindi tokenizer robustness paper ([ACL](https://aclanthology.org/2026.loreslm-1.2/)).
- **BLP 2025** (Mumbai, Dec 2025) hosted the Bangla transliteration-robustness paper ([ACL](https://aclanthology.org/2025.banglalp-1.27/)).
- **CHIPSAL 2026** hosted a romanized-Nepali study (snippet) ([ACL](https://aclanthology.org/2026.chipsal-1.12/)).
- **WILDRE** (LREC workshop) published L3Cube-HingCorpus/HingBERT in 2022 ([ACL 2022.wildre-1.2](https://aclanthology.org/2022.wildre-1.2.xml)).
- **EMNLP 2025 Findings** (COMI-LINGUA) and **ACL 2024** (RomanSetu, IndicGenBench, MYTE) show that main venues accept Indic code-mixed and tokenization work ([COMI-LINGUA](https://aclanthology.org/2025.findings-emnlp.422/); [IndicGenBench](https://preview.aclanthology.org/setup/2024.acl-long.595); [MYTE](https://aclanthology.org/2024.acl-long.804)).

### Inferences
- For a BTech-scale, quick, publishable evaluation, the best-fit targets are **CALCS** (thematically exact), **LoResLM**, **IndoNLP/CHIPSAL** (Indic romanization focus), or **ICON/FIRE working notes**. A Findings-track paper is plausible if the byte-vs-subword controlled comparison is clean.

### Gaps
- I did not verify 2026 CALCS dates or calls, ICON 2025/2026 shared tasks, VarDial 2025–2026 Indic tasks, or FIRE 2026 tracks. Searches did not surface them, so check the venue sites directly.
- I did not check whether CALCS 2025 shared-task data includes Hinglish.

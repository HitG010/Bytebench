# Novelty check

Date of the check: 13 October 2026. Do this check again before each submission.

## Result

**No paper overlaps with this project.** No paper tests a byteified model (Bolmo, Bwen, Blama) or any other byte-level LLM against its subword parent on:

- identifier copying,
- exact extraction under whitespace or punctuation changes,
- Hinglish spelling variants, or
- Devanagari Unicode variants.

The Nature paper has no noise tests. None of the 9 papers that cite Bolmo evaluates robustness or Indian text.

## Method

1. **arXiv API:** 7 queries, sorted by submission date, papers from 2025 onwards. 235 hits; a keyword filter kept 58. I read the closest abstracts.
   - byte-level / tokenizer-free + Hinglish, code-mixing, romanization, transliteration
   - byte-level / tokenizer-free + robustness, noise, typos, perturbation
   - Bolmo, byteification, Bwen, Blama
   - tokenization + identifiers, exact or verbatim copying
   - Hinglish / Hindi-English + tokenizer, robustness, spelling variation
   - Devanagari / Hindi / Indic + Unicode, normalization, zero-width, nukta, homoglyph
   - tokenization + robustness + noise, typo, non-canonical
2. **Semantic Scholar:** all papers that cite Bolmo (9), TokSuite (6) and BLT (180, filtered by title).
3. **Web search:** 3 queries for recent work outside arXiv.

The script is reproducible: it is the arXiv query list above with `sortBy=submittedDate`.

## Closest work and how this project is different

| Paper | What it does | Difference from this project |
|---|---|---|
| Tao, Friedland and Kong, "When Is Noise Response Universal? Tokenization as the Hidden Variable in Language Models" (arXiv 2608.26319, Aug 2026) | Character noise separates models because one character edit makes the tokenizer re-segment the word. Encoders and decoder LLMs. | No byte-level LLMs, no matched pairs, no Indian text, no exact copying. **Use its mechanism** in our token-inflation analysis. |
| TokSuite (arXiv 2512.20757, Dec 2025) | 14 matched 1B models that differ only in tokenizer; noise tests | Multiple-choice only; no Hindi; not deployed byte LLMs. |
| Aleph Alpha, "A Family of LLMs Liberated from Static Vocabularies" (arXiv 2603.15953, Mar 2026) | Converts Llama 3.1 8B/70B to byte-level HAT models; says HAT is more robust to spelling differences | English and German only; no systematic noise test. **This is another matched pair** (see below). |
| "Quantifying and Mitigating Korean Jamo-Level Typographical Vulnerabilities in LLMs" (arXiv 2608.30229, Aug 2026) | Script-level typos inside Korean syllables; accuracy falls with noise | Korean, subword models only. It is the Korean counterpart of our Devanagari test. Cite it. |
| "Language-Specific Effects of Tokenizer Choice in Multilingual LMs" (arXiv 2610.12144, Oct 2026) | 123 models, 54 tokenizers; low-resource languages are more sensitive | Bits per byte only; no noise; no byte models. |
| "Don't Touch My Diacritics" (arXiv 2410.24140) | Unicode normalization of diacritics, including Hindi nukta | Parsing task, not LLM robustness. |
| Dwivedi and Gopalan, ACL 2026 (2026.acl-long.1037) | Intrinsic tokenizer metrics for Hindi and Marathi; grapheme-cluster tokenizer | Tokenizer design, not byte LLM robustness. |
| Devanagari OCR papers (arXiv 2606.29213, 2609.21595) | Strip ZWJ/ZWNJ and normalize to NFC before scoring | Support our metric choices; OCR task. |

## Second check: 13 November 2026

**Still no overlap.** Method: the arXiv API (7 queries, papers from June 2026), all papers in Semantic Scholar that cite
the Bolmo preprint (14), the Nature paper (3), TokSuite (11) and Bao et al. (1), and 5 web searches.

| Paper | What it does | Action |
|---|---|---|
| Zhang and Tong, "One Byte, One Token" (arXiv 2611.13607, 10 Nov 2026) | Converts a 27B subword model into a pure byte model without patches. CUTE and EXECUTE, no noise tests. | Cited (related work). |
| Schaeffer and Koyejo, "Tokenizer Myths and Where To Find Them" (arXiv 2611.04215) | Bits per byte is not neutral to the tokenizer. | A caution for our BPB column (appendix only). Not cited yet. |
| Zhao et al., MulTypo (arXiv 2510.09536); Aliakbarzadeh et al. (arXiv 2501.08322) | Typo robustness of subword LLMs in several languages. | Cited. |
| van der Goot, Findings of ACL 2026 | Tokenizer designs are very similar; normalization only when it helps. | Cited. |
| Koutsiaris (arXiv 2608.28151) | A preregistered negative result on nested byte-level vocabularies. | Cited (preregistration). |
| Tang et al., pixel-based LMs (arXiv 2610.24290) | Pixel models lose less under typos but are hard to adapt. | Not cited (other input type). |

Risk: the field moves fast (two new byteification papers in 2026). Put a preprint on arXiv early.

## Effects on the plan

1. **A new optional model pair:** `Aleph-Alpha/llama-3_1-8b-tfree-hat-base` against `meta-llama/Meta-Llama-3.1-8B`.
   - It also has SFT and DPO variants, so we can compare instruction-tuned models.
   - HAT splits bytes into words at whitespace. Bolmo learns its patches. So space insertion and deletion can show a difference between the two designs.
   - License: "other". Read it before use. Add the pair in Phase 6 only.
2. **Token-inflation analysis (Phase 4):** measure how much each perturbation increases the subword token count and re-segments the word. Connect this to the accuracy loss, following arXiv 2608.26319.
3. **Related work section:** add the papers in the table.
4. **Repeat the check:** before each submission, run the same queries again and read all new hits from the last 3 months.

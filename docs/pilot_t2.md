# Pilot: T2 Devanagari on the Bolmo-1B set

Date: 16 October 2026. Three pilots on the same 100 items (`t2-00000`–`t2-00099`). Config
`configs/t2_pilot.yaml`; results `results/t2_pilot`, `results/t2_pilot2`, `results/t2_pilot3` (not in
git). Command: `scripts/analyze.py --results <folder> --task t2_devanagari --clean data/processed/t2_clean.jsonl`.

## Set-up

| Item | Value |
|---|---|
| Source | MASSIVE 1.1 hi-IN (Amazon, CC BY 4.0), from the official archive (`scripts/fetch_massive.py`). Archive SHA-256 `4cba5faa…1577`, `hi-IN.jsonl` `5ec38fdc…700c`. The Hugging Face loading script was not used. |
| Items | One slot span per utterance (`src/bytebench/data/massive_hi.py`): Devanagari and no Latin letters, occurs once in the text, unique after NFC, slot types with at least 100 unique spans (15 types). 1,000 items. |
| Oversampling | Only 647 of the 5,034 unique spans have a nukta letter or an independent vowel. All spans that `nukta_precompose`, `nukta_decompose` or `vowel_split` changes are taken first (457 in the allowed slot types); the other 543 items are a random sample. Thus the item set has more nukta letters and independent vowels than MASSIVE. |
| Unicode forms | The source has both nukta forms: 611 utterances have precomposed nukta letters (not NFC), 1,216 have decomposed ones. 91% of the 1,000 spans are NFC. |
| Noise | `nukta_precompose` 1.0, `nukta_decompose` 1.0, `vowel_split` 1.0, `joiner_insert` 0.5 and 1.0, `zero_width` 0.1 (answer); `punct_insert` 0.1 (context, control). Seed 0. 374 prompts per model. |
| Not used | `nfd`: on these spans it changes exactly the spans that `nukta_decompose` changes, with the same result (in Devanagari, NFD only splits the precomposed nukta letters). |
| Models, device | As in T1: Bolmo-1B set, pinned revisions, Kaggle 2 × T4, float32, greedy, 4 clean shots, copy mode, gold scoring |
| Data check | In each pilot, the SHA-256 of the data files on Kaggle was the same as the local build |

## 1. Tokenizer check (`scripts/inspect_t2_tokenizers.py`, `results/t2_tokenizers.json`)

| Model set | Normalizer | Invisible noise (clean and noisy text give the same IDs) |
|---|---|---|
| Bolmo-1B (parent, Stage 1, final) | none | none: every draw changes the input of all three models |
| Bwen-8B (parent, Stage 1, final) | NFC | `nukta_precompose` and `nukta_decompose`: 100% of draws, for all three models |

- For the 8B set, the two nukta noise types are invisible. Their effect there must be 0; this is a
  check of the 8B run.
- The OLMo-2 tokenizer gives 2.63 UTF-8 bytes per token on these texts (less than one Devanagari
  character per token; an English sample sentence: 4.69, `results/tokenizers.json`).

## 2. Pilot 1: span not marked

Prompt as in T1: "Copy the {slot} from the text exactly as it is written."

| Model | Clean strict EM | Clean answers that contain the gold |
|---|---|---|
| Parent | 0.15 | 0.72 |
| Stage 1 | 0.04 | 0.72 |
| Final | 0.16 | 0.62 |

The models found the region of the span, but not its boundaries (gold `आगरा`, answer `आगरा में सम`).
Thus the test measured span finding in Hindi, not copying. T1 does not have this problem, because an
ID is easy to see in a sentence.

**Change:** show the span in square brackets in the text (`Text: [आगरा] में समय क्या है`), with the
instruction "Copy the {slot} in square brackets exactly as it is written." The brackets are not part
of the answer, and noise does not change them (`Example.context`, `meta["marks"]`).

## 3. Pilot 2: span marked in the text

| Model | Clean strict EM |
|---|---|
| Parent | 0.42 |
| Stage 1 | 0.17 |
| Final | 0.67 |

The parent often copied the whole text from its start (`क्या आप अगले घंटे के लिए…` for the gold
`अगले घंटे`), and it almost never predicted a newline after the gold (tf_stop 0.01).

**Change:** the shot answers are also shown in brackets (`Answer: [आगरा]`). The model copies the
bracketed part of the text; `metrics.strip_marks` removes the brackets from the prediction before
scoring, and the gold is scored as ` [gold]`.

## 4. Pilot 3: span and answers marked

**Clean accuracy:**

| Model | Strict EM | tf_em | Gold bits per byte |
|---|---|---|---|
| Parent | 0.92 | 0.91 | 0.041 |
| Stage 1 | 0.88 | 0.88 | 0.052 |
| Final | 0.87 | 0.88 | 0.043 |

All three models are above 0.8. Stage 1 is much better than in T1 (0.58): the marked format is easy
for it.

**Strict EM, clean / noisy (items that the noise changes):**

| Noise | Items | Parent | Stage 1 | Final |
|---|---|---|---|---|
| zero_width 0.1 | 62 | 0.89 / 0.55 | 0.89 / 0.31 | 0.85 / 0.66 |
| joiner_insert 1.0 | 44 | 0.89 / 0.73 | 0.93 / 0.48 | 0.91 / 0.80 |
| joiner_insert 0.5 | 31 | 0.87 / 0.68 | 0.94 / 0.61 | 0.87 / 0.68 |
| vowel_split 1.0 | 29 | 0.90 / 0.93 | 0.86 / 0.83 | 0.86 / 0.90 |
| nukta_precompose 1.0 | 11 | 0.91 / 0.91 | 0.91 / 0.64 | 0.91 / 0.73 |
| nukta_decompose 1.0 | 11 | 0.82 / 0.82 | 0.55 / 0.82 | 0.82 / 0.91 |
| punct_insert 0.1 (control) | 86 | 0.91 / 0.78 | 0.88 / 0.78 | 0.88 / 0.77 |

**Comparisons** (DiD for final − parent; conditional retention for the other two; 95% bootstrap CI):

| Noise | Final − parent DiD | Stage 1 − parent retention | Final − Stage 1 retention |
|---|---|---|---|
| zero_width | +0.145 [−0.016, +0.306] | −0.216 [−0.353, −0.059] | +0.347 [+0.204, +0.510] |
| joiner_insert 1.0 | +0.045 [−0.114, +0.205] | −0.289 [−0.447, −0.132] | +0.333 [+0.205, +0.487] |
| vowel_split | +0.000 [−0.103, +0.103] | −0.042 [−0.125, +0.000] | +0.043 [+0.000, +0.130] |
| nukta_precompose | −0.182 [−0.545, +0.182] | −0.333 [−0.667, +0.000] | +0.000 [−0.333, +0.333] |
| nukta_decompose | +0.091 [−0.182, +0.364] | +0.000 (5 items) | +0.000 (6 items) |
| punct_insert | +0.012 [−0.081, +0.105] | +0.028 [−0.056, +0.111] | +0.014 [−0.043, +0.086] |

- The pattern is the same as in T1: Stage 1 is less robust than the parent to inserted invisible
  characters (zero_width, joiner_insert), and the Stage-2 training makes the final model robust again.
- vowel_split has almost no effect on any model.
- The nukta cells have only 11 items each; no conclusion is possible.

**Other observations:**

- The parent did not start 21 of 374 answers with `[`; the final model started all with `[`.
- Some answers have a broken character (U+FFFD): parent 6, Stage 1 2, final 4 of 374. Most of them
  are long answers that the generation limit cut in the middle of a 3-byte character. They are wrong
  in any case.
- Time per prompt (with gold scoring): parent 1.22 s, Stage 1 2.73 s, final 1.66 s. Kernel: 31 minutes.
  A T2 prompt is approximately 850 bytes (T1: 450).

## 5. Decisions for the main run (`docs/preregistration_t2.md`)

1. Keep the pilot-3 format: span and shot answers in square brackets.
2. Items `t2-00100`–`t2-00999` (the same 1,000-item set; the pilot items are excluded).
3. One primary rate per noise type: `joiner_insert` 1.0 (it changes more spans than 0.5), the others
   as in the pilot. `punct_insert` stays as the control.
4. Items per noise type: zero_width 531, joiner_insert 368, vowel_split 233, nukta_precompose 119,
   nukta_decompose 78, punct_insert 809. 3,038 prompts per model, approximately 2.5 hours.
5. Expected 95% CI half-width of the final − parent DiD (pilot SD): zero_width ±0.06,
   joiner_insert ±0.05, vowel_split ±0.04, nukta_precompose ±0.11, nukta_decompose ±0.12,
   punct_insert ±0.03.

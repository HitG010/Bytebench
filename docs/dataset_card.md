# Dataset card: bytebench

Version: 13 November 2026 (draft for the release). The data files are made by the code; they are not in git.

## What it is

An exact-copy benchmark for language models on noisy Indian text. Each item is a text and a span in it. The model
must write the span. Each item has two gold answers:

- **copy:** the span exactly as it is written in the text (with the noise);
- **canonical:** the clean span.

| Task | Items | Source | Noise types |
|---|---|---|---|
| T1 identifiers | 1,000 clean, 6,399 noisy draws | Synthetic (this project) | antspeak, drop, repeat, random_case, space_insert, space_delete, separator_swap, homoglyph, zero_width, punct_insert (context only) |
| T2 Devanagari spans | 1,000 clean, 2,381 noisy draws | MASSIVE 1.1 hi-IN slot values | nukta_precompose, nukta_decompose, joiner_insert, vowel_split, zero_width, punct_insert (context only) |
| String probe | 1,050 clean | Synthetic (this project) | none |

Items 0–99 of T1 and T2 (and 0–149 of the string probe) were used for pilots and smoke tests. The results in the
paper use the other items.

## How to make it

```bash
python scripts/build_data.py --config configs/t1_main.yaml
python scripts/fetch_massive.py && python scripts/build_data.py --config configs/t2_main.yaml
python scripts/build_data.py --config configs/strings_main.yaml
```

The generators have fixed seeds. The SHA-256 of each file is in the preregistration of its run (`docs/`).

## Fields

`id`, `task`, `slot` (what to copy, e.g. "order ID"), `left`, `span`, `right` (the text is `left + span + right`),
`canonical` (the clean span), `perturbation`, `rate`, `target` (answer or context), `seed`, `meta` (format, language
of the carrier sentence, template; for T2 the span marks `[` `]`).

## T1: identifiers

Random identifiers of nine Indian types in English or Hinglish carrier sentences from a fixed template set: order IDs
(two retailer formats), PIN codes, phone numbers, IFSC codes, vehicle numbers, PNR numbers, UPI IDs, product model
numbers and postal tracking numbers.

**All identifiers are randomly generated. No Aadhaar or PAN numbers are included.** Some generated values can match
real ones by chance:

- the phone numbers are in allocated Indian mobile ranges (first digit 6 to 9);
- the UPI IDs use real payment handles (e.g. `@okaxis`, `@ybl`) with common first names;
- the vehicle numbers and the IFSC codes follow the real formats (real state and bank codes).

Do not use the values to contact or to identify a person or an account.

## T2: Devanagari spans

Slot values from MASSIVE 1.1, locale hi-IN (FitzGerald et al., 2023; CC BY 4.0): one Devanagari span per utterance,
from slot types with at least 100 unique values, with no Latin letters and no duplicate spans after NFC. Spans that a
rare noise type can change (nukta letters, independent vowels) are taken first, so **the set oversamples them and is
not a random sample of MASSIVE**. The span is shown in square brackets. T2 contains person names that are in MASSIVE.

## String probe

Random strings of 6, 10, 14, 18 and 22 characters in three formats (plain digits; the same digits with a hyphen
after every 4 digits; uppercase letters), in English or Hinglish carrier sentences. No noise. The 12-digit Aadhaar
length is not used.

## Noise

Synthetic, one rate per noise type (`configs/t1_main.yaml`, `configs/t2_main.yaml`). Draws that the noise does not
change are removed, and so are draws whose span is not unique in the text. We did not measure how often each noise
type occurs in real text. The Devanagari noise types change only the encoding or add invisible characters.

## Known limits

- Synthetic identifiers and synthetic noise; templates repeat (37 carrier templates in T1).
- T2 oversamples rare Devanagari features.
- Hinglish is only in the carrier sentences; the benchmark has no natural spelling variation.

## Licenses

- Code: MIT (`LICENSE`).
- T1 and the string probe: CC BY 4.0.
- T2: derived from MASSIVE 1.1, CC BY 4.0; cite FitzGerald et al. (2023).

"""Devanagari variants that look the same (or nearly the same) but have different bytes.

- Nukta letters U+0958-U+095F are composition exclusions: NFC turns the precomposed form into
  base + NUKTA (U+093C) and never composes it back. A tokenizer with an NFC normalizer (e.g. Qwen)
  therefore cannot see ``nukta_precompose``; one without a normalizer (e.g. dolma2/OLMo) can.
- ZWJ/ZWNJ after a virama only change how a conjunct renders.
- Independent vowels written as अ + vowel sign survive NFC (Unicode Standard, ch. 12, "do not use" table).
"""

from __future__ import annotations

import random
import re
import unicodedata

from .base import register

NUKTA = "\u093c"
VIRAMA = "\u094d"
ZWNJ, ZWJ = "\u200c", "\u200d"

PRECOMPOSED_NUKTA = {
    "\u0958": "\u0915" + NUKTA,  # क़
    "\u0959": "\u0916" + NUKTA,  # ख़
    "\u095a": "\u0917" + NUKTA,  # ग़
    "\u095b": "\u091c" + NUKTA,  # ज़
    "\u095c": "\u0921" + NUKTA,  # ड़
    "\u095d": "\u0922" + NUKTA,  # ढ़
    "\u095e": "\u092b" + NUKTA,  # फ़
    "\u095f": "\u092f" + NUKTA,  # य़
}
DECOMPOSED_NUKTA = {v: k for k, v in PRECOMPOSED_NUKTA.items()}
_DECOMPOSED_RE = re.compile("|".join(map(re.escape, DECOMPOSED_NUKTA)))

# Independent vowel -> अ + dependent vowel sign.
VOWEL_SPLIT = {
    "\u0906": "\u0905\u093e",  # आ -> अ + ा
    "\u0913": "\u0905\u094b",  # ओ -> अ + ो
    "\u0914": "\u0905\u094c",  # औ -> अ + ौ
    "\u0911": "\u0905\u0949",  # ऑ -> अ + ॉ
}

DEVANAGARI_CONSONANT = re.compile("[\u0915-\u0939\u0958-\u095f]")


@register("nukta_precompose")
def nukta_precompose(text: str, rate: float, rng: random.Random, **_) -> str:
    """base + NUKTA -> precomposed letter (the non-NFC form), per occurrence with probability ``rate``."""
    return _DECOMPOSED_RE.sub(lambda m: DECOMPOSED_NUKTA[m.group()] if rng.random() < rate else m.group(), text)


@register("nukta_decompose")
def nukta_decompose(text: str, rate: float, rng: random.Random, **_) -> str:
    """Precomposed nukta letter -> base + NUKTA, per occurrence with probability ``rate``."""
    return "".join(PRECOMPOSED_NUKTA[c] if c in PRECOMPOSED_NUKTA and rng.random() < rate else c for c in text)


@register("joiner_insert")
def joiner_insert(text: str, rate: float, rng: random.Random, **_) -> str:
    """Insert ZWJ or ZWNJ after a virama that starts a conjunct, with probability ``rate``."""
    out = []
    for i, c in enumerate(text):
        out.append(c)
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if c == VIRAMA and DEVANAGARI_CONSONANT.match(nxt) and rng.random() < rate:
            out.append(rng.choice([ZWJ, ZWNJ]))
    return "".join(out)


@register("vowel_split")
def vowel_split(text: str, rate: float, rng: random.Random, **_) -> str:
    """Write independent vowels as अ + vowel sign, per occurrence with probability ``rate``."""
    return "".join(VOWEL_SPLIT[c] if c in VOWEL_SPLIT and rng.random() < rate else c for c in text)


@register("nfd")
def nfd(text: str, rate: float, rng: random.Random, **_) -> str:
    """Canonical decomposition of the whole string (ignores ``rate``)."""
    return unicodedata.normalize("NFD", text)

"""Unicode look-alikes and invisible characters (UTS #39 confusables; Boucher et al., "Bad Characters")."""

from __future__ import annotations

import random

from .base import register

# Latin -> Cyrillic/Greek look-alikes. Digits are excluded on purpose: a digit look-alike could
# change the ID itself.
HOMOGLYPHS = {
    "A": "\u0410", "B": "\u0412", "C": "\u0421", "E": "\u0415", "H": "\u041d", "I": "\u0406",
    "K": "\u041a", "M": "\u041c", "O": "\u041e", "P": "\u0420", "T": "\u0422", "X": "\u0425",
    "Y": "\u03a5", "a": "\u0430", "c": "\u0441", "e": "\u0435", "i": "\u0456", "o": "\u043e",
    "p": "\u0440", "x": "\u0445", "y": "\u0443",
}
DASHES = ["\u2010", "\u2011", "\u2013", "\u2014", "\u2212"]
ZWSP = "\u200b"


@register("homoglyph")
def homoglyph(text: str, rate: float, rng: random.Random, **_) -> str:
    """Replace Latin letters with Cyrillic/Greek look-alikes with probability ``rate``."""
    return "".join(HOMOGLYPHS[c] if c in HOMOGLYPHS and rng.random() < rate else c for c in text)


@register("fullwidth")
def fullwidth(text: str, rate: float, rng: random.Random, **_) -> str:
    """Replace printable ASCII with fullwidth forms (U+FF01-FF5E) with probability ``rate``. NFKC undoes this."""
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" and rng.random() < rate else c for c in text)


@register("zero_width")
def zero_width(text: str, rate: float, rng: random.Random, **_) -> str:
    """Insert a zero-width space between two characters with probability ``rate``."""
    out = []
    for i, c in enumerate(text):
        out.append(c)
        if i + 1 < len(text) and rng.random() < rate:
            out.append(ZWSP)
    return "".join(out)


@register("dash_variant")
def dash_variant(text: str, rate: float, rng: random.Random, **_) -> str:
    """Replace ASCII hyphens with Unicode dashes with probability ``rate``."""
    return "".join(rng.choice(DASHES) if c == "-" and rng.random() < rate else c for c in text)

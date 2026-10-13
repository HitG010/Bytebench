"""Natural romanized-Hindi spelling variants and Roman -> Devanagari script switching.

Variants come from attested romanizations (Dakshina lexicons: ``native<TAB>roman<TAB>count``),
so "nahi" can become "nhi" or "nahin" only because people actually write those forms.
"""

from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from pathlib import Path

from .base import register

_WORD_RE = re.compile(r"([A-Za-z]+)")


class VariantLexicon:
    """Maps a romanized word to other attested romanizations of the same Hindi word."""

    def __init__(self, native_to_romans: dict[str, dict[str, int]]):
        self.native_to_romans = native_to_romans
        # A roman form can belong to several native words; keep the most frequent one.
        best: dict[str, tuple[str, int]] = {}
        for native, romans in native_to_romans.items():
            for roman, count in romans.items():
                if roman not in best or count > best[roman][1]:
                    best[roman] = (native, count)
        self.roman_to_native = {roman: native for roman, (native, _) in best.items()}

    @classmethod
    def from_dakshina(cls, tsv_paths: list[str | Path], min_count: int = 1) -> "VariantLexicon":
        table: dict[str, dict[str, int]] = defaultdict(dict)
        for path in tsv_paths:
            with Path(path).open(encoding="utf-8") as f:
                for row in csv.reader(f, delimiter="\t"):
                    if len(row) < 3:
                        continue
                    native, roman, count = row[0], row[1].lower(), int(row[2])
                    if count >= min_count:
                        table[native][roman] = table[native].get(roman, 0) + count
        return cls(dict(table))

    def native(self, roman: str) -> str | None:
        return self.roman_to_native.get(roman.lower())

    def variants(self, roman: str) -> dict[str, int]:
        native = self.native(roman)
        if native is None:
            return {}
        return {r: c for r, c in self.native_to_romans[native].items() if r != roman.lower()}

    def sample_variant(self, roman: str, rng: random.Random) -> str | None:
        """Sample another attested spelling, weighted by attestation count."""
        options = self.variants(roman)
        if not options:
            return None
        forms = sorted(options)
        return rng.choices(forms, weights=[options[f] for f in forms], k=1)[0]


# Tiny built-in lexicon for tests and demos only. Use Dakshina for real runs.
SEED_LEXICON = VariantLexicon({
    "नहीं": {"nahi": 50, "nahin": 20, "nhi": 15, "nai": 5},
    "क्या": {"kya": 60, "kia": 10, "kyaa": 5},
    "है": {"hai": 80, "h": 10, "he": 5},
    "मेरा": {"mera": 40, "meraa": 3},
    "अभी": {"abhi": 40, "abi": 5, "abhee": 2},
    "करो": {"karo": 30, "kro": 15, "karoo": 2},
})


def _match_case(src: str, new: str) -> str:
    if src.isupper() and len(src) > 1:
        return new.upper()
    if src[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


@register("romanized_variant")
def romanized_variant(text: str, rate: float, rng: random.Random, lexicon: VariantLexicon | None = None, **_) -> str:
    """Replace each known romanized Hindi word with an attested variant with probability ``rate``."""
    lex = lexicon or SEED_LEXICON

    def sub(m: re.Match) -> str:
        word = m.group()
        if lex.native(word) is None or rng.random() >= rate:
            return word
        new = lex.sample_variant(word, rng)
        return _match_case(word, new) if new else word

    return _WORD_RE.sub(sub, text)


@register("script_switch")
def script_switch(text: str, rate: float, rng: random.Random, lexicon: VariantLexicon | None = None, **_) -> str:
    """Write each known romanized Hindi word in Devanagari with probability ``rate`` (mixed-script output)."""
    lex = lexicon or SEED_LEXICON

    def sub(m: re.Match) -> str:
        word = m.group()
        native = lex.native(word)
        return native if native is not None and rng.random() < rate else word

    return _WORD_RE.sub(sub, text)

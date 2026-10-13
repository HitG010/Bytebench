"""Synthetic character noise from ByT5 (Xue et al., 2022) and BLT (Pagnoni et al., 2024).

ByT5 settings: drop 10%, repeat 20% (1-3 extra copies), antspeak, uppercase, random case.
"""

from __future__ import annotations

import random

from .base import register


@register("drop")
def drop(text: str, rate: float, rng: random.Random, **_) -> str:
    """Delete each character with probability ``rate``."""
    return "".join(c for c in text if rng.random() >= rate)


@register("repeat")
def repeat(text: str, rate: float, rng: random.Random, **_) -> str:
    """With probability ``rate``, add 1-3 extra copies of a character."""
    out = []
    for c in text:
        out.append(c)
        if rng.random() < rate:
            out.append(c * rng.randint(1, 3))
    return "".join(out)


@register("antspeak")
def antspeak(text: str, rate: float, rng: random.Random, **_) -> str:
    """Uppercase every character and separate characters with single spaces ("abc d" -> "A B C D")."""
    return " ".join(c.upper() for c in text if not c.isspace())


@register("uppercase")
def uppercase(text: str, rate: float, rng: random.Random, **_) -> str:
    return text.upper()


@register("random_case")
def random_case(text: str, rate: float, rng: random.Random, **_) -> str:
    """Swap the case of each cased character with probability ``rate``."""
    return "".join(c.swapcase() if c.isalpha() and rng.random() < rate else c for c in text)

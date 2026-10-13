"""Whitespace, separator and punctuation changes, e.g. "WH-1000XM5" -> "WH 1000 XM5"."""

from __future__ import annotations

import random

from .base import register

SEPARATORS = ["-", " ", "/", ".", "_", ""]
PUNCT = list(",.;:'\"!?")


@register("space_insert")
def space_insert(text: str, rate: float, rng: random.Random, **_) -> str:
    """Insert a space between two non-space characters with probability ``rate``."""
    out = []
    for i, c in enumerate(text):
        out.append(c)
        nxt = text[i + 1] if i + 1 < len(text) else None
        if nxt is not None and not c.isspace() and not nxt.isspace() and rng.random() < rate:
            out.append(" ")
    return "".join(out)


@register("space_delete")
def space_delete(text: str, rate: float, rng: random.Random, **_) -> str:
    """Delete each whitespace character with probability ``rate``."""
    return "".join(c for c in text if not (c.isspace() and rng.random() < rate))


@register("separator_swap")
def separator_swap(text: str, rate: float, rng: random.Random, **_) -> str:
    """Replace each separator (- space / . _) with a different one, or remove it, with probability ``rate``."""
    out = []
    for c in text:
        if c in SEPARATORS[:-1] and rng.random() < rate:
            out.append(rng.choice([s for s in SEPARATORS if s != c]))
        else:
            out.append(c)
    return "".join(out)


@register("punct_insert")
def punct_insert(text: str, rate: float, rng: random.Random, **_) -> str:
    """Insert a punctuation mark after a character with probability ``rate``."""
    out = []
    for c in text:
        out.append(c)
        if rng.random() < rate:
            out.append(rng.choice(PUNCT))
    return "".join(out)

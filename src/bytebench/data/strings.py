"""String probe: random digit strings and letter strings of fixed lengths in carrier sentences.

The probe has no noise. It tests how copy accuracy changes with the length of a string and with how the parent
tokenizer segments it (docs/preregistration_digits.md). Three formats:

- ``digits``: a plain digit string, e.g. ``48210937561842``;
- ``grouped``: the same digits with a hyphen after every 4 digits, e.g. ``4821-0937-5618-42``;
- ``letters``: a plain string of uppercase letters, e.g. ``QXMRTKAVLPZWNB``.

The strings are random, so no model can have memorized them. The ``digits`` and the ``grouped`` item with the same
``meta["pair"]`` have the same digits.
"""

from __future__ import annotations

import random
import string

from ..schema import Example

TASK = "tp_strings"
SLOT = "reference code"
LENGTHS = (6, 10, 14, 18, 22)
FORMATS = ("digits", "grouped", "letters")
GROUP = 4

TEMPLATES: list[tuple[str, str]] = [
    ("hinglish", "Mera reference code {X} hai, please status check karo."),
    ("hinglish", "Reference code {X} ka update abhi tak nahi aaya."),
    ("hinglish", "Is complaint ka reference code {X} hai, jaldi dekh lo."),
    ("english", "My reference code is {X}, please check the status."),
    ("english", "Please look up reference code {X} for my request."),
    ("english", "The reference code {X} still shows no update."),
]


def group_digits(digits: str, size: int = GROUP) -> str:
    """``digits`` with a hyphen after every ``size`` characters."""
    return "-".join(digits[i : i + size] for i in range(0, len(digits), size))


def generate_strings(n_per_cell: int, seed: int = 13) -> list[Example]:
    """``n_per_cell`` clean items for each (length, format) cell.

    The items cycle over the cells, so the first ``k * len(LENGTHS) * len(FORMATS)`` items have ``k`` items of
    each cell (used for the smoke items). Every span is unique.
    """
    rng = random.Random(seed)
    seen: set[str] = set()
    out: list[Example] = []

    def fresh(alphabet: str, first: str, n: int) -> str:
        while True:
            s = rng.choice(first) + "".join(rng.choice(alphabet) for _ in range(n - 1))
            if s not in seen:
                seen.add(s)
                return s

    for rep in range(n_per_cell):
        for length in LENGTHS:
            digits = fresh(string.digits, "123456789", length)
            letters = fresh(string.ascii_uppercase, string.ascii_uppercase, length)
            spans = {"digits": digits, "grouped": group_digits(digits), "letters": letters}
            for fmt in FORMATS:
                lang, template = rng.choice(TEMPLATES)
                left, right = template.split("{X}")
                out.append(Example(
                    id=f"tp-{len(out):05d}", task=TASK, slot=SLOT, left=left, span=spans[fmt], right=right,
                    canonical=spans[fmt],
                    meta={"format": fmt, "length": length, "pair": f"{length}-{rep}", "lang": lang,
                          "template": template, "shot_group": fmt},
                ))
    return out

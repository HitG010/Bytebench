"""Few-shot prompts. Every model gets the same clean shots, the same text and the same delimiter."""

from __future__ import annotations

import random
from typing import Sequence

from .schema import Example

INSTRUCTIONS = {
    "copy": "Copy the {slot} from the text exactly as it is written.",
    "canonical": "Write the {slot} from the text in its correct standard form.",
}
ANSWER_PREFIX = "Answer:"


def select_shots(pool: Sequence[Example], ex: Example, k: int, seed: int) -> list[Example]:
    """Pick ``k`` clean shots with the same slot as ``ex`` (never ``ex`` itself), fixed per (item, seed)."""
    candidates = [s for s in pool if s.slot == ex.slot and s.id != ex.id]
    if len(candidates) < k:
        raise ValueError(f"only {len(candidates)} shots available for slot {ex.slot!r}, need {k}")
    rng = random.Random(f"shots|{ex.id}|{seed}")
    return rng.sample(candidates, k)


def build_prompt(ex: Example, shots: Sequence[Example], mode: str) -> str:
    lines = [INSTRUCTIONS[mode].format(slot=ex.slot), ""]
    for s in shots:
        lines += [f"Text: {s.context}", f"{ANSWER_PREFIX} {s.gold(mode)}", ""]
    lines += [f"Text: {ex.context}", ANSWER_PREFIX]
    return "\n".join(lines)

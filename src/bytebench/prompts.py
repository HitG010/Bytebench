"""Few-shot prompts. Every model gets the same shots, the same text and the same delimiter.

Shots are clean (``select_shots``) or show the same noise as the test item, with the clean answer in
canonical mode (``select_matched_shots``).
"""

from __future__ import annotations

import random
from typing import Sequence

from .schema import Example

INSTRUCTIONS = {
    "copy": "Copy the {slot} from the text exactly as it is written.",
    "canonical": "Write the {slot} from the text in its correct standard form.",
}
# Items whose span is marked in the text (``meta["marks"] == ["[", "]"]``, e.g. T2).
INSTRUCTIONS_MARKED = {
    "copy": "Copy the {slot} in square brackets exactly as it is written.",
    "canonical": "Write the {slot} in square brackets in its correct standard form.",
}
ANSWER_PREFIX = "Answer:"


def shot_group(ex: Example) -> tuple[str, str]:
    """Items that can be shots for each other: the same slot and, if set, the same ``meta["shot_group"]``
    (e.g. the string format of the string probe)."""
    return ex.slot, ex.meta.get("shot_group", "")


def select_shots(pool: Sequence[Example], ex: Example, k: int, seed: int) -> list[Example]:
    """Pick ``k`` clean shots of the same shot group as ``ex`` (never ``ex`` itself), fixed per (item, seed)."""
    group = shot_group(ex)
    candidates = [s for s in pool if shot_group(s) == group and s.id != ex.id]
    if len(candidates) < k:
        raise ValueError(f"only {len(candidates)} shots available for slot {ex.slot!r}, need {k}")
    rng = random.Random(f"shots|{ex.id}|{seed}")
    return rng.sample(candidates, k)


def shots_label(spec) -> str:
    """Name of a matched-shot block, e.g. ``repeat@0.1`` (``spec``: a PerturbSpec)."""
    return f"{spec.name}@{spec.rate}"


def select_matched_shots(pool: Sequence[Example], ex: Example, k: int, seed: int, spec,
                         n_noisy: int | None = None) -> list[Example]:
    """Pick ``k`` shots with the same slot as ``ex`` (never ``ex`` itself) for the noise ``spec``.

    The shots are pool items that the noise changes (draw seed 0; draws that fail the validity filter
    are skipped). ``n_noisy`` of them (default: all) are shown with the noise and the others clean,
    in a random order. The shots are fixed per (item, seed, noise), so the clean and the noisy
    version of an item get the same shots. In copy mode a shot's answer is its span as shown, in
    canonical mode its clean form.
    """
    from .perturb import check_valid, perturb_example

    n_noisy = k if n_noisy is None else n_noisy
    candidates = [s for s in pool if s.slot == ex.slot and s.id != ex.id]
    rng = random.Random(f"shots|{ex.id}|{seed}|{spec.name}|{spec.rate}|{spec.target}")
    rng.shuffle(candidates)
    shots = []
    for s in candidates:
        noisy = perturb_example(s, spec, 0)
        if noisy.meta["changed"] and check_valid(noisy)[0]:
            shots.append(noisy if len(shots) < n_noisy else s)
            if len(shots) == k:
                if n_noisy < k:
                    rng.shuffle(shots)
                return shots
    raise ValueError(f"only {len(shots)} shots with {spec.name} for slot {ex.slot!r}, need {k}")


def answer_text(ex: Example, mode: str) -> str:
    """The answer as a shot shows it: the gold, between the marks for marked items (``[span]``)."""
    start, end = ex.meta.get("marks", ("", ""))
    return start + ex.gold(mode) + end


def build_prompt(ex: Example, shots: Sequence[Example], mode: str) -> str:
    marks = ex.meta.get("marks")
    if marks not in (None, ["[", "]"]):
        raise ValueError(f"unknown span marks: {marks!r}")
    lines = [(INSTRUCTIONS_MARKED if marks else INSTRUCTIONS)[mode].format(slot=ex.slot), ""]
    for s in shots:
        lines += [f"Text: {s.context}", f"{ANSWER_PREFIX} {answer_text(s, mode)}", ""]
    lines += [f"Text: {ex.context}", ANSWER_PREFIX]
    return "\n".join(lines)

"""T2: Devanagari slot spans from MASSIVE hi-IN (Amazon, version 1.1, CC BY 4.0).

MASSIVE marks slots in ``annot_utt`` as ``[slot : value]``. Each item is one slot value of one
utterance: left text + span + right text. The model must copy the span.

Item rules:
- the span has Devanagari and no Latin letters, has no edge whitespace and occurs once in the text;
- the slot type has at least ``min_slot`` unique spans in the source (enough shots of the same slot);
- one item per utterance, and no two items have the same span after NFC;
- the spans that one of the ``oversample`` noise types changes (rare features such as nukta letters)
  are all taken first; the other items are a random sample. The items are then shuffled.

With ``mark=True`` the text shows the span in square brackets (``meta["marks"]``). The pilot
without marks (docs/pilot_t2.md) was at the floor: 1B base models do not find where a Hindi slot
span starts and ends, so the test measured span finding, not copying.

The source keeps its own Unicode forms (some nukta letters precomposed, some decomposed), so the
clean span is the answer exactly as written in the source.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Sequence

from ..schema import Example

SLOT_RE = re.compile(r"\[(\S+) : ([^\]]+)\]")
DEVANAGARI = re.compile("[ऀ-ॿ]")
LATIN = re.compile("[A-Za-z]")
SLOT_NAMES = {"person": "person name", "definition_word": "word to define"}


def parse_annotation(annot: str) -> tuple[str, list[tuple[str, int, int]]]:
    """The plain utterance and its slots as (slot, start, end) offsets."""
    parts, slots, pos, n = [], [], 0, 0
    for m in SLOT_RE.finditer(annot):
        parts.append(annot[pos : m.start()])
        n += m.start() - pos
        slots.append((m.group(1), n, n + len(m.group(2))))
        parts.append(m.group(2))
        n += len(m.group(2))
        pos = m.end()
    parts.append(annot[pos:])
    return "".join(parts), slots


def _eligible(text: str, span: str) -> bool:
    return (bool(DEVANAGARI.search(span)) and not LATIN.search(span) and span == span.strip()
            and text.count(span) == 1)


def _changes(span: str, names: Sequence[str]) -> bool:
    from ..perturb import get_perturbation

    rng = random.Random(0)  # the oversample noise types are deterministic at rate 1.0
    return any(get_perturbation(n)(span, 1.0, rng) != span for n in names)


def load_massive_hi(path: str | Path, n: int, seed: int = 13, min_slot: int = 100,
                    oversample: Sequence[str] = (), mark: bool = False) -> list[Example]:
    """Return ``n`` clean T2 items (ids ``t2-00000``...) from a MASSIVE hi-IN jsonl file."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)

    spans_per_slot: Counter = Counter()
    seen: set[str] = set()
    for r in rows:
        text, slots = parse_annotation(r["annot_utt"])
        for slot, a, b in slots:
            key = unicodedata.normalize("NFC", text[a:b])
            if _eligible(text, text[a:b]) and key not in seen:
                seen.add(key)
                spans_per_slot[slot] += 1
    allowed = {s for s, c in spans_per_slot.items() if c >= min_slot}

    candidates, seen = [], set()
    for r in rows:
        text, slots = parse_annotation(r["annot_utt"])
        if text != r["utt"]:
            raise ValueError(f"annotation does not match the utterance: {r['id']}")
        ok = [(s, a, b) for s, a, b in slots if s in allowed and _eligible(text, text[a:b])
              and unicodedata.normalize("NFC", text[a:b]) not in seen]
        if not ok:
            continue
        slot, a, b = rng.choice(ok)
        seen.add(unicodedata.normalize("NFC", text[a:b]))
        candidates.append((r, slot, text, a, b))

    rare = [c for c in candidates if oversample and _changes(c[2][c[3] : c[4]], oversample)]
    rest = [c for c in candidates if not (oversample and _changes(c[2][c[3] : c[4]], oversample))]
    if len(rare) > n:
        raise ValueError(f"{len(rare)} oversampled spans, more than n={n}")
    if len(rare) + len(rest) < n:
        raise ValueError(f"only {len(rare) + len(rest)} items, need {n}")
    chosen = rare + rng.sample(rest, n - len(rare))
    rng.shuffle(chosen)

    out = []
    for i, (r, slot, text, a, b) in enumerate(chosen):
        span = text[a:b]
        out.append(Example(
            id=f"t2-{i:05d}",
            task="t2_devanagari",
            slot=SLOT_NAMES.get(slot, slot.replace("_", " ")),
            left=text[:a],
            span=span,
            right=text[b:],
            canonical=span,
            meta={"lang": "hindi", "source": "massive-1.1", "massive_id": r["id"], "partition": r["partition"],
                  "intent": r["intent"], "massive_slot": slot, "nfc": span == unicodedata.normalize("NFC", span),
                  "oversampled": bool(oversample) and _changes(span, oversample),
                  **({"marks": ["[", "]"]} if mark else {})},
        ))
    return out

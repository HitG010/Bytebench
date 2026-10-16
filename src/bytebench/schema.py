"""Records shared by every task, plus JSONL helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

MODES = ("copy", "canonical")


@dataclass
class Example:
    """One extraction item.

    The model reads ``left + span + right`` and must return the span.
    ``span`` is the answer exactly as written (copy gold); ``canonical`` is the clean answer
    (canonical-recovery gold). For clean items the two are equal.
    """

    id: str
    task: str
    slot: str  # what to extract, e.g. "order ID"
    left: str
    span: str
    right: str
    canonical: str
    perturbation: str = "clean"
    rate: float = 0.0
    target: str = "none"  # answer | context | all | none
    seed: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def context(self) -> str:
        """The text the model reads. With ``meta["marks"]`` (e.g. ``["[", "]"]``) the span is shown
        between the two marks; the marks are not part of the answer, and noise does not change them."""
        start, end = self.meta.get("marks", ("", ""))
        return self.left + start + self.span + end + self.right

    @property
    def key(self) -> str:
        """Unique key of this (item, perturbation) draw."""
        return f"{self.id}|{self.perturbation}|{self.rate}|{self.target}|{self.seed}"

    def gold(self, mode: str) -> str:
        if mode == "copy":
            return self.span
        if mode == "canonical":
            return self.canonical
        raise ValueError(f"unknown mode: {mode!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Example":
        return cls(**d)


def write_jsonl(path: str | Path, records: Iterable[dict], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a" if append else "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_examples(path: str | Path) -> list[Example]:
    return [Example.from_dict(d) for d in read_jsonl(path)]


def save_examples(path: str | Path, examples: Iterable[Example]) -> int:
    return write_jsonl(path, (ex.to_dict() for ex in examples))

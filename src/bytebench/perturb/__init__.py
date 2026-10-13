"""Perturb examples and filter out draws that break the gold answer."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Iterable

from ..schema import Example
from . import devanagari, formatting, hinglish, synthetic, unicode_noise  # noqa: F401  (registers)
from .base import REGISTRY, get_perturbation, register

TARGETS = ("answer", "context", "all")

__all__ = [
    "REGISTRY",
    "PerturbSpec",
    "check_valid",
    "get_perturbation",
    "perturb_dataset",
    "perturb_example",
    "register",
]


@dataclass(frozen=True)
class PerturbSpec:
    name: str
    rate: float
    target: str = "answer"


def _rng(ex: Example, spec: PerturbSpec, seed: int) -> random.Random:
    # A string seed is hashed with SHA-512, so it is stable across runs and machines.
    return random.Random(f"{ex.id}|{spec.name}|{spec.rate}|{spec.target}|{seed}")


def _keep_boundaries(ex: Example, left: str, span: str, right: str) -> tuple[str, str, str]:
    """Do not let a perturbation glue the answer to the words around it."""
    if ex.left[-1:].isspace() and not left[-1:].isspace() and not span[:1].isspace() and left:
        left += " "
    if ex.right[:1].isspace() and not right[:1].isspace() and not span[-1:].isspace() and right:
        right = " " + right
    return left, span, right


def perturb_example(ex: Example, spec: PerturbSpec, seed: int, resources: dict | None = None) -> Example:
    if spec.target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {spec.target!r}")
    fn = get_perturbation(spec.name)
    res = resources or {}
    rng = _rng(ex, spec, seed)
    left, span, right = ex.left, ex.span, ex.right
    if spec.target in ("context", "all"):
        left = fn(left, spec.rate, rng, **res)
    if spec.target in ("answer", "all"):
        span = fn(span, spec.rate, rng, **res)
    if spec.target in ("context", "all"):
        right = fn(right, spec.rate, rng, **res)
    left, span, right = _keep_boundaries(ex, left, span, right)
    changed = (left, span, right) != (ex.left, ex.span, ex.right)
    return replace(
        ex,
        left=left,
        span=span,
        right=right,
        perturbation=spec.name,
        rate=spec.rate,
        target=spec.target,
        seed=seed,
        meta={**ex.meta, "changed": changed},
    )


def check_valid(ex: Example, other_canonicals: set[str] | frozenset[str] = frozenset()) -> tuple[bool, str]:
    """Reject draws whose gold answer is empty, ambiguous, or equal to another item's answer."""
    if not ex.span.strip():
        return False, "empty_span"
    if ex.span != ex.span.strip():
        return False, "span_edge_whitespace"
    if ex.context.count(ex.span) != 1:
        return False, "span_not_unique"
    if ex.span != ex.canonical and ex.span in other_canonicals:
        return False, "collides_with_other_answer"
    return True, "ok"


def perturb_dataset(
    examples: Iterable[Example],
    specs: Iterable[PerturbSpec],
    seeds: Iterable[int],
    resources: dict | None = None,
    keep_unchanged: bool = False,
) -> tuple[list[Example], dict[str, int]]:
    """Return all valid perturbed draws plus counts of rejected draws by reason.

    Draws that the noise did not change (e.g. ``space_delete`` on an ID without spaces) are copies of
    the clean item, so they are dropped unless ``keep_unchanged`` is set.
    """
    examples = list(examples)
    specs, seeds = list(specs), list(seeds)
    canonicals = {ex.canonical for ex in examples}
    kept: list[Example] = []
    rejected: dict[str, int] = {}
    for spec in specs:
        for seed in seeds:
            for ex in examples:
                new = perturb_example(ex, spec, seed, resources)
                ok, reason = check_valid(new, canonicals - {ex.canonical})
                if ok and not keep_unchanged and not new.meta["changed"]:
                    ok, reason = False, "unchanged"
                if ok:
                    kept.append(new)
                else:
                    key = f"{spec.name}@{spec.rate}:{reason}"
                    rejected[key] = rejected.get(key, 0) + 1
    return kept, rejected

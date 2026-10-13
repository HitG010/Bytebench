"""Perturbation registry.

A perturbation is a function ``fn(text, rate, rng, **resources) -> str``. ``rate`` is a per-character
(or per-word, or per-occurrence) probability; deterministic perturbations ignore it. All randomness
must come from ``rng`` so that results are reproducible.
"""

from __future__ import annotations

import random
from typing import Callable, Protocol


class PerturbFn(Protocol):
    def __call__(self, text: str, rate: float, rng: random.Random, **resources) -> str: ...


REGISTRY: dict[str, PerturbFn] = {}


def register(name: str) -> Callable[[PerturbFn], PerturbFn]:
    def deco(fn: PerturbFn) -> PerturbFn:
        if name in REGISTRY:
            raise ValueError(f"perturbation {name!r} registered twice")
        REGISTRY[name] = fn
        return fn

    return deco


def get_perturbation(name: str) -> PerturbFn:
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown perturbation {name!r}; known: {sorted(REGISTRY)}") from None

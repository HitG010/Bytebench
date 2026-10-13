"""Runs of one repeated byte: how a model copies them and how it divides them into units.

A run is a maximal sequence of one byte value, e.g. ``0000`` in ``OD70000``. Offsets are UTF-8 byte
offsets. ``trace`` arguments are dicts from ``LoadedModel.trace_gold`` (units, hit, greedy,
patch_end).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

RUN_OUTCOMES = ("ok", "short", "long", "other")


@dataclass(frozen=True)
class Run:
    start: int
    end: int  # exclusive
    byte: int

    @property
    def length(self) -> int:
        return self.end - self.start


def byte_runs(text: str, min_len: int = 1) -> list[Run]:
    data, runs, pos = text.encode("utf-8"), [], 0
    for value, group in itertools.groupby(data):
        n = len(list(group))
        if n >= min_len:
            runs.append(Run(pos, pos + n, value))
        pos += n
    return runs


def miscounts(gold: str, pred: str) -> list[tuple[int, int]] | None:
    """(gold length, predicted length) of each run that ``pred`` copies with the wrong length.

    Only defined when ``pred`` has the same run bytes in the same order as ``gold``; else None.
    """
    g, p = byte_runs(gold), byte_runs(pred)
    if [r.byte for r in g] != [r.byte for r in p]:
        return None
    return [(a.length, b.length) for a, b in zip(g, p) if a.length != b.length]


def run_outcome(trace: dict, run: Run, after: int | None) -> str:
    """Forced-decoding outcome at one run of the gold continuation.

    ``after`` is the byte value that follows the run in the gold (None at the end of the gold).
    Byte-level traces: ``short`` if greedy decoding leaves the run before its end, ``long`` if it
    repeats the run byte after the end, ``other`` for any other miss at the run (including its
    first byte or a miss at the next byte), ``ok`` if there is no miss. Multi-byte units (subword
    tokens) give only ``ok`` or ``other``.
    """
    units = trace["units"]
    touch = [i for i, (s, e) in enumerate(units) if s < run.end + 1 and e > run.start]  # run + next unit
    misses = [i for i in touch if not trace["hit"][i]]
    if not misses:
        if after is None and trace.get("after") is not None and trace["after"].encode("utf-8")[:1] == bytes([run.byte]):
            return "long"  # the gold ends with the run and greedy decoding repeats it
        return "ok"
    i = misses[0]
    s, e = units[i]
    if e - s != 1:
        return "other"
    greedy = trace["greedy"][i].encode("utf-8")[:1]
    if run.start < s < run.end:
        return "short" if after is not None and greedy == bytes([after]) else "other"
    if s == run.end:
        return "long" if greedy == bytes([run.byte]) else "other"
    return "other"


def patch_ids(patch_end: list[bool]) -> list[int]:
    """Patch index of each unit: a new patch starts after each unit that ends a patch."""
    ids, current = [], 0
    for end in patch_end:
        ids.append(current)
        current += bool(end)
    return ids


def run_patching(units: list[list[int]], patch_end: list[bool], run: Run) -> tuple[int, int]:
    """(number of patches that hold run bytes, most run bytes in one patch).

    For subword traces, each token is one patch.
    """
    pid = patch_ids(patch_end)
    per_patch: dict[int, int] = {}
    for (s, e), p in zip(units, pid):
        overlap = min(e, run.end) - max(s, run.start)
        if overlap > 0:
            per_patch[p] = per_patch.get(p, 0) + overlap
    return len(per_patch), max(per_patch.values(), default=0)


def flags_patching(patch_end: list[bool], run: Run, offset: int = 0) -> tuple[int, int]:
    """``run_patching`` for one flag per byte (e.g. a prefill boundary mask); ``offset`` shifts the run."""
    units = [[i, i + 1] for i in range(len(patch_end))]
    return run_patching(units, patch_end, Run(run.start + offset, run.end + offset, run.byte))

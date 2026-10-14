"""Runs of one repeated byte: how a model copies them and how it divides them into units.

A run is a maximal sequence of one byte value, e.g. ``0000`` in ``OD70000``. Offsets are UTF-8 byte
offsets. ``trace`` arguments are dicts from ``LoadedModel.trace_gold`` (units, hit, greedy,
patch_end).
"""

from __future__ import annotations

import itertools
import random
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


def token_ends(tokenizer, text: str) -> list[bool]:
    """One flag per UTF-8 byte of ``text``: True if a token of a byte-level BPE tokenizer ends there.

    Exact also when a token ends inside a multi-byte character (offset mappings are not).
    """
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    byte_chars = set(bytes_to_unicode().values())
    ends: list[bool] = []
    for token in tokenizer.convert_ids_to_tokens(tokenizer(text, add_special_tokens=False)["input_ids"]):
        if not token or not set(token) <= byte_chars:
            raise ValueError(f"not a byte-level BPE token: {token!r}")
        ends += [False] * (len(token) - 1) + [True]  # one character per byte
    if len(ends) != len(text.encode("utf-8")):
        raise ValueError(f"{len(ends)} token bytes for {len(text.encode('utf-8'))} text bytes")
    return ends


BOUNDARY_CONDITIONS = ("own", "parent", "parent_runs", "parent_runs_in", "parent_runs_out", "flip_runs")


def forced_ends(condition: str, parent: list[bool], span_start: int, prompt_bytes: int, gold: str, key: str) -> list[bool | None]:
    """Patch ends to force on a byte model: one flag per byte of prompt + continuation (None: the model chooses).

    ``parent`` holds the parent's token ends over the same bytes. The ID starts at byte
    ``span_start`` of the prompt, and the continuation is " " + ``gold``.

    - own: force nothing.
    - parent: the parent's token ends everywhere.
    - parent_runs: the parent's token ends at the flags that divide each run of 2 or more bytes of
      the ID (the byte before the run, the run and the byte after it), in the input and in the
      output. The model chooses all other boundaries.
    - parent_runs_in, parent_runs_out: as parent_runs, but only in the input (prompt) or only in
      the output (continuation).
    - flip_runs: as parent_runs, but one flag between two bytes of each run is inverted, at the same
      place in the input and in the output (random place, fixed per item).
    """
    if condition not in BOUNDARY_CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    if condition == "parent":
        return list(parent)
    ends: list[bool | None] = [None] * len(parent)
    if condition == "own":
        return ends
    runs = byte_runs(gold, min_len=2)
    bases = (span_start, prompt_bytes + 1)  # gold byte 0 in the input and in the output
    if condition == "parent_runs_in":
        bases = bases[:1]
    elif condition == "parent_runs_out":
        bases = bases[1:]
    for run in runs:
        for base in bases:
            for i in range(base + run.start - 1, min(base + run.end + 1, len(parent))):
                ends[i] = parent[i]
    if condition == "flip_runs":
        rng = random.Random(f"flip|{key}")
        for run in runs:
            p = rng.randrange(run.start, run.end - 1)  # the flag between bytes p and p + 1 of the run
            for base in bases:
                ends[base + p] = not parent[base + p]
    return ends

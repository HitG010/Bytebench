"""Forced patch boundaries on digit strings (docs/preregistration_force_digits.md).

A byteified model whose parent groups digits (three digits per token from the left) makes patches of three
digits. These functions give the patch ends to force on every maximal run of ASCII digits, in the prompt
(Bolmo's prefill boundary mask) and in the output (the decoder's boundary choice, ``LoadedModel.generate``).
All other bytes stay the model's own choice (None).

Conditions:

- own: force nothing.
- digit1: a patch ends after every digit, in the prompt and in the output (one patch per digit).
- digit1_in, digit1_out: as digit1, but only in the prompt or only in the output.
- shift: patches of three digits that start one digit later than the parent's tokens: a patch ends after
  digits 1, 4, 7, ... of each run (1-based), and nowhere else inside the run, in the prompt and in the
  output. In the prompt the last digit of a run also ends a patch, as a parent token does; the output rule
  cannot know which digit is the last one, so it follows the count only.
"""

from __future__ import annotations

from typing import Callable

DIGIT_CONDITIONS = ("own", "digit1", "digit1_in", "digit1_out", "shift")
SCHEME = {"own": None, "digit1": "digit1", "digit1_in": "digit1", "digit1_out": None, "shift": "shift"}  # prompt
OUTPUT_SCHEME = {"own": None, "digit1": "digit1", "digit1_in": None, "digit1_out": "digit1", "shift": "shift"}

OutputRule = Callable[[bytes, int], "bool | None"]


def is_digit(b: int) -> bool:
    return 0x30 <= b <= 0x39


def _end(scheme: str, k: int) -> bool:
    """Patch end after digit ``k`` (0-based) of a run, from the count only."""
    if scheme == "digit1":
        return True
    if scheme == "shift":
        return k % 3 == 0
    raise ValueError(f"unknown scheme {scheme!r}")


def run_flags(text: str, scheme: str) -> list[bool | None]:
    """One flag per UTF-8 byte of ``text``: the patch ends of ``scheme`` on its digit runs, None elsewhere."""
    data = text.encode("utf-8")
    flags: list[bool | None] = [None] * len(data)
    k = 0  # digits before this byte in the current run
    for i, b in enumerate(data):
        if not is_digit(b):
            k = 0
            continue
        last = i + 1 == len(data) or not is_digit(data[i + 1])
        flags[i] = True if last else _end(scheme, k)
        k += 1
    return flags


def prefill_flags(prompt: str, condition: str) -> list[bool | None] | None:
    """Prefill patch ends to force for ``condition`` (None: force nothing).

    The last prompt byte is always None: Bolmo decides it in its first decoding step.
    """
    if condition not in DIGIT_CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    scheme = SCHEME[condition]
    if scheme is None:
        return None
    flags = run_flags(prompt, scheme)
    flags[-1] = None
    return flags


def output_rule(condition: str) -> OutputRule | None:
    """Rule for the output: (bytes written so far, next byte) -> patch end after the next byte (None: free)."""
    if condition not in DIGIT_CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    scheme = OUTPUT_SCHEME[condition]
    if scheme is None:
        return None

    def rule(written: bytes, b: int) -> bool | None:
        if not is_digit(b):
            return None
        k = 0
        while k < len(written) and is_digit(written[-1 - k]):
            k += 1
        return _end(scheme, k)

    return rule


def free_rule(written: bytes, b: int) -> None:
    """An output rule that forces nothing (to check that the rule mechanism alone changes no output)."""
    return None


def first_error(gold: str, pred: str) -> int | None:
    """0-based index of the first character where ``pred`` differs from ``gold`` (a missing character counts);
    None if they are equal."""
    if pred == gold:
        return None
    for i, (g, p) in enumerate(zip(gold, pred)):
        if g != p:
            return i
    return min(len(gold), len(pred))

import pytest
import torch

from bytebench.digits import first_error, output_rule, prefill_flags, run_flags
from bytebench.models import _OutputBoundaries


def test_run_flags_digit1_and_shift():
    text = "ab 1234567 c"
    assert run_flags(text, "digit1") == [None] * 3 + [True] * 7 + [None] * 2
    # shift: ends after digits 1, 4, 7 (1-based) and at the last digit of the run
    assert run_flags(text, "shift")[3:10] == [True, False, False, True, False, False, True]
    assert run_flags("12345", "shift") == [True, False, False, True, True]  # last digit ends the run


def test_prefill_flags_conditions():
    prompt = "Text: 98765\nAnswer:"
    assert prefill_flags(prompt, "own") is None
    assert prefill_flags(prompt, "digit1_out") is None
    flags = prefill_flags(prompt, "digit1")
    assert flags == prefill_flags(prompt, "digit1_in")
    assert flags[6:11] == [True] * 5 and flags[-1] is None
    with pytest.raises(ValueError):
        prefill_flags(prompt, "nope")


def test_output_rule():
    assert output_rule("own") is None and output_rule("digit1_in") is None
    d1 = output_rule("digit1_out")
    assert d1(b" ", ord("7")) is True and d1(b" 7", ord("\n")) is None
    sh = output_rule("shift")
    written = b" "
    ends = []
    for ch in b"1234567":
        ends.append(sh(written, ch))
        written += bytes([ch])
    assert ends == [True, False, False, True, False, False, True]


def test_first_error():
    assert first_error("123456", "123456") is None
    assert first_error("123456", "123956") == 3
    assert first_error("123456", "1234") == 4  # too short: the first missing digit
    assert first_error("1234", "12345") == 4


def _scores(off: int, top: int) -> torch.Tensor:
    s = torch.zeros(1, 2 * off + 512)
    s[0, top] = 5.0
    return s


def test_output_boundaries_forces_choice():
    off = 4
    fused = 2 * off + 256
    p = _OutputBoundaries(off, output_rule("digit1"))
    first = _scores(off, off + ord(":"))
    assert torch.equal(p(None, first), first)  # the first step re-emits the last prompt byte
    # the model picks a plain "5"; the rule forces its fused id
    s = p(None, _scores(off, off + ord("5")))
    assert int(s[0].argmax()) == fused + ord("5") and p.forced == 1
    # a fused "6" is already a patch end: unchanged
    raw = _scores(off, fused + ord("6"))
    assert torch.equal(p(None, raw), raw) and p.forced == 1
    # a newline is free
    raw = _scores(off, off + ord("\n"))
    assert torch.equal(p(None, raw), raw)
    assert bytes(p.written) == b"56\n" and p.patch_ends == [True, True, False]


def test_output_boundaries_shift_forces_plain():
    off = 4
    fused = 2 * off + 256
    p = _OutputBoundaries(off, output_rule("shift"))
    p(None, _scores(off, 0))
    p(None, _scores(off, off + ord("1")))  # digit 1: end
    s = p(None, _scores(off, fused + ord("2")))  # digit 2: no end, so the plain id
    assert int(s[0].argmax()) == off + ord("2")
    assert p.patch_ends == [True, False]
